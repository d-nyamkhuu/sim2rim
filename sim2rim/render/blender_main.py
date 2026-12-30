"""Headless Blender entry point: build scene, animate, render RGB + ID pass, and compute render labels.

Run:  blender -b --factory-startup -P sim2rim/render/blender_main.py -- <clip_dir> [--stage all|rgb|id|labels]
"""
from __future__ import annotations

import json
import math
import os
import sys

import bpy
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sim2rim.camera import overscan_margin
from sim2rim.core.ball_surface import panel_height
from sim2rim.core.geom import rot_to_quat
from sim2rim.core.skeleton import J
from sim2rim.render import arena as _arena
from sim2rim.render.bl_dsl import (
    ShaderGraph, add_box, animate, beam, boxes_mesh, eevee_glass_material,
    is_occluder_excluded, material, mesh_object, no_emit_sampling, quad, set_ray_visibility, sphere, tag_far_bg, tube,
)
from sim2rim.render.context import RenderContext, smooth_within_shots
from sim2rim.render.garments import shoe_material
from sim2rim.render.hoop_mesh import keyframe_buzzer, led_perimeter, net_cords, net_shape_offsets, square_bars
from sim2rim.render.human_rig import CAP_UNDER, build_human
from sim2rim.render.jersey_contact import compress_jerseys
from sim2rim.render.rig_pose import HAND_EVENTS
from sim2rim.render.passes import (
    auto_exposure, id_alpha_cuts, id_colors, label_frame_range, label_pass_views, render_id_pass,
)


def _overscan(ctx: RenderContext) -> tuple[int, int]:
    """Pinhole border for --lens-distortion so radial warping in post never samples outside the render (0 for pincushion)."""
    if "dist_coeffs" not in ctx.gt or not np.any(ctx.gt["dist_coeffs"]):
        return 0, 0
    return overscan_margin(ctx.gt["cam_K"], ctx.gt["dist_coeffs"], int(ctx.cfg["width"]), int(ctx.cfg["height"]))


def _apply_view_scene_settings(ctx: RenderContext) -> None:
    s, rc = bpy.context.scene, ctx.cfg["render"]
    ctx.overscan = _overscan(ctx)
    ox, oy = ctx.overscan
    s.render.resolution_x, s.render.resolution_y = ctx.cfg["width"] + 2 * ox, ctx.cfg["height"] + 2 * oy
    if ox or oy:
        ctx.log(f"lens-distortion overscan {ox},{oy} px -> render {s.render.resolution_x}x{s.render.resolution_y} "
                f"({s.render.resolution_x * s.render.resolution_y / (ctx.cfg['width'] * ctx.cfg['height']):.2f}x pixels)")
    s.frame_start, s.frame_end = ctx.frame_start or 1, ctx.frame_end or ctx.n_frames
    s.view_settings.view_transform = rc.get("view_transform", "AgX")
    try:
        s.view_settings.look = rc.get("look", "None")
    except TypeError as exc:
        ctx.log(f"look {rc.get('look', 'None')!r} not available ({exc}); keeping {s.view_settings.look!r}")
    s.render.motion_blur_shutter = rc.get("shutter", 0.10)
    s.view_settings.exposure = rc.get("exposure", 0.0)
    s.render.image_settings.quality = rc.get("jpeg_quality", 92)


def _requested_device() -> str:
    """Apply the same hardware requirement to Cycles and EEVEE."""
    raw = os.environ.get("SIM2RIM_DEVICE", "cpu")
    # An explicitly empty setting historically enabled automatic selection.
    device = raw.strip().lower() or "auto"
    if device not in ("cpu", "gpu", "auto"):
        raise ValueError(f"Invalid SIM2RIM_DEVICE={raw!r}. Expected cpu, gpu or auto.")
    return device


def setup_device(ctx: RenderContext, s) -> None:
    want = _requested_device()
    outdated = {}
    if want != "cpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for typ in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                prefs.compute_device_type = typ
            except TypeError:
                continue
            prefs.get_devices()
            # Cycles still lists a GPU whose driver is too old, then renders on the CPU without an error.
            # Entry 8 of each device tuple says whether the driver is supported.
            listed = [d for d in prefs.get_device_list(typ) if d[1] == typ]
            usable = {d[2] for d in listed if len(d) < 9 or d[8]}
            outdated.update({d[0]: None for d in listed if d[2] not in usable})
            if (devs := [d for d in prefs.devices if d.type == typ and d.id in usable]):
                for d in prefs.devices:
                    d.use = d.type == typ and d.id in usable
                s.cycles.device = "GPU"
                ctx.log("cycles device", typ, [d.name for d in devs])
                return
        reason = (f"the driver for {', '.join(outdated)} is too old for Blender {bpy.app.version_string}. "
                  "For NVIDIA cards, Blender 5.3 needs driver 580 or newer" if outdated else "Cycles found no GPU device")
        if want == "gpu":
            raise RuntimeError(f"SIM2RIM_DEVICE=gpu but {reason}")
        if outdated:
            ctx.log(f"cycles cannot use the GPU: {reason}")
    s.cycles.device = "CPU"
    ctx.log("cycles device CPU")


def setup_render(ctx: RenderContext) -> None:
    s, rc, q = bpy.context.scene, ctx.cfg["render"], ctx.quality
    r = s.render
    _apply_view_scene_settings(ctx)
    r.resolution_percentage, r.pixel_aspect_x, r.pixel_aspect_y = 100, 1, 1
    r.fps = int(round(ctx.cfg["fps"]))
    r.fps_base = r.fps / ctx.cfg["fps"]
    if rc.get("engine", "cycles") == "eevee":
        r.engine, s.eevee.taa_render_samples = "BLENDER_EEVEE", rc.get("samples", 16)
        if hasattr(s.eevee, "shadow_resolution_scale") and q in ("preview", "draft", "default"):
            s.eevee.shadow_resolution_scale = 0.35 if q in ("preview", "draft") else 0.5
        if hasattr(s.eevee, "shadow_ray_count"):
            s.eevee.shadow_ray_count = 1
        if hasattr(s.eevee, "shadow_step_count"):
            s.eevee.shadow_step_count = 2 if q != "high" else 6
        if q != "high":
            if hasattr(s.eevee, "shadow_pool_size"):
                try:
                    s.eevee.shadow_pool_size = "256"
                except (TypeError, ValueError):
                    pass
            if hasattr(s.eevee, "gi_diffuse_bounces"):
                s.eevee.gi_diffuse_bounces = 1
            if hasattr(s.eevee, "volumetric_samples"):
                s.eevee.volumetric_samples = 16
        if hasattr(s.eevee, "use_raytracing"):
            s.eevee.use_raytracing = rc.get("eevee_raytracing", q in ("default", "high"))
            if s.eevee.use_raytracing and hasattr(s.eevee, "ray_tracing_options"):
                rto = s.eevee.ray_tracing_options
                try:
                    rto.resolution_scale = "4" if q != "high" else "1"
                except TypeError as exc:
                    ctx.log(f"EEVEE ray tracing resolution_scale not set ({exc})")
                if q != "high":
                    if hasattr(rto, "trace_max_roughness"):
                        rto.trace_max_roughness = 0.25
                    if hasattr(rto, "use_backface_hit"):
                        rto.use_backface_hit = False
        if ctx.stage in ("rgb", "rgb_id", "rgb_labels", "all"):
            import gpu
            want = _requested_device()
            gpu.init()
            device = gpu.platform.renderer_get()
            ctx.log("EEVEE device", device, gpu.platform.backend_type_get())
            if want == "gpu" and gpu.platform.device_type_get() == "SOFTWARE":
                raise RuntimeError(f"EEVEE needs a hardware graphics context on this worker; found {device}")
    else:
        r.engine = "CYCLES"
        setup_device(ctx, s)
        cy = s.cycles
        cy.samples, cy.use_adaptive_sampling = rc.get("samples", 16), True
        cy.adaptive_threshold = rc.get("adaptive_threshold", {"preview": 0.06, "draft": 0.04, "default": 0.025, "high": 0.015}.get(q, 0.025))
        if hasattr(cy, "adaptive_min_samples"):
            cy.adaptive_min_samples = min(4 if q == "preview" else 8, int(cy.samples))
        if hasattr(cy, "filter_width"):
            cy.filter_width = float(rc.get("filter_width", 0.85))
        if hasattr(cy, "auto_scrambling_distance"):
            cy.auto_scrambling_distance = True
        if hasattr(cy, "use_light_tree"):
            cy.use_light_tree = (q == "high")
        cy.use_denoising = rc.get("denoise", True)
        if hasattr(cy, "denoising_input_passes"):
            cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        optix_ok = (cy.use_denoising and cy.device == "GPU" and getattr(prefs, "compute_device_type", "") == "OPTIX"
                    and (sys.platform != "linux" or os.path.isfile("/usr/share/nvidia/nvoptix.bin")) and q != "high")
        cy.denoiser = "OPENIMAGEDENOISE"
        if optix_ok:
            try:
                cy.denoiser = "OPTIX"
            except TypeError:
                pass
        if cy.denoiser == "OPENIMAGEDENOISE":
            if hasattr(cy, "denoising_prefilter"):
                cy.denoising_prefilter = "ACCURATE" if q in ("default", "high") else "FAST"
            cy.denoising_use_gpu = cy.use_denoising and cy.device == "GPU" and prefs.has_oidn_gpu_devices()
            if cy.use_denoising:
                ctx.log("Open Image Denoise on", "GPU" if cy.denoising_use_gpu else "CPU")
        elif cy.use_denoising:
            ctx.log("OptiX Denoiser on GPU")
        cy.max_bounces = rc.get("max_bounces", 4)
        low_q = q in ("preview", "draft")
        cy.diffuse_bounces = rc.get("diffuse_bounces", 1 if low_q else 2)
        cy.glossy_bounces = rc.get("glossy_bounces", 1 if low_q else 2)
        cy.transmission_bounces = 2
        if hasattr(cy, "volume_bounces"):
            cy.volume_bounces = 0
        cy.transparent_max_bounces = 4 if low_q else 8
        cy.caustics_reflective = cy.caustics_refractive = False
        cy.blur_glossy = 1.0
        if hasattr(cy, "sample_clamp_indirect"):
            cy.sample_clamp_indirect = rc.get("sample_clamp_indirect", 5.0 if low_q else 8.0)
        if hasattr(cy, "use_fast_gi"):
            cy.use_fast_gi = bool(rc.get("fast_gi", q != "high"))
            if cy.use_fast_gi:
                cy.fast_gi_method = "REPLACE"
                cy.ao_bounces_render = int(rc.get("ao_bounces", 1))
                cy.ao_bounces = cy.ao_bounces_render
        if hasattr(cy, "use_camera_cull"):
            cy.use_camera_cull = True
            cy.camera_cull_margin = 0.15
    r.use_motion_blur = rc.get("motion_blur", True)
    try:
        r.motion_blur_position = "CENTER"
    except (AttributeError, TypeError, ValueError) as exc:
        ctx.log(f"motion_blur_position not set ({exc!r})")
    r.use_persistent_data, r.film_transparent, r.threads_mode = True, False, "AUTO"
    r.image_settings.file_format = "JPEG"


def build_world(ctx: RenderContext) -> None:
    env = ctx.cfg["env"]
    w = bpy.data.worlds.new("World")
    bpy.context.scene.world, w.use_nodes = w, True
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    if env.get("hdri") and os.path.exists(env["hdri"]):
        tex, mp, tc = nt.nodes.new("ShaderNodeTexEnvironment"), nt.nodes.new("ShaderNodeMapping"), nt.nodes.new("ShaderNodeTexCoord")
        tex.image = bpy.data.images.load(env["hdri"], check_existing=True)
        mp.inputs["Rotation"].default_value = (0, 0, env.get("hdri_rot", 0.0))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = env.get("hdri_strength", 1.0)
    else:
        bg.inputs["Color"].default_value = (*env.get("world_color", (0.02, 0.02, 0.025)), 1)
        bg.inputs["Strength"].default_value = env.get("world_strength", 1.0)


def build_floor(ctx: RenderContext, col):
    fl = ctx.cfg["floor"]
    tw, th = fl["extent"]
    coat = float(fl.get("coat", 0.3))
    m = material("floor", rough=fl.get("roughness", 0.3), coat=coat, image=fl["texture"], spec=fl.get("spec", 0.55))
    sg = ShaderGraph(m)
    has_coat_rough = "coat_roughness" in fl
    coat_rough = float(fl.get("coat_roughness", 0.055))
    if "Coat Roughness" in sg.bsdf.inputs:
        sg.bsdf.inputs["Coat Roughness"].default_value = coat_rough
    if "Coat IOR" in sg.bsdf.inputs:
        sg.bsdf.inputs["Coat IOR"].default_value = float(fl.get("coat_ior", 1.52))
    if (rt := fl.get("roughness_texture")) and os.path.exists(rt):
        rtex = sg.image(rt, non_color=True)
        sg.link(rtex.outputs["Color"], sg.bsdf.inputs["Roughness"])
        if coat > 0.1 and "Coat Roughness" in sg.bsdf.inputs:
            cr = sg.node("ShaderNodeMapRange")
            if has_coat_rough:
                cr_min = coat_rough
                cr_max = max(cr_min + 0.04, min(0.20, cr_min * 3.0))
                cr.inputs["From Min"].default_value, cr.inputs["From Max"].default_value = 0.05, 0.65
                cr.inputs["To Min"].default_value, cr.inputs["To Max"].default_value = cr_min, cr_max
            else:
                cr.inputs["From Min"].default_value, cr.inputs["From Max"].default_value = 0.08, 0.65
                cr.inputs["To Min"].default_value, cr.inputs["To Max"].default_value = 0.035, 0.15
            sg.link(rtex.outputs["Color"], cr.inputs["Value"])
            sg.link(cr.outputs[0], sg.bsdf.inputs["Coat Roughness"])
    if coat > 0.1 and "Coat Normal" in sg.bsdf.inputs:
        wave = sg.node("ShaderNodeTexNoise")
        wave.inputs["Scale"].default_value, wave.inputs["Detail"].default_value = 2.8, 2.0
        sg.link(sg.node("ShaderNodeTexCoord").outputs["Object"], wave.inputs["Vector"])
        bump_str = 0.035 if fl.get("high_glare") else 0.07
        sg.link(sg.bump(wave.outputs["Fac"], distance=0.00018, strength=bump_str), sg.bsdf.inputs["Coat Normal"])
    floor = quad("floor", [(-tw / 2, -th / 2, 0), (tw / 2, -th / 2, 0), (tw / 2, th / 2, 0), (-tw / 2, th / 2, 0)], m, col)

    m2 = material("ground", color=ctx.cfg["env"].get("ground_color", (0.05, 0.05, 0.05)), rough=0.6)
    if ctx.cfg["env"]["type"] == "outdoor":
        sg = ShaderGraph(m2)
        grain = sg.node("ShaderNodeTexNoise")
        grain.inputs["Scale"].default_value = 32
        sg.link(sg.node("ShaderNodeTexCoord").outputs["Object"], grain.inputs["Vector"])
        ramp = sg.node("ShaderNodeValToRGB")
        for stop, gray in zip(ramp.color_ramp.elements, (0.035, 0.15)):
            stop.color = (gray, gray, gray, 1)
        sg.link(grain.outputs["Fac"], ramp.inputs["Fac"])
        sg.link(ramp.outputs["Color"], sg.bsdf.inputs["Base Color"])
        sg.link(sg.bump(grain.outputs["Fac"], distance=0.002, strength=0.22), sg.bsdf.inputs["Normal"])
        gx, gy = ctx.court.half_length + 4.08, ctx.court.half_width + 4.08
    else:
        gx = gy = 120.0
    mesh_object("ground", [(-gx, -gy, -0.002), (gx, -gy, -0.002), (gx, gy, -0.002), (-gx, gy, -0.002)],
                [(0, 1, 2, 3)], None, m2, col, smooth=False)
    return floor


def _pad(name, size, center, mat, col):
    ob = add_box(name, size, center, mat, col)
    bv = ob.modifiers.new("Upholstered corners", "BEVEL")
    bv.width, bv.segments, bv.harden_normals = min(size) * 0.18, 3, True
    ob.modifiers.new("Flat panels", "WEIGHTED_NORMAL")
    return ob


def _hoop_mount(ctx: RenderContext, col, hc, side, s, bbx, bt, zc, bw, bh, m_pad, m_stan) -> None:
    L, mount, back = ctx.court.half_length, hc.get("mount", "stanchion"), bbx + side * bt
    if mount in ("stanchion", "portable"):
        big = mount == "stanchion"
        _pad(f"stanchion_base_{s}", (1.4 if big else 1.8, 1.2 if big else 1.0, 1.0 if big else 0.45),
             (side * (L + (2.4 if big else 2.2)), 0, 0.5 if big else 0.225), m_pad, col)
        add_box(f"stanchion_post_{s}", (0.35, 0.35, 2.6), (side * (L + 2.0), 0, 2.3 if big else 1.6), m_stan, col)
        beam(f"stanchion_arm_{s}", (side * (L + 2.0), 0, 3.4 if big else 2.7), (back, 0, zc + 0.15), 0.18, 0.25, m_stan, col)
        if big:
            beam(f"stanchion_arm2_{s}", (side * (L + 2.0), 0, 2.2), (back, 0, zc - 0.35), 0.10, 0.12, m_stan, col)
        _pad(f"stanchion_pad_{s}", (0.4, 0.45, 2.0 if big else 1.4), (side * (L + 1.85), 0, 1.0 if big else 0.9), m_pad, col)
        cam_behind = bool(np.any(ctx.rig_positions[:, 0] * side > L + 1.0))
        if hc.get("shot_clock") and (ctx.cfg.get("start") in ("buzzer_beater", "shot_clock_violation") or not cam_behind):
            add_box(f"shotclock_box_{s}", (0.22, 0.95, 0.62), (back + side * 0.2, 0, zc + bh / 2 + 0.55),
                    material(f"shotclock_{s}", color=(0.01, 0.01, 0.01), rough=0.4), col)
            m_dig = no_emit_sampling(material(f"shotclock_face_{s}", color=(0, 0, 0), emission=(1.0, 0.12, 0.03),
                                              emit_strength=3.0, image=hc.get("shot_clock_texture"), display_cfgs=ctx.display_cfgs()))
            x, ys = back + side * 0.2 - side * 0.115, ((0.42, -0.42) if side > 0 else (-0.42, 0.42))
            quad(f"shotclock_face_{s}", [(x, ys[0], zc + bh / 2 + 0.29), (x, ys[1], zc + bh / 2 + 0.29),
                                         (x, ys[1], zc + bh / 2 + 0.81), (x, ys[0], zc + bh / 2 + 0.81)], m_dig, col)
    elif mount == "ceiling":
        Hc = ctx.room_height() - 0.3
        for dy in (-0.6, 0.6):
            beam(f"hang_{s}", (back + side * 0.08, dy, zc + bh / 2), (back + side * 0.08, dy, Hc), 0.07, 0.07, m_stan, col)
            beam(f"hang_brace_{s}", (back + side * 0.08, dy, zc - bh / 2 + 0.1), (back + side * 2.4, dy, Hc), 0.05, 0.05, m_stan, col)
        beam(f"hang_cross_{s}", (back + side * 0.08, -0.6, zc), (back + side * 0.08, 0.6, zc), 0.06, 0.06, m_stan, col)
    elif mount == "wall":
        xw = side * (max(L + ctx.cfg["env"].get("wall_gap_x", 4), float(np.abs(ctx.rig_positions[:, 0]).max()) + 3) - 0.2)
        for dy in (-0.5, 0.5):
            beam(f"wallarm_{s}", (back, dy, zc + 0.3), (xw, dy * 1.6, zc + 0.9), 0.07, 0.07, m_stan, col)
            beam(f"wallarm_lo_{s}", (back, dy, zc - 0.35), (xw, dy * 1.6, zc - 0.9), 0.06, 0.06, m_stan, col)
    else:
        px, r = side * (L + float(hc.get("pole_setback", 1.0))), float(hc.get("pole_thickness", 0.14))
        if mount == "gooseneck":
            beam(f"pole_{s}", (px, 0, 0), (px, 0, zc - 0.5), r, r, m_stan, col)
            beam(f"pole_neck_{s}", (px, 0, zc - 0.5), ((px + back) / 2, 0, zc + 0.35), r, r, m_stan, col)
            beam(f"pole_arm_{s}", ((px + back) / 2, 0, zc + 0.35), (back, 0, zc + 0.1), r * 0.9, r * 0.9, m_stan, col)
        elif mount == "double_pole":
            for dy in (-0.55, 0.55):
                beam(f"pole_{s}", (px, dy, 0), (px, dy, zc + bh / 2), r * 0.8, r * 0.8, m_stan, col)
                beam(f"pole_arm_{s}", (px, dy, zc), (back, dy, zc), r * 0.6, r * 0.6, m_stan, col)
        else:
            beam(f"pole_{s}", (px, 0, 0), (px, 0, zc + bh / 2 + 0.1), r, r, m_stan, col)
            beam(f"pole_arm_{s}", (px, 0, zc), (back, 0, zc), r * 0.8, r * 0.8, m_stan, col)
            beam(f"pole_brace_{s}", (px, 0, zc - 0.9), (back, 0, zc - 0.3), r * 0.5, r * 0.5, m_stan, col)
        if hc.get("pole_pad"):
            add_box(f"pole_pad_{s}", (r + 0.16, r + 0.16, 1.8), (px, 0, 0.9), m_pad, col)


def animate_net(ctx: RenderContext, net, rim, depth: float, chain: bool, row) -> None:
    c, T, offset = ctx.court, ctx.n_frames, ctx.gt["ball_pos"] - rim
    inside = ((np.linalg.norm(offset[:, :2], axis=1) < c.rim_radius + 0.02)
              & (offset[:, 2] < c.ball_radius) & (offset[:, 2] > -depth - c.ball_radius))
    if not np.any(inside):
        return
    rest = np.array([v.co[:] for v in net.shape_key_add(name="Rest").data])
    substeps = max(1, math.ceil(120 / ctx.cfg["fps"]))
    dt = 1.0 / (ctx.cfg["fps"] * substeps)
    disp, vel, track, cuts = np.zeros(4), np.zeros(4), np.empty((T, 4)), ctx.gt["cut"]
    for i in range(T):
        if cuts[i]:
            disp.fill(0)
            vel.fill(0)
        target = np.zeros(4)
        if inside[i]:
            tension = np.clip((c.ball_radius - offset[i, 2]) / depth, 0, 1)
            target[:3], target[3] = np.r_[offset[i, :2], -0.14] * tension, 0.055 * np.clip((tension - 0.22) / 0.65, 0, 1)
            target *= 0.70 if chain else 1.0
        for _ in range(substeps):
            vel += (400 * (target - disp) - 17 * vel) * dt
            disp += vel * dt
        track[i] = disp
    curves = {}
    for i, (name, delta) in enumerate(zip(("Side X", "Side Y", "Stretch", "Throat flare"), net_shape_offsets(rest, rim, row))):
        key = net.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", (rest + delta).astype(np.float32).ravel())
        key.slider_min = -1
        curves[(key.path_from_id("value"), 0)] = track[:, i]
    animate(net.data.shape_keys, extra=curves, cuts=ctx.cuts)


def build_hoops(ctx: RenderContext, col) -> dict:
    hc, c, objs = ctx.cfg["hoop"], ctx.court, {}
    m_rim = material("rim", color=hc.get("rim_color", (0.85, 0.25, 0.02)), rough=0.35, metal=0.6)
    m_glass = (eevee_glass_material("glass", transmission=hc.get("glass_transmission", 0.92))
               if ctx.cfg.get("render", {}).get("engine", "cycles") == "eevee"
               else material("glass", color=(0.9, 0.95, 0.95), rough=0.02,
                             transmission=hc.get("glass_transmission", 0.92), alpha=1.0, shadow_transparent=True))
    m_frame = material("bb_frame", color=hc.get("frame_color", (0.1, 0.1, 0.1)), rough=0.4, metal=0.5)
    m_pad = material("padding", color=hc.get("pad_color", (0.1, 0.15, 0.5)), rough=0.46, coat=0.16)
    m_stan = material("stanchion", color=hc.get("stanchion_color", (0.15, 0.15, 0.17)), rough=0.5, metal=0.3)
    m_net = (material("net_chain", color=(0.6, 0.6, 0.62), rough=0.35, metal=1.0) if hc.get("net") == "chain"
             else material("net", color=hc.get("net_color", (0.95, 0.95, 0.95)), rough=0.8))
    m_line = material("bb_lines", color=hc.get("square_color", (0.95, 0.95, 0.95)), rough=0.4)
    m_board = material("bb_opaque", color=hc.get("board_color", (0.85, 0.85, 0.83)),
                       rough=hc.get("board_rough", 0.45), metal=hc.get("board_metal", 0.0))
    led = no_emit_sampling(material("backboard_buzzer_led", color=(0.035, 0.001, 0.001), emission=(1.0, 0.004, 0.002)))
    keyframe_buzzer(ShaderGraph(led).bsdf.inputs["Emission Strength"], ctx.cfg.get("buzzer_remaining", ()))
    border, quads = led_perimeter(c)

    for side in (-1, 1):
        s, bbx = ("L" if side < 0 else "R"), c.backboard_x(side)
        bw, bh, bt = c.backboard_width, c.backboard_height, c.backboard_thickness
        zc, shape = c.backboard_bottom + bh / 2, hc.get("board_shape", "rect")
        glass = hc.get("backboard", "glass") == "glass" and shape == "rect"
        if shape == "fan":
            prof = c.fan_profile()
            n = len(prof)
            bb = mesh_object(f"backboard_{s}", [(bbx + side * t, y, z) for t in (0.0, bt) for y, z in prof],
                             [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
                             + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], None, m_board, col, smooth=False)
        else:
            bx_c = bbx + side * bt / 2
            bb = add_box(f"backboard_{s}", (bt, bw, bh), (bx_c, 0, zc), m_glass if glass else m_board, col)
            for tag, sz, cen, mt in (
                ("top", (bt * 1.2, bw, 0.04), (bx_c, 0, zc + bh / 2), m_frame),
                ("bot", (bt * 1.2, bw, 0.04), (bx_c, 0, zc - bh / 2), m_pad if hc.get("board_pad", True) else m_frame),
                ("l", (bt * 1.2, 0.04, bh), (bx_c, -bw / 2, zc), m_frame),
                ("r", (bt * 1.2, 0.04, bh), (bx_c, bw / 2, zc), m_frame),
            ):
                add_box(f"bb_frame_{tag}_{s}", sz, cen, mt, col)
        mesh_object(f"buzzer_led_{s}", [(bbx - side * 0.006, y, z) for y, z in border], quads, None, led, col, smooth=False)
        if glass:
            ctx.glass.add(bb.name)
        for dy, dz, sy, sz in square_bars():
            add_box(f"bb_sq_{s}", (0.005, sy, sz), (bbx - side * 0.004, dy, c.rim_height + 0.225 + dz), m_line, col)

        R0, nu, nv, rc = c.rim_radius + c.rim_tube, 48, 10, c.rim_center(side)
        verts = [(rc[0] + (R0 + c.rim_tube * math.cos(2 * math.pi * j / nv)) * math.cos(2 * math.pi * i / nu),
                  (R0 + c.rim_tube * math.cos(2 * math.pi * j / nv)) * math.sin(2 * math.pi * i / nu),
                  rc[2] + c.rim_tube * math.sin(2 * math.pi * j / nv)) for i in range(nu) for j in range(nv)]
        faces = [(i * nv + j, ((i + 1) % nu) * nv + j, ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv)
                 for i in range(nu) for j in range(nv)]
        rim = mesh_object(f"rim_{s}", verts, faces, None, m_rim, col)
        hinge_x = bbx - side * (abs(rc[0] - bbx) - R0) * 0.45
        add_box(f"rim_plate_{s}", (0.022, 0.16, 0.15), (bbx - side * 0.014, 0, rc[2] - 0.062), m_rim, col)
        for y in (-0.048, 0.048):
            beam(f"rim_hinge_cheek_{s}", (bbx - side * 0.02, y, rc[2] - 0.105), (hinge_x, y, rc[2] - 0.045), 0.019, 0.047, m_rim, col)
        vs, fs, _ = tube(0.014, 0.014, 0.014, 0.014, 0.15, segs=12, rings=2)
        mesh_object(f"rim_pin_{s}", [(hinge_x + x, z - 0.075, rc[2] - 0.045 - y) for x, y, z in vs], fs, None, m_stan, col)
        beam(f"rim_bracket_{s}", (hinge_x, 0, rc[2] - 0.045), (rc[0] + side * R0, 0, rc[2]), 0.085, 0.034, m_rim, col)
        chain, depth = hc.get("net") == "chain", 0.42
        nv_, nf_, rows = net_cords(rc, R0, depth, 0.0038 if chain else 0.003)
        net = mesh_object(f"net_{s}", nv_, nf_, None, m_net, col)
        animate_net(ctx, net, rc, depth, chain, rows)
        _hoop_mount(ctx, col, hc, side, s, bbx, bt, zc, bw, bh, m_pad, m_stan)
        objs.update({f"rim_{s}": rim, f"backboard_{s}": bb, f"net_{s}": net})
    return objs


def build_arena(ctx: RenderContext, col) -> list:
    {"arena": _arena.build_arena, "gym": _arena.build_gym, "practice": _arena.build_gym}.get(
        ctx.cfg["env"]["type"], _arena.build_outdoor)(ctx, col)
    return []


def _add_light(name, ltype, col, *, energy, color=None, loc=(0, 0, 0), rot=None, shadow=True, **attrs):
    L = bpy.data.lights.new(name, ltype)
    L.energy = energy
    if color is not None:
        L.color = color
    if not shadow and hasattr(L, "use_shadow"):
        L.use_shadow = False
    for k, v in attrs.items():
        setattr(L, k, v)
    ob = bpy.data.objects.new(name, L)
    col.objects.link(ob)
    ob.location = loc
    if rot is not None:
        ob.rotation_euler = rot
    return ob


def _shadow_light_indices(nx: int, ny: int, max_shadows: int = 4) -> set[tuple[int, int]]:
    """Choose up to `max_shadows` symmetric grid cells to cast shadows (keeps overhead EEVEE shadow maps fast)."""
    if nx * ny <= max_shadows:
        return {(i, j) for i in range(nx) for j in range(ny)}
    if ny >= 2 and max_shadows >= 4:
        off = nx // 4
        i_set = {off, nx - 1 - off}
        j_set = {0, ny - 1}
        return {(i, j) for i in i_set for j in j_set}
    i_pick = np.linspace(0, nx - 1, min(nx, max_shadows)).round().astype(int)
    return {(int(i), 0) for i in i_pick}


def build_lights(ctx: RenderContext, col) -> None:
    env, c = ctx.cfg["env"], ctx.court
    lc_a = np.asarray(env.get("light_color", (1.0, 0.97, 0.92)), float)
    wb = float(ctx.cfg["render"].get("white_balance", 0.8))
    lc = tuple(float(x) for x in (lc_a * (1 - wb) + wb * lc_a.mean()))
    kind = env["type"]
    if kind == "outdoor":
        has_hdri = bool(env.get("hdri") and os.path.isfile(env["hdri"]))
        # Always add a directional sun key outdoors (scaled when paired with an HDRI) so overcast HDRIs still give crisp 3D modeling & ground shadows.
        if has_hdri and bpy.context.scene.world and bpy.context.scene.world.use_nodes:
            bg = next((n for n in bpy.context.scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
            if bg is not None:
                bg.inputs["Strength"].default_value = float(env.get("hdri_strength", 1.0)) * 0.65
        el_deg = float(np.clip(env.get("sun_elev", 40), 25.0, 48.0)) if has_hdri else float(env.get("sun_elev", 45))
        el, az = math.radians(el_deg), math.radians(env.get("sun_az", 30))
        sun_e = float(env.get("sun_strength", 4.0)) * (0.70 if has_hdri else 1.0)
        _add_light("sun", "SUN", col, energy=sun_e, color=lc,
                   rot=(math.pi / 2 - el, 0, az + math.pi / 2), angle=math.radians(min(float(env.get("sun_angle", 1.2)), 1.6) if has_hdri else float(env.get("sun_angle", 1.0))))
        return
    n, power, sz = env.get("n_lights", 12), env.get("light_power", 2500.0), env.get("light_size", 2.0)
    h = min(max(env.get("light_height", 16.0), float(ctx.rig_positions[:, 2].max()) + 1.6),
            ctx.room_height() - (2.6 if kind == "arena" else 0.9))
    nx = max(2, int(round(math.sqrt(n * 2))))
    ny = max(1, n // nx)
    shadow_cells = ({(i, j) for i in range(nx) for j in range(ny)} if ctx.quality == "high"
                    else _shadow_light_indices(nx, ny, max_shadows=4))
    fix_pos = []
    extra = dict(spread=math.radians(env.get("light_spread", 105.0))) if kind == "arena" else {}
    for i in range(nx):
        for j in range(ny):
            x, y = (i / (nx - 1) - 0.5) * c.length * 1.05, (((j + 0.5) / ny - 0.5) * c.width * 1.1 if ny > 1 else 0)
            _add_light(f"L{i}_{j}", "AREA", col, energy=power, color=lc, loc=(x, y, h),
                       shadow=((i, j) in shadow_cells),
                       shape="RECTANGLE", size=sz, size_y=sz * (2.5 if kind == "gym" else 1.0), **extra)
            fix_pos.append((x, y, h + 0.12))
    if fix_pos:
        m_fix = no_emit_sampling(material("luminaire", color=(0.95, 0.95, 0.95), emission=lc, emit_strength=env.get("fixture_emit", 24.0)))
        m_house = material("luminaire_body", color=(0.08, 0.08, 0.09), rough=0.5, metal=0.5)
        fs = (min(sz, 1.2), min(sz * (2.5 if kind == "gym" else 1.0), 2.4), 0.03)
        for lum_ob in (
            boxes_mesh("luminaires", fix_pos, np.tile(fs, (len(fix_pos), 1)), m_fix, col),
            boxes_mesh("luminaire_bodies", [(p[0], p[1], p[2] + 0.14) for p in fix_pos],
                       np.tile((fs[0] + 0.1, fs[1] + 0.1, 0.22), (len(fix_pos), 1)), m_house, col),
        ):
            if lum_ob is not None:
                tag_far_bg(lum_ob)
                for attr in ("visible_diffuse", "visible_shadow", "visible_transmission"):
                    if hasattr(lum_ob, attr):
                        setattr(lum_ob, attr, False)
    if kind == "arena":
        for k, (x, y) in enumerate(((0, 1), (0, -1), (1, 0), (-1, 0), (0.6, 0.8), (-0.6, 0.8), (0.6, -0.8), (-0.6, -0.8))):
            _add_light(f"house{k}", "AREA", col, energy=power * n * env.get("house_light", 0.08), color=lc,
                       loc=(x * (c.half_length + 16), y * (c.half_width + 16), h), shadow=False, size=12)
        # Angled stadium rim/backlights give broadcast silhouette separation on shoulders, hair, and jerseys.
        for k, sx in enumerate((-0.45, 0.45)):
            _add_light(f"rim{k}", "AREA", col, energy=power * 0.55, color=lc,
                       loc=(sx * c.length, c.half_width + 10.0, min(h - 2.0, 12.0)),
                       rot=(math.radians(-52), 0, 0), shadow=False, size=4.5, size_y=1.6,
                       spread=math.radians(78))
    if env.get("fill", 0) > 0:
        _add_light("fill", "AREA", col, energy=env["fill"], loc=(0, -c.width * 1.4, 10),
                   rot=(math.radians(55), 0, 0), shadow=False, size=8)


# --------------------------------------------------------------------------- Materials, people, ball, camera
_CLOSEUP_CAMS = ("courtside_handheld", "baseline_low", "under_basket", "director")


def skin_material(name, tex_path, tint, fallback, scalp_color=None, *, quality: str = "default", closeup: bool = True):
    detailed = quality in ("default", "high")
    sss = 0.10 if detailed else (0.06 if quality == "draft" else 0.0)
    m = material(name, color=fallback, rough=0.55, sss=sss, spec=0.33)
    sg = ShaderGraph(m)
    b = sg.bsdf
    if sss > 0:
        if hasattr(b, "subsurface_method"):
            b.subsurface_method = "RANDOM_WALK" if (closeup or quality == "high") else "BURLEY"
        b.inputs["Subsurface Radius"].default_value, b.inputs["Subsurface Scale"].default_value = (1.0, 0.42, 0.20), 0.0016
    rest = sg.node("ShaderNodeAttribute", attribute_name="rest_co").outputs["Vector"]

    def tissue_noise(scale, detail):
        node = sg.node("ShaderNodeTexNoise")
        sg.link(rest, node.inputs["Vector"])
        node.inputs["Scale"].default_value, node.inputs["Detail"].default_value = scale, detail
        return node.outputs["Fac"]

    color = (*fallback[:3], 1.0)
    pores = None
    if tex_path and os.path.isfile(tex_path):
        tn = sg.node("ShaderNodeVectorMath", operation="MULTIPLY")
        tn.inputs[1].default_value = tint[:3]
        sg.link(sg.image(tex_path).outputs["Color"], tn.inputs[0])
        color = tn.outputs[0]
    # Diffuse maps are tinted to match a mean complexion. Compress only
    # their bright tail to retain facial detail under direct arena lights.
    maximum = sg.node("ShaderNodeSeparateColor")
    sg._set_or_link(maximum.inputs[0], color)
    peak = sg.math("MAXIMUM", sg.math("MAXIMUM", maximum.outputs[0], maximum.outputs[1]), maximum.outputs[2])
    excess = sg.math("MAXIMUM", sg.math("SUBTRACT", peak, 0.35), 0.0)
    exposure = sg.math("DIVIDE", 1.0, sg.math("MULTIPLY_ADD", excess, 1.58, 1.0))
    color = sg.mix_rgba(1.0, color, exposure, blend_type="MULTIPLY")
    # Retain centimetre-scale tone and oil variation at draft resolution
    # and for asset packs without a skin texture or specular map.
    zones = tissue_noise(15.0, 2.5)
    grain = tissue_noise(98.0, 2.0)
    warmth = sg.node("ShaderNodeAttribute", attribute_name="skin_warmth").outputs["Fac"]
    pigment = sg.mix_rgba(warmth, (1, 1, 1, 1), (0.96, 0.81, 0.77, 1))
    tone = sg.math("MULTIPLY_ADD", zones, 0.32, sg.math("MULTIPLY_ADD", grain, 0.16, 0.76))
    color = sg.mix_rgba(1.0, sg.mix_rgba(1.0, color, pigment, blend_type="MULTIPLY"), tone, blend_type="MULTIPLY")
    rough = sg.node("ShaderNodeMapRange", clamp=True)
    rough.inputs["From Min"].default_value, rough.inputs["From Max"].default_value = 0.26, 0.74
    rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.64, 0.42
    sg.link(zones, rough.inputs["Value"])
    sg.link(rough.outputs[0], b.inputs["Roughness"])
    if "Coat Weight" in b.inputs:
        sg.link(sg.math("MULTIPLY", sg.math("POWER", zones, 3), 0.43), b.inputs["Coat Weight"])
        b.inputs["Coat Roughness"].default_value = 0.29
        if "Coat IOR" in b.inputs:
            b.inputs["Coat IOR"].default_value = 1.38
    bump = sg.node("ShaderNodeBump")
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.36, 0.00068
    sg.link(grain, bump.inputs["Height"])
    sg.link(bump.outputs["Normal"], b.inputs["Normal"])
    if detailed or scalp_color is not None:
        pores = tissue_noise(870.0, 1.5)
    if detailed:
        sg.link(sg.bump(pores, distance=0.00016, strength=0.28, normal=bump.outputs["Normal"]), b.inputs["Normal"])
    if tex_path:
        stem = os.path.splitext(tex_path)[0].removesuffix("_diffuse")
        for suffix in ("_NRM.png", "_SPEC.png"):
            if not os.path.isfile(stem + suffix):
                continue
            detail = sg.image(stem + suffix, non_color=True)
            if suffix == "_NRM.png":
                normal = sg.node("ShaderNodeNormalMap")
                normal.inputs["Strength"].default_value = 0.45
                sg.link(detail.outputs["Color"], normal.inputs["Color"])
                sg.link(normal.outputs["Normal"], bump.inputs["Normal"])
            else:
                rough.inputs["From Min"].default_value, rough.inputs["From Max"].default_value = 0.0, 1.0
                rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.64, 0.38
                sg.link(detail.outputs["Color"], rough.inputs["Value"])
    if scalp_color is not None:
        edge = sg.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        edge.inputs["From Min"].default_value, edge.inputs["From Max"].default_value = 0.0, 0.008
        sg.link(sg.node("ShaderNodeAttribute", attribute_name="scalp_distance").outputs["Fac"], edge.inputs["Value"])
        cov = sg.math("MULTIPLY", sg.math("MULTIPLY_ADD", pores, 0.38, 0.59), edge.outputs[0])
        color = sg.mix_rgba(cov, color, (*scalp_color[:3], 1))
    if hasattr(color, "node"):
        sg.link(color, b.inputs["Base Color"])
    return m


def _dithered(mat) -> None:
    try:
        mat.surface_render_method = "DITHERED"
    except (AttributeError, TypeError, ValueError) as exc:
        print(f"[sim2rim] {mat.name}: surface_render_method not set ({exc!r})", flush=True)


def card_material(name, tex_path, tint, rough=0.55, strands=False, *, quality: str = "default"):
    sg = ShaderGraph.new(name)
    sg.bsdf.inputs["Roughness"].default_value = rough
    sg.bsdf.inputs["Specular IOR Level"].default_value = 0.18 if strands else 0.26
    tint = np.maximum(tint, (0.014, 0.010, 0.008)) if strands else tint
    sg.bsdf.inputs["Base Color"].default_value = (*tint[:3], 1)
    if tex_path and os.path.exists(tex_path):
        tex, bw = sg.image(tex_path), sg.node("ShaderNodeRGBToBW")
        sg.link(tex.outputs["Color"], bw.inputs["Color"])
        lift = sg.math("SQRT", bw.outputs["Val"])
        shade = sg.node("ShaderNodeVectorMath", operation="SCALE")
        shade.inputs[0].default_value = tint[:3]
        sg.link(sg.math("MULTIPLY", lift, 2.2), shade.inputs["Scale"])
        sg.link(shade.outputs[0], sg.bsdf.inputs["Base Color"])
        if strands and quality in ("default", "high"):
            sg.link(sg.bump(lift, distance=0.00045, strength=0.22), sg.bsdf.inputs["Normal"])
        sg.link(tex.outputs["Alpha"], sg.bsdf.inputs["Alpha"])
        if strands:
            sg.shadow_transparent(alpha_socket=tex.outputs["Alpha"])
    _dithered(sg.mat)
    return sg.mat


def eye_material(name, tex_path):
    m = material(name, color=(0.8, 0.8, 0.8), rough=0.22, coat=0.25, image=tex_path, spec=0.32)
    sg = ShaderGraph(m)
    iris = sg.node("ShaderNodeHueSaturation")
    iris.inputs["Saturation"].default_value = 0.63
    sg.link(next(n for n in sg.nodes if n.type == "TEX_IMAGE").outputs["Color"], iris.inputs["Color"])
    sg.link(iris.outputs["Color"], sg.bsdf.inputs["Base Color"])
    return m


def decal_material(path):
    sg = ShaderGraph.new("decal_" + os.path.basename(path))
    tex = sg.image(path)
    sg.link(tex.outputs["Color"], sg.bsdf.inputs["Base Color"])
    sg.link(tex.outputs["Alpha"], sg.bsdf.inputs["Alpha"])
    sg.bsdf.inputs["Roughness"].default_value = 0.6
    sg.shadow_transparent()
    _dithered(sg.mat)
    return sg.mat


def build_people(ctx: RenderContext, col_root) -> list[dict]:
    gt, q = ctx.gt, ctx.quality
    joints = gt["joints"]
    ball, cuts, holders = (gt[k] if k in gt else None for k in ("ball_pos", "cut", "ball_holder"))
    anim = lambda ob, loc=None, quat=None, extra=None: animate(ob, loc=loc, quat=quat, extra=extra, cuts=ctx.cuts)
    card_fn = lambda name, tp, tint, rough=0.55, strands=False: card_material(name, tp, tint, rough=rough, strands=strands, quality=q)
    closeup = ctx.cfg.get("camera", "") in _CLOSEUP_CAMS
    out = []
    for k, p in enumerate(ctx.cfg["people"]):
        col = bpy.data.collections.new(f"person_{p['pid']}")
        col_root.children.link(col)
        scalp = p["hair_color"] if p.get("hair", True) and p.get("hair_style") in (None, *CAP_UNDER) else None
        hm = dict(
            skin=skin_material(f"hskin_{k}", p.get("skin_texture"), p.get("skin_tint", (1, 1, 1)), p["skin"], scalp, quality=q, closeup=closeup),
            card=card_fn, eye_tex=eye_material,
            eye=material(f"eye_{k}", color=(0.75, 0.72, 0.68), rough=0.15),
            jersey=material(f"hjersey_{k}", color=p["jersey_color"], rough=0.62, spec=0.38, sss=0.0),
            shorts=material(f"hshorts_{k}", color=p["shorts_color"], rough=0.60, spec=0.40),
            shoe=shoe_material(f"hshoe_{k}", "", p["shoe_color"]),
            sock=material(f"hsock_{k}", color=p["sock_color"], rough=0.8),
        )
        objs, _ = build_human(
            p, J, joints[:, k], hm, col, anim, decal_mat_fn=decal_material,
            seed=ctx.cfg.get("seed", 0), fps=ctx.cfg["fps"], ball=ball, cuts=cuts, ball_radius=ctx.court.ball_radius,
            possession=holders == p["pid"] if holders is not None else None, court=ctx.court,
            releases=[e for e in ctx.cfg.get("events", []) if e.get("player") == p["pid"]
                      and e["type"] in HAND_EVENTS],
            micro_bump=True,
        )
        for ob in objs:
            set_ray_visibility(ob, motion_steps=1)
        out.append(dict(pid=p["pid"], objs=objs, collection=col))
    compress_jerseys(out, joints, ctx.cuts)
    return out


def build_ball(ctx: RenderContext, col):
    v, f, uv = sphere(ctx.court.ball_radius, 32, 16)
    bc = ctx.cfg["ball"]
    m = material("ball", image=bc["texture"], rough=bc.get("roughness", 0.55), coat=0.08, spec=0.45)
    height = panel_height(1024, 512, bc.get("seam_width", 0.0225))
    image = bpy.data.images.new("Ball channel profile", width=1024, height=512, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    pixels = np.ones((*height.shape, 4), np.float32)
    pixels[:, :, :3] = height[:, :, None]
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    sg = ShaderGraph(m)
    if "Coat Roughness" in sg.bsdf.inputs:
        sg.bsdf.inputs["Coat Roughness"].default_value = 0.28
    channel, grain_nrm = sg.node("ShaderNodeTexImage", image=image), None
    if ctx.quality in ("default", "high"):
        pebble = sg.node("ShaderNodeTexVoronoi")
        pebble.inputs["Scale"].default_value = 145
        sg.link(sg.node("ShaderNodeTexCoord").outputs["Generated"], pebble.inputs["Vector"])
        grain_nrm = sg.bump(pebble.outputs["Distance"], distance=0.00043, strength=channel.outputs["Color"], invert=True)
    sg.link(sg.bump(channel.outputs["Color"], distance=0.0015, normal=grain_nrm), sg.bsdf.inputs["Normal"])
    roughness = sg.node("ShaderNodeMapRange")
    roughness.inputs["To Min"].default_value, roughness.inputs["To Max"].default_value = 0.37, bc.get("roughness", 0.55)
    sg.link(channel.outputs["Color"], roughness.inputs["Value"])
    sg.link(roughness.outputs["Result"], sg.bsdf.inputs["Roughness"])
    ob = mesh_object("ball", v, f, uv, m, col)
    animate(ob, loc=ctx.gt["ball_pos"], quat=ctx.gt["ball_quat"], cuts=ctx.cuts)
    return ob


def build_camera(ctx: RenderContext, cam=None):
    if cam is None:
        cam_d = bpy.data.cameras.new("cam")
        cam_d.sensor_fit, cam_d.clip_start, cam_d.clip_end = "HORIZONTAL", 0.1, 400
        cam = bpy.data.objects.new("cam", cam_d)
        bpy.context.scene.collection.objects.link(cam)
        bpy.context.scene.camera = cam
    else:
        cam_d = cam.data
    # K is per frame (f_mm, sensor_w): keyframe the sensor too (shots may switch sensors at cuts). With the
    # lens-distortion overscan the sensor widens with the raster so fx (and the central crop) is unchanged.
    sensor = np.asarray(ctx.gt["cam_sensor"], float)
    ox, _ = getattr(ctx, "overscan", None) or (0, 0)
    if ox:
        sensor = sensor * ((ctx.cfg["width"] + 2 * ox) / ctx.cfg["width"])
    cam_d.sensor_width = float(sensor[0])
    animate(cam, loc=ctx.gt["cam_pos"], quat=rot_to_quat(ctx.gt["cam_R_blender"]), cuts=ctx.camera_cuts)
    cam_curves, rc = {("lens", 0): ctx.gt["cam_f"]}, ctx.cfg["render"]
    if np.any(sensor != sensor[0]):
        cam_curves[("sensor_width", 0)] = sensor
    if rc.get("dof", True):
        r = np.random.default_rng([int(ctx.cfg.get("seed", 0)), 555])
        cam_d.dof.use_dof = True
        closeup_cam = ctx.cfg.get("camera", "") in ("courtside_handheld", "baseline_low", "under_basket")
        f_opts = [2.8, 4.0, 4.0, 5.6, 8.0] if closeup_cam else [8.0, 11.0, 11.0, 16.0]
        cam_d.dof.aperture_fstop = float(rc.get("fstop", r.choice(f_opts)))
        dist = np.linalg.norm(np.asarray(ctx.gt["ball_pos"], float) - np.asarray(ctx.gt["cam_pos"], float), axis=-1)
        cam_curves[("dof.focus_distance", 0)] = np.maximum(smooth_within_shots(dist, ctx.camera_cuts), 1.0)
    else:
        cam_d.dof.use_dof = False
    animate(cam_d, extra=cam_curves, cuts=ctx.camera_cuts, action_name="cam_lens")
    return cam


def _save_scene_blend(ctx: RenderContext, people: list[dict], table: dict, *, out_dir: str | None = None) -> str:
    """Save a portable, compressed `scene.blend` with sim2rim metadata for fast GPU `--load-blend`."""
    base_dir = os.path.abspath(out_dir or ctx.clip_root)
    scene = bpy.context.scene
    scene["sim2rim_id_table"] = json.dumps({k: list(v) for k, v in table.items()})
    scene["sim2rim_glass"] = json.dumps(sorted(ctx.glass))
    scene["sim2rim_person_objs"] = json.dumps({str(pe["pid"]): [ob.name for ob in pe["objs"]] for pe in people})
    for image in bpy.data.images:
        if image.source in ("FILE", "SEQUENCE") and image.filepath and not image.packed_file:
            path = os.path.abspath(bpy.path.abspath(image.filepath))
            try:
                in_base = os.path.commonpath((path, base_dir)) == base_dir
            except ValueError:
                in_base = False
            if in_base:
                image.filepath = "//" + os.path.relpath(path, base_dir).replace(os.sep, "/")
            elif image.source == "FILE":
                image.pack()
    target = os.path.join(base_dir, "scene.blend")
    tmp = os.path.join(base_dir, f".scene.{os.getpid()}.blend")
    try:
        bpy.ops.wm.save_as_mainfile(filepath=tmp, compress=True, relative_remap=False)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    ctx.log("saved compressed blend", target)
    return target


def _load_scene_blend(ctx: RenderContext):
    """Open a prebuilt `scene.blend`, reconfigure render device for this host, and restore scene handles."""
    bpy.ops.wm.open_mainfile(filepath=ctx.load_blend)
    setup_render(ctx)
    scene = bpy.context.scene
    ctx.glass = set(json.loads(scene.get("sim2rim_glass", "[]")))
    raw_table = json.loads(scene.get("sim2rim_id_table", "{}"))
    table = {k: tuple(v) for k, v in raw_table.items()}
    raw_people = json.loads(scene.get("sim2rim_person_objs", "{}"))
    people = [
        dict(pid=int(pid), objs=[bpy.data.objects[n] for n in names if n in bpy.data.objects])
        for pid, names in raw_people.items()
    ]
    ball = bpy.data.objects.get("ball")
    hoops = {k: bpy.data.objects[k] for k in ("rim_L", "rim_R", "backboard_L", "backboard_R", "net_L", "net_R")
             if k in bpy.data.objects}
    cam = build_camera(ctx, scene.camera)
    ctx.log("scene loaded from blend", ctx.load_blend)
    return people, ball, hoops, cam, table


def run(ctx: RenderContext) -> None:
    ctx.log("clip", ctx.clip_dir, "frames", ctx.n_frames, "stage", ctx.stage, "views", len(ctx.view_dirs))
    if ctx.load_blend:
        people, ball, hoops, cam, table = _load_scene_blend(ctx)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        setup_render(ctx)
        sc = bpy.context.scene.collection
        col_people, col_env = bpy.data.collections.new("people"), bpy.data.collections.new("env")
        sc.children.link(col_people)
        people = build_people(ctx, col_people)
        build_world(ctx)
        floor, hoops = build_floor(ctx, col_env), build_hoops(ctx, col_env)
        build_arena(ctx, col_env)
        build_lights(ctx, col_env)
        sc.children.link(col_env)
        ball, cam = build_ball(ctx, sc), build_camera(ctx)
        table = id_colors(people, ball, hoops, floor)
        ctx.log("scene built")
        if ctx.stage in ("build", "build_labels") or (ctx.cfg.get("save_blend") and ctx.stage in ("all", "rgb", "rgb_id", "rgb_labels")):
            _save_scene_blend(ctx, people, table, out_dir=ctx.clip_root)

    if ctx.stage == "build":
        return

    if ctx.stage in ("all", "labels", "cpu", "build_labels", "rgb_labels"):
        all_frames = label_pass_views(ctx, people, ball, hoops, ctx.view_dirs)
        f0, f1 = label_frame_range(ctx)
        id_colors_json = {k: list(v) for k, v in table.items()}
        for view_dir, frames in zip(ctx.view_dirs, all_frames):
            out_path = os.path.join(view_dir, "render_labels.json")
            tmp_path = f"{out_path}.{os.getpid()}.tmp"
            try:
                with open(tmp_path, "w") as out_f:
                    # frame_start/frame_end: 0-based half-open range; each record carries its absolute "frame".
                    json.dump(dict(frames=frames, frame_start=f0, frame_end=f1, id_colors=id_colors_json), out_f)
                os.replace(tmp_path, out_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        ctx.log(f"labels done ({len(ctx.view_dirs)} view(s))")
    if ctx.stage in ("build_labels", "labels"):
        return

    id_hide = [o for o in bpy.data.objects if is_occluder_excluded(o, ctx.glass)]
    card_hide, card_cuts = id_alpha_cuts([ob for pe in people for ob in pe["objs"]]) if ctx.stage in ("all", "id", "cpu", "rgb_id") else ([], [])

    for vi, view_dir in enumerate(ctx.view_dirs):
        if vi > 0:
            ctx.switch_view(view_dir)
            _apply_view_scene_settings(ctx)
            cam = build_camera(ctx, cam)
            ctx.log(f"switched to view {vi + 1}/{len(ctx.view_dirs)}: {os.path.basename(view_dir)}")
        frames_dir = os.path.join(ctx.clip_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        if ctx.stage in ("all", "id", "cpu", "rgb_id"):
            id_dir = os.path.join(ctx.clip_dir, "frames_id")
            os.makedirs(id_dir, exist_ok=True)
            render_id_pass(id_dir, id_hide + card_hide, card_cuts)
            ctx.log("id pass done")
        if ctx.stage in ("all", "rgb", "rgb_id", "rgb_labels"):
            s = bpy.context.scene
            s.render.filepath = os.path.join(frames_dir, "rgb_")
            s.render.image_settings.file_format, s.render.image_settings.color_mode = "JPEG", "RGB"
            auto_exposure(ctx, s)
            only = [int(x) for x in os.environ.get("SIM2RIM_FRAMES", "").split(",") if x.strip()]
            if only:
                for fr in only:
                    s.frame_set(min(max(fr, 1), ctx.n_frames))
                    s.render.filepath = os.path.join(frames_dir, f"rgb_{s.frame_current:04d}.jpg")
                    bpy.ops.render.render(write_still=True)
            else:
                bpy.ops.render.render(animation=True)
            ctx.log("rgb done")


_DAEMON_SENTINEL = "__SIM2RIM_DONE__ "


def _run_daemon() -> None:
    """Serve multiple clip render jobs inside one warm Blender process (JSON-lines over stdin)."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            print(_DAEMON_SENTINEL + json.dumps({"ok": False, "error": f"bad request: {exc}"}), flush=True)
            continue
        if req.get("cmd") == "quit":
            break
        prev_frames = os.environ.get("SIM2RIM_FRAMES")
        prev_dev = os.environ.get("SIM2RIM_DEVICE")
        if "frames" in req and req["frames"] is not None:
            os.environ["SIM2RIM_FRAMES"] = str(req["frames"])
        if req.get("device") is not None:
            os.environ["SIM2RIM_DEVICE"] = str(req["device"])
        ctx = None
        try:
            ctx = RenderContext.from_dir(
                req["clip_dir"],
                stage=req.get("stage", "all"),
                view_dirs=req.get("views") or None,
                frame_start=req.get("frame_start"),
                frame_end=req.get("frame_end"),
                load_blend=req.get("load_blend"),
            )
            run(ctx)
            print(_DAEMON_SENTINEL + json.dumps({"ok": True}), flush=True)
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(_DAEMON_SENTINEL + json.dumps({"ok": False, "error": str(exc)}), flush=True)
        finally:
            if ctx is not None:
                ctx.close()
            if prev_frames is None:
                os.environ.pop("SIM2RIM_FRAMES", None)
            else:
                os.environ["SIM2RIM_FRAMES"] = prev_frames
            if prev_dev is None:
                os.environ.pop("SIM2RIM_DEVICE", None)
            else:
                os.environ["SIM2RIM_DEVICE"] = prev_dev


def main(argv: list[str] | None = None) -> None:
    raw = sys.argv if argv is None else argv
    args = raw[raw.index("--") + 1:] if "--" in raw else list(raw)
    if "--daemon" in args:
        _run_daemon()
        return
    ctx = RenderContext.from_argv(raw)
    try:
        run(ctx)
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
