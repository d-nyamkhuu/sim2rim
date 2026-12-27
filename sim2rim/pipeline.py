"""End-to-end clip generation: simulate → camera → randomize scene → render (Blender) → labels."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import pipeline_scene as scene_assets
from .bridge import simulate
from .camera import CAMERA_TYPES, CameraOperator, camera_arrays
from .clip import staged_clip, view_dirs
from .clip_cache import render_assets_dir
from .core.paths import portabilize_scene
from .core.rng import SeedStreams
from .pipeline_blender import _mpfb_cmd, run_blender
from .pipeline_config import ENVIRONMENTS, PHASES, QUALITY, ClipConfig, _json_default
from .pipeline_markers import (
    CPU_READY_MARKER, DONE_MARKER, PREPARED_MARKER, RENDERED_MARKER,
    _complete_passes, _extend_exports, _require_prepared, _scene_available,
    is_clip_done, is_phase_done, mark_clip_done, mark_phase_done,
)
from .pipeline_people import _report_body_selection, human_variant, sample_kits, sample_people
from .pipeline_scene import sample_board_shape
from .sim.events import preferred_start
from .world import WORLD_FILE, WORLD_VERSION, WorldTimeline

# Keep the original pipeline imports available to workers and asset tools.
from .pipeline_blender import BlenderDaemon, _MPFB_OK, blender_command, blender_timeout, close_blender_daemons  # noqa: F401
from .pipeline_config import config_fingerprint  # noqa: F401
from .pipeline_people import (  # noqa: F401
    HAIR, RACES, RACE_MIX, RACE_SKIN, SKIN, SKIN_TEX, TEAM_COLORS,
    eye_texture, pick_extras, skin_texture,
)
from .pipeline_scene import GYM_WALLS, pick_hdri  # noqa: F401


def randomize_scene(cfg: ClipConfig, game, rng, clip_dir, env_type=None):
    """Build shared clip assets in sampling order, before any view-specific camera draws."""
    c, adir = game.c, os.path.join(clip_dir, "assets")
    os.makedirs(adir, exist_ok=True)
    env_type = env_type or cfg.environment or str(rng.choice(ENVIRONMENTS))
    surface, logo_rng = scene_assets.make_floor(c, rng, env_type, adir, cfg.seed)
    colors = sample_kits(rng)
    bake_cmd = _mpfb_cmd(cfg)
    people = sample_people(cfg, game, rng, colors.uniforms, bake_cmd=bake_cmd, variant=human_variant)
    if cfg.render and cfg.mpfb and bake_cmd is None:
        _report_body_selection(people)

    ball = scene_assets.make_ball(cfg.seed, env_type, adir)
    env = scene_assets.sample_environment(rng, env_type, adir)
    # Clothing, venue and hoop details continue a shared stream in this order.
    details = np.random.default_rng([int(cfg.seed), 991])
    teams = scene_assets.brand_venue(cfg.seed, c, adir, env, surface, colors, people, details, logo_rng)
    scene_assets.light_venue(cfg, env, details, rng)
    hoop = scene_assets.make_hoop(c, rng, details, colors.home, env_type, adir)
    ball["roughness"] = float(rng.uniform(0.45, 0.7))
    return dict(env=env, floor=surface.material, people=people, ball=ball, hoop=hoop,
                court_style={k: (list(v) if isinstance(v, tuple) else v) for k, v in surface.style.items()}, teams=teams)


def generate_clip(cfg: ClipConfig, out_dir: str, progress=print, env: dict | None = None, *, phase: str = "all"):
    """Generate one clip (or one decoupled phase: `prepare`, `cpu-build`, `render`, `finish`, or `all`).

    `env` overrides environment variables for the Blender processes of this clip only (e.g. the GPU a worker
    thread is bound to), so concurrent callers never race on `os.environ`."""
    env = dict(env or {})
    token = render_assets_dir.set(env.get("SIM2RIM_ASSETS_DIR") if cfg.render else None)
    try:
        return _generate_clip(cfg, out_dir, progress, env, phase)
    finally:
        render_assets_dir.reset(token)


def _generate_clip(cfg, out_dir, progress, env, phase):
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase!r}; expected one of {', '.join(PHASES)}")
    t_start = time.time()
    eff_env = {**os.environ, **env}

    if phase == "finish" and is_clip_done(out_dir, cfg):
        progress(f"[sim2rim] already finished → {out_dir}")
        return os.path.realpath(out_dir)
    if _extend_exports(cfg, out_dir, phase=phase):
        progress(f"[sim2rim] reused saved master records → {out_dir}")
        return os.path.realpath(out_dir)

    if phase in ("all", "prepare"):
        with staged_clip(out_dir) as clip_dir:
            prepare_clip(cfg, clip_dir, progress)
            if phase == "prepare":
                mark_phase_done(clip_dir, PREPARED_MARKER, cfg)
            else:
                views = view_dirs(clip_dir)
                if cfg.render:
                    _render_fresh(cfg, views, progress, env, eff_env)
                finish_clip(cfg, clip_dir)
        clip_dir = os.path.realpath(out_dir)
        label = "prepare" if phase == "prepare" else "clip"
        progress(f"[sim2rim] {label} done in {time.time() - t_start:.1f}s → {clip_dir}")
        return clip_dir

    _require_prepared(out_dir, phase, cfg)
    with staged_clip(out_dir, reuse=True, discard=_discard_for(phase)) as clip_dir:
        views = view_dirs(clip_dir)
        if phase == "cpu-build":
            _build_phase(cfg, clip_dir, views, env)
        elif phase == "render":
            _render_phase(cfg, clip_dir, views, env, out_dir)
        else:
            _finish_phase(cfg, clip_dir, views)
    progress(f"[sim2rim] {phase} done in {time.time() - t_start:.1f}s → {out_dir}")
    return os.path.realpath(out_dir)


def _discard_for(phase):
    """Keep only upstream artifacts when staging a single downstream phase."""
    discard = {"video.mp4", "overlay.mp4", "labels", "master.jsonl", "cameras.json", DONE_MARKER}
    if phase != "finish":
        discard.update(("frames", "frames_id", RENDERED_MARKER))
    if phase == "cpu-build":
        discard.update(("scene.blend", "render_labels.json", CPU_READY_MARKER))
    return discard


def _build_phase(cfg, clip_dir, views, env):
    if cfg.render:
        view_kw = {"views": views} if len(views) > 1 else {}
        stage = "build" if cfg.video_only else "build_labels"
        run_blender(cfg, views[0], stage=stage, log_path=os.path.join(clip_dir, "blender_build.log"),
                    env={**env, "SIM2RIM_DEVICE": "cpu"}, **view_kw)
        if not cfg.video_only and not all(Path(v, "render_labels.json").is_file() for v in views):
            raise RuntimeError("CPU build did not produce all requested ray labels")
    mark_phase_done(clip_dir, CPU_READY_MARKER, cfg, extra={
        "has_blend": cfg.render, "has_labels": cfg.render and not cfg.video_only,
    })


def _render_stage(cfg, *, separate_labels):
    if cfg.video_only:
        return "rgb"
    if separate_labels:
        return "rgb_id" if cfg.id_pass else "rgb"
    return "all" if cfg.id_pass else "rgb_labels"


def _render_phase(cfg, clip_dir, views, env, out_dir):
    if cfg.render:
        view_kw = {"views": views} if len(views) > 1 else {}
        # An interrupted or stale build must never supply the labels
        # or geometry for a fresh render.
        built = is_phase_done(clip_dir, "cpu-build", cfg)
        if not built:
            Path(clip_dir, "scene.blend").unlink(missing_ok=True)
            Path(clip_dir, CPU_READY_MARKER).unlink(missing_ok=True)
            for view in views:
                Path(view, "render_labels.json").unlink(missing_ok=True)
        stage = _render_stage(cfg, separate_labels=built)
        run_blender(cfg, views[0], stage=stage, log_path=os.path.join(views[0], "blender_rgb.log"),
                    env=env or None, load_blend=os.path.abspath(Path(out_dir, "scene.blend")) if built else None,
                    **view_kw)
        _check_render(cfg, views)
    mark_phase_done(clip_dir, RENDERED_MARKER, cfg, extra={"renderer": cfg.renderer, "id_pass": cfg.id_pass})


def _finish_phase(cfg, clip_dir, views):
    if cfg.render:
        # Direct Blender runs outside the orchestrator have no
        # render marker. Both paths still require complete passes.
        if Path(clip_dir, RENDERED_MARKER).exists():
            ready = is_phase_done(clip_dir, "render", cfg)
        else:
            ready = _complete_passes(views, cfg.video_only, cfg.id_pass)
        if not ready or not _scene_available(clip_dir, cfg, {}):
            raise ValueError("Missing or changed render passes. Run --phase render again.")
        _postprocess(views)
        if not cfg.prune_intermediates and cfg.keep_frames:
            # Postprocessing changes RGB bytes and writes .post.json.
            # Keep the retained pass resumable if an export is damaged.
            mark_phase_done(clip_dir, RENDERED_MARKER, cfg, extra=dict(renderer=cfg.renderer))
    finish_clip(cfg, clip_dir)


def _render_fresh(cfg, views, progress, env, eff_env):
    """Render an entire new clip, optionally computing CPU ray labels alongside GPU frames."""
    t0 = time.time()
    stage = _render_stage(cfg, separate_labels=False)
    view_kw = {"views": views} if len(views) > 1 else {}
    split_gpu = (stage in ("all", "rgb_labels") and eff_env.get("SIM2RIM_DEVICE", "cpu").lower() == "gpu"
                 and eff_env.get("SIM2RIM_SPLIT_LABELS", "1") != "0")
    if split_gpu:
        gpu_stage = _render_stage(cfg, separate_labels=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            rgb_f = pool.submit(run_blender, cfg, views[0], stage=gpu_stage,
                                log_path=os.path.join(views[0], "blender_rgb.log"), env=env or None, **view_kw)
            lbl_f = pool.submit(run_blender, cfg, views[0], stage="labels",
                                log_path=os.path.join(views[0], "blender_cpu.log"),
                                env={**env, "SIM2RIM_DEVICE": "cpu"}, **view_kw)
            rgb_f.result()
            lbl_f.result()
    else:
        run_blender(cfg, views[0], stage=stage, env=env or None, **view_kw)
    _check_render(cfg, views)
    progress(f"[sim2rim] blender done in {time.time() - t0:.1f}s")
    _postprocess(views)


def _check_render(cfg, views):
    if not _complete_passes(views, cfg.video_only, cfg.id_pass):
        raise RuntimeError("Render did not produce all requested frames and labels")


def _postprocess(views):
    from .export.post import postprocess_frames
    for view in views:
        postprocess_frames(view)


def prune_clip(clip_dir: str, *, keep_frames: bool = True) -> None:
    """Remove bulky intermediate artifacts once final video and labels have been written."""
    dirs = ("frames_id", "assets") if keep_frames else ("frames_id", "assets", "frames")
    for sub in dirs:
        if os.path.isdir(dd := os.path.join(clip_dir, sub)):
            shutil.rmtree(dd)
    for fn in ("blender.log", "blender_rgb.log", "blender_cpu.log", "blender_build.log",
               "render_labels.json", "scene.blend", "scene.blend1"):
        if os.path.exists(p := os.path.join(clip_dir, fn)):
            os.remove(p)


def clean_render_outputs(clip_dir):
    for sub in ("frames", "frames_id"):
        if os.path.isdir(dd := os.path.join(clip_dir, sub)):
            shutil.rmtree(dd)
    for f in ("blender.log", "blender_rgb.log", "blender_cpu.log", "blender_build.log", "render_labels.json"):
        if os.path.exists(p := os.path.join(clip_dir, f)):
            os.remove(p)


def finish_clip(cfg: ClipConfig, clip_dir: str):
    """Label exports (+ video and overlay when rendered) from scene.json / gt.npz / render outputs."""
    if (Path(clip_dir) / "multiview.json").is_file():
        if cfg.prune_intermediates:
            if os.path.isdir(ad := os.path.join(clip_dir, "assets")):
                shutil.rmtree(ad)
            for fn in ("scene.blend", "scene.blend1", "blender_build.log"):
                if os.path.exists(p := os.path.join(clip_dir, fn)):
                    os.remove(p)
        for folder in view_dirs(clip_dir):
            finish_clip(cfg, folder)
        mark_clip_done(clip_dir, cfg)
        return
    if cfg.video_only:
        encode_video(clip_dir, cfg.fps)
        if os.path.isdir(labels := os.path.join(clip_dir, "labels")):
            shutil.rmtree(labels)
        if os.path.isfile(overlay := os.path.join(clip_dir, "overlay.mp4")):
            os.remove(overlay)
    else:
        from .export.formats import export_all
        if cfg.render:
            with ThreadPoolExecutor(max_workers=2) as pool:
                vid_fut = pool.submit(encode_video, clip_dir, cfg.fps)
                export_all(clip_dir, formats=cfg.formats, rendered=True, id_pass=cfg.id_pass)
                vid_fut.result()
            if cfg.overlay:
                from .export.viz import overlay_video
                overlay_video(clip_dir)
        else:
            export_all(clip_dir, formats=cfg.formats, rendered=False, id_pass=False)
    if cfg.prune_intermediates:
        prune_clip(clip_dir, keep_frames=cfg.keep_frames)
    elif not cfg.keep_frames and os.path.isdir(fr := os.path.join(clip_dir, "frames")):
        shutil.rmtree(fr)
    mark_clip_done(clip_dir, cfg)


def prepare_clip(cfg: ClipConfig, out_dir: str, progress=print):
    """Simulate the game, track the camera and randomize the scene: writes scene.json + gt.npz + textures."""
    t_start = time.time()
    if cfg.video_only and not cfg.render:
        raise ValueError("video_only requires rendering")
    if cfg.renderer not in ("cycles", "eevee"):
        raise ValueError(f"Unknown renderer {cfg.renderer!r}")
    views = cfg.cameras or []
    if len(set(views)) != len(views) or any(v not in CAMERA_TYPES + ["director"] for v in views):
        raise ValueError("cameras must contain distinct supported camera names")
    rng = np.random.default_rng(cfg.seed)
    court = cfg.court or str(rng.choice(["nba", "nba", "fiba", "ncaa", "wnba"]))
    start = cfg.start
    q = dict(QUALITY[cfg.quality])
    W, H, clip_dir = cfg.width or q["width"], cfg.height or q["height"], os.path.abspath(out_dir)
    progress(f"[sim2rim] simulating {cfg.duration}s seed={cfg.seed} court={court} start={start}")
    clock_starts = ("buzzer_beater", "shot_clock_violation")
    requested = start or preferred_start(cfg.required_event, None)
    env_type = cfg.environment or ("arena" if requested in clock_starts else str(SeedStreams(cfg.seed)["venue"].choice(ENVIRONMENTS)))
    res = simulate(duration=cfg.duration, fps=cfg.fps, seed=cfg.seed, court=court, start=start, outcomes=cfg.outcomes,
                   weights=cfg.outcome_weights, defense=cfg.defense, pace=cfg.pace,
                   board_shape=sample_board_shape(cfg.seed, env_type), environment=env_type,
                   required_event=cfg.required_event, max_event_attempts=cfg.max_event_attempts,
                   fixed_clock=cfg.fixed_clock, motion_catalog=cfg.motion_catalog, solve_contacts=cfg.solve_contacts,
                   scenario_share=cfg.scenario_share, autonomous=cfg.autonomous, cache_dir=cfg.cache_dir)
    start = res["replay_metadata"]["start"]
    clock_showcase = start in clock_starts
    if "selection" in res:
        progress(f"[sim2rim] matched {cfg.required_event} at frame {res['selection']['frame']} on attempt {res['selection']['attempts']}")
    os.makedirs(clip_dir, exist_ok=True)
    frames, n = res["frames"], len(res["frames"])
    people = [SimpleNamespace(**p, body=SimpleNamespace(height=p["height"], build=p["build"])) for p in res["people"]]
    g = SimpleNamespace(c=res["court"], people=people, defense_scheme=res["replay_metadata"]["defense_scheme"])
    cam_kind = views[0] if views else cfg.camera or str(rng.choice(CAMERA_TYPES + ["broadcast_main"] * 4 + ["director"]))
    cut_frames = [i for i, f in enumerate(frames) if f["cut"]]
    # Own stream: player looks, kits and venue must not change when a motion edit shifts the camera's draws.
    scene = randomize_scene(cfg, g, np.random.default_rng([int(cfg.seed), 994]), clip_dir, env_type)

    gt = _ground_truth(frames)
    meta = dict(
        seed=cfg.seed, court=court, start=start, camera=cam_kind, fps=cfg.fps, n_frames=n,
        defense="zone" if cfg.defense == "zone" and g.defense_scheme == "zone_23" else g.defense_scheme,
        defense_scheme=g.defense_scheme, width=W, height=H, duration=cfg.duration,
        render=dict(engine=cfg.renderer, samples=cfg.samples or q["samples"],
                    motion_blur=q["motion_blur"] if cfg.motion_blur is None else cfg.motion_blur,
                    max_bounces=q["max_bounces"], view_transform="AgX"),
        people_meta=[dict(pid=p.pid, kind=p.kind, team=p.team, number=p.number, role=p.role, height=p.body.height,
                          build=p.build, hand=p.hand, left_handed=p.left_handed) for p in g.people],
        action_labels=[f["action"] for f in frames], loco_labels=[f["loco"] for f in frames],
        ball_state=[f["ball_state"] for f in frames], events=res["events"],
        save_blend=cfg.save_blend, score=[list(f["score"]) for f in frames], clip_config=asdict(cfg),
    )
    if "selection" in res:
        meta["selection"] = res["selection"]
    if "replay_metadata" in res:
        meta["replay_metadata"] = res["replay_metadata"]
    if "clock" in res:
        meta["clock"] = res["clock"]
        gt["timestamps"] = np.array([f["t"] for f in frames], dtype=float)
    from .broadcast import display_timeline, venue_displays
    meta["display"] = display_timeline(g.c, start, frames, res["events"], cfg.fps)
    if clock_showcase and env_type == "arena":
        scene["hoop"]["shot_clock"] = True
    if env_type != "outdoor":
        venue_displays(scene, meta["display"], os.path.join(clip_dir, "assets"), cfg.seed)
    if clock_showcase:
        meta["render"]["scorebug_shot_clock"] = True
    meta.update(scene)
    remaining = [f["buzzer_remaining"] for f in frames]
    if any(t is not None for t in remaining):
        meta["buzzer_remaining"], gt["buzzer_remaining"] = remaining, np.array(remaining, dtype=float)

    cameras, settings = _track_views(cfg, [cam_kind, *views[1:]], rng, res, cut_frames, W, H)
    _write_views(cfg, clip_dir, meta, gt, cameras, settings)
    progress(f"[sim2rim] sim+scene ready in {time.time() - t_start:.1f}s ({n} frames, camera={cam_kind}, env={scene['env']['type']})")
    return clip_dir


def _ground_truth(frames):
    gt = {k: np.stack([f[k] for f in frames]).astype(np.float32)
          for k in ("joints", "pos", "vel", "yaw", "ball_pos", "ball_vel", "ball_quat")}
    for k in ("airborne", "foot_contact", "hand_contact", "guarding_pid"):
        gt[k] = np.stack([f[k] for f in frames])
    for k in ("ball_holder", "possession", "held_footwork"):
        gt[k] = np.array([f[k] for f in frames], np.int32)
    for k in ("dead", "cut", "game_clock", "shot_clock", "paused"):
        gt[k] = np.array([f[k] for f in frames])
    gt["pass_target"] = np.array([f["pass_target"] if f["pass_target"] is not None else -1 for f in frames], np.int32)
    gt["contest_targets"] = np.array([[pid if pid is not None else -1 for pid in f["contest_targets"]] for f in frames], np.int32)
    return gt


def _track_views(cfg, views, rng, res, cut_frames, width, height):
    frames, events = res["frames"], res["events"]
    cameras, settings = {}, {}
    # Continue each standalone stream for shutter and color. Reordering a rig
    # must not change the blur labels for any individual camera.
    for kind in views:
        cr = deepcopy(rng)
        camera = CameraOperator(res["court"], cr, kind=kind, width=width, height=height, fps=cfg.fps)
        cdata = camera_arrays(camera.track(frames, cut_frames=cut_frames, events=events), width, height)
        settings[kind] = dict(
            shutter=float(cr.uniform(0.06, 0.14)),
            exposure=float(np.clip(cr.normal(0, 0.12), -0.25, 0.25)),
            look=str(cr.choice(["None", "AgX - Base Contrast", "AgX - Base Contrast", "AgX - Medium High Contrast"])),
            jpeg_quality=int(cr.integers(88, 96)),
        )
        cameras[kind] = dict(kind=cdata["kind"], cam_K=cdata["K"].astype(np.float64), cam_R=cdata["R"],
                             cam_t=cdata["t"], cam_pos=cdata["pos"], cam_R_blender=cdata["R_blender"],
                             cam_f=cdata["f_mm"].astype(np.float32), cam_sensor=cdata["sensor_w"], cam_shot=cdata["shot_id"])
        if cfg.lens_distortion:
            from .camera import sample_distortion
            cameras[kind]["dist_coeffs"] = sample_distortion(cdata, cfg.seed)
    return cameras, settings


def _write_views(cfg, clip_dir, meta, gt, cameras, settings):
    """Save one shared timeline, then each view and its manifest entry in request order."""
    multiview, entries = len(cameras) > 1, []
    n = meta["n_frames"]
    meta["world_version"] = WORLD_VERSION
    portable = portabilize_scene(meta, clip_dir)
    world = WorldTimeline.prepare(portable, gt, cameras)
    portable["world_input_key"] = world.meta["input_key"]
    world.save(Path(clip_dir) / WORLD_FILE)
    for kind, cdata in cameras.items():
        folder = Path(clip_dir)
        if multiview:
            folder = folder / "views" / kind
            folder.mkdir(parents=True, exist_ok=True)
            rel = f"views/{kind}"
            entry = dict(camera=kind, path=rel, scene=f"{rel}/scene.json", gt=f"{rel}/gt.npz")
            if not cfg.video_only:
                entry.update(calibration=f"{rel}/cameras.json", master=f"{rel}/master.jsonl")
            if cfg.render:
                entry["video"] = f"{rel}/video.mp4"
            entries.append(entry)
        np.savez_compressed(folder / "gt.npz", **world.view(kind))
        scene_out = dict(portable, camera=kind, camera_kind_per_frame=cdata["kind"],
                         render=dict(portable["render"], **settings[kind]))
        with (folder / "scene.json").open("w") as f:
            json.dump(scene_out, f, default=_json_default)
    if multiview:
        (Path(clip_dir) / "multiview.json").write_text(json.dumps(dict(fps=cfg.fps, n_frames=n, world=WORLD_FILE, views=entries), indent=2))


def encode_video(clip_dir, fps):
    out = os.path.join(clip_dir, "video.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", "1",
                    "-i", os.path.join(clip_dir, "frames", "rgb_%04d.jpg"), "-c:v", "libx264", "-preset", "fast",
                    "-crf", "18", "-pix_fmt", "yuv420p", out], check=True)
    return out
