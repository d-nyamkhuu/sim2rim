"""Blender-side regressions. Run by smoke_render.py with a freshly generated clip."""

from io import StringIO
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bpy
import numpy as np

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim2rim.core.skeleton import J
from sim2rim.render import blender_main as bm
from sim2rim.render import passes
from sim2rim.render.context import RenderContext

clip = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.open_mainfile(filepath=str(clip / "scene.blend"))
sequence_count = 0
for image in bpy.data.images:
    if image.source in ("FILE", "SEQUENCE") and image.filepath and not image.packed_file:
        assert image.filepath.startswith("//"), image.filepath
        assert Path(bpy.path.abspath(image.filepath)).is_file(), image.filepath
        sequence_count += image.source == "SEQUENCE"

ctx = RenderContext.from_dir(str(clip))
if ctx.cfg["env"].get("display_frames"):
    assert sequence_count > 0, "Missing scoreboard image sequence"

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.object.camera_add()
scene.camera = bpy.context.object
scene.render.resolution_x = scene.render.resolution_y = 64
scene.render.resolution_percentage = 100
scene.frame_start = scene.frame_end = 1
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = 0.75
scene.view_settings.gamma = 1.1
original = (
    scene.view_settings.look,
    scene.render.dither_intensity,
    scene.view_settings.exposure,
    scene.view_settings.gamma,
    scene.render.image_settings.file_format,
    scene.render.filepath,
)
bpy.ops.mesh.primitive_cube_add(size=0.02, location=(0, 0, 2.02))
person = bpy.context.object
person.hide_render = True
with tempfile.TemporaryDirectory() as directory:
    for fail in (False, True):
        render_ops = SimpleNamespace(render=Mock(side_effect=RuntimeError("interrupted"))) if fail else bpy.ops.render
        try:
            with patch.object(passes, "bpy", SimpleNamespace(context=bpy.context, ops=SimpleNamespace(render=render_ops))):
                passes.render_id_pass(directory, [person])
        except RuntimeError:
            if not fail:
                raise
        else:
            assert not fail, "Injected render failure should propagate"
        assert original == (
            scene.view_settings.look,
            scene.render.dither_intensity,
            scene.view_settings.exposure,
            scene.view_settings.gamma,
            scene.render.image_settings.file_format,
            scene.render.filepath,
        )
        assert person.hide_render

person.hide_render = False
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.045, location=(0, 0, 1.96))
ball = bpy.context.object
count = 2
joints = np.tile([0.0, 0.0, 2.02], (count, 1, len(J), 1))
joints[:, 0, J["r_toe"]] = [0.0, 0.0, -1.0]
K = np.array([[70.0, 0, 32], [0, 70, 32], [0, 0, 1]])


class CountingArchive(dict):
    def __getitem__(self, key):
        reads[key] += 1
        return super().__getitem__(key)


reads = Counter()
gt = CountingArchive(joints=joints, cam_K=[K] * count, cam_R=[np.eye(3)] * count, cam_t=np.zeros((count, 3)), cam_pos=np.zeros((count, 3)))
cast = Mock(wraps=scene.ray_cast)
scene_proxy = SimpleNamespace(ray_cast=cast, frame_set=scene.frame_set)
context = SimpleNamespace(scene=scene_proxy, evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get)
label_ctx = SimpleNamespace(
    clip_dir=str(clip),
    cfg={"width": 64, "height": 64},
    gt=gt,
    n_frames=count,
    frame_start=None,
    frame_end=None,
    glass=set(),
    log=lambda *a: None,
)
with patch.object(passes, "bpy", SimpleNamespace(context=context, data=bpy.data)):
    records = passes.label_pass(label_ctx, [{"pid": 0, "objs": [person]}], ball, {})
for record in records:
    person_record = record["objects"]["person_0"]
    assert person_record["kp_vis"][J["l_hip"]] == 1, person_record
    assert person_record["kp_vis"][J["r_toe"]] == 0, person_record
    assert person_record["occlusion"] == 1.0, person_record
assert all(call.args[2][2] > 0 for call in cast.call_args_list), "Off-screen toe triggered a ray cast"
assert reads["joints"] == reads["cam_pos"] == 1, reads

render = Mock(wraps=bpy.ops.render.render)
scene.render.engine = "CYCLES"
scene.cycles.samples = 1
with tempfile.TemporaryDirectory() as scratch:
    meter_ctx = SimpleNamespace(
        clip_dir=scratch, n_frames=1, cfg={"render": {"exposure_target": 1.5}, "env": {"type": "gym"}}, log=lambda *a: None
    )
    with patch.object(passes, "bpy", SimpleNamespace(ops=SimpleNamespace(render=SimpleNamespace(render=render)), data=bpy.data)):
        passes.auto_exposure(meter_ctx, scene)
    assert render.call_count == 1
    assert not list(Path(scratch).glob("_meter*.png"))
assert scene.cycles.samples == 1 and scene.render.resolution_percentage == 100

for config, scale in (({"quality": "preview"}, 0.35), ({"quality": "draft"}, 0.35), ({}, 0.5)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cfg = dict(ctx.cfg, render=dict(ctx.cfg["render"], engine="eevee"), clip_config=config)
    setup_ctx = RenderContext(
        clip_dir=ctx.clip_dir,
        cfg=cfg,
        gt=ctx.gt,
        court=ctx.court,
        n_frames=ctx.n_frames,
        rig_positions=ctx.rig_positions,
        game_cuts=ctx.game_cuts,
        camera_cuts=ctx.camera_cuts,
        cuts=ctx.cuts,
        stage="labels",
    )
    bm.setup_render(setup_ctx)
    assert np.isclose(bpy.context.scene.eevee.shadow_resolution_scale, scale)
# A camera swap must also switch the shutter used to compute blur labels.
for shutter in (.062, .137):
    setup_ctx.cfg["render"]["shutter"] = shutter
    bm._apply_view_scene_settings(setup_ctx)
    assert np.isclose(bpy.context.scene.render.motion_blur_shutter, shutter)
# Exercise the render-stage hardware gate even on workstations with a real GPU.
setup_ctx.stage = "rgb"
software = Mock()
software.platform.device_type_get.return_value = "SOFTWARE"
software.platform.renderer_get.return_value = "llvmpipe"
with patch.dict(sys.modules, gpu=software), patch.dict(os.environ):
    os.environ["SIM2RIM_DEVICE"] = "gpu"
    setup_ctx.stage = "labels"
    bm.setup_render(setup_ctx)
    software.init.assert_not_called()
    setup_ctx.stage = "rgb"
    for mode in ("gpu", "GPU", " gpu "):
        os.environ["SIM2RIM_DEVICE"] = mode
        try:
            bm.setup_render(setup_ctx)
        except RuntimeError as exc:
            assert "llvmpipe" in str(exc), exc
        else:
            raise AssertionError(f"EEVEE used software for {mode!r}")
    os.environ["SIM2RIM_DEVICE"] = "auto"
    bm.setup_render(setup_ctx)
    os.environ["SIM2RIM_DEVICE"] = "gpu"
    software.platform.device_type_get.return_value = "NVIDIA"
    bm.setup_render(setup_ctx)
    os.environ["SIM2RIM_DEVICE"] = "gup"
    for engine in ("eevee", "cycles"):
        setup_ctx.cfg["render"]["engine"] = engine
        try:
            bm.setup_render(setup_ctx)
        except ValueError as exc:
            assert "SIM2RIM_DEVICE" in str(exc), exc
        else:
            raise AssertionError(f"{engine} accepted an unknown device")

# Exercise CPU fallback independently of the actual devices on the worker.
prefs = Mock(devices=[])
driver_ok = True
# Entries 1, 2 and 8 of a Cycles device tuple are its type, id and whether the driver is supported.
prefs.get_device_list.side_effect = lambda typ: [
    (getattr(d, "name", "CPU"), d.type, d.id, *[False] * 5, driver_ok) for d in prefs.devices if d.type in (typ, "CPU")]
addons = {"cycles": SimpleNamespace(preferences=prefs)}
scene = SimpleNamespace(cycles=SimpleNamespace(device="GPU"))
with patch.object(bm, "bpy", Mock(context=Mock(preferences=Mock(addons=addons)))), patch.dict(os.environ):
    for mode in ("auto", "", "   "):
        os.environ["SIM2RIM_DEVICE"] = mode
        scene.cycles.device = "GPU"
        prefs.get_devices.reset_mock()
        bm.setup_device(setup_ctx, scene)
        assert prefs.get_devices.called and scene.cycles.device == "CPU"
    os.environ["SIM2RIM_DEVICE"] = " GPU "
    try:
        bm.setup_device(setup_ctx, scene)
    except RuntimeError as exc:
        assert "no GPU device" in str(exc), exc
    else:
        raise AssertionError("Cycles silently selected CPU for an explicit GPU request")

    cuda = SimpleNamespace(type="CUDA", id="gpu0", use=False, name="Test GPU")
    cpu = SimpleNamespace(type="CPU", id="CPU", use=True)
    prefs.devices = [cpu, cuda]
    for mode in ("gpu", "auto"):
        os.environ["SIM2RIM_DEVICE"] = mode
        scene.cycles.device, cuda.use, cpu.use = "CPU", False, True
        bm.setup_device(setup_ctx, scene)
        assert scene.cycles.device == "GPU" and cuda.use and not cpu.use
    driver_ok = False
    os.environ["SIM2RIM_DEVICE"] = "gpu"
    try:
        bm.setup_device(setup_ctx, scene)
    except RuntimeError as exc:
        assert "Test GPU is too old" in str(exc), exc
    else:
        raise AssertionError("Cycles would render on the CPU with an unsupported driver")
    os.environ["SIM2RIM_DEVICE"] = "auto"
    bm.setup_device(setup_ctx, scene)
    assert scene.cycles.device == "CPU"
    for mode in ("cpu", None):
        if mode is None:
            del os.environ["SIM2RIM_DEVICE"]
        else:
            os.environ["SIM2RIM_DEVICE"] = mode
        scene.cycles.device = "GPU"
        prefs.get_devices.reset_mock()
        bm.setup_device(setup_ctx, scene)
        assert scene.cycles.device == "CPU" and not prefs.get_devices.called

# An explicit blank means auto even when a warm process inherited a GPU setting.
jobs = StringIO('{"clip_dir": ".", "device": ""}\n{"clip_dir": "."}\n')
selected = []
with patch.dict(os.environ, SIM2RIM_DEVICE="gpu"), patch.object(sys, "stdin", jobs), \
        patch.object(RenderContext, "from_dir"), patch.object(bm, "run", lambda _: selected.append(bm._requested_device())):
    bm._run_daemon()
    assert os.environ["SIM2RIM_DEVICE"] == "gpu"
assert selected == ["auto", "gpu"], selected

ctx.close()
print("Verified blend assets, render settings, exposure reuse, occlusion identities and trajectory reads.")
