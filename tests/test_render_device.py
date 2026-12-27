"""Cycles device choice, with Blender's modules stubbed so it runs on any machine."""

import subprocess
import sys
import unittest

SCRIPT = '''
import os, sys
from types import SimpleNamespace
from unittest.mock import MagicMock
for name in ("bpy", "bmesh", "mathutils", "mathutils.bvhtree", "mathutils.kdtree"):
    sys.modules[name] = MagicMock()
from sim2rim.render import blender_main as bm

bm.bpy.app.version_string = "5.3.1"
def choose(want, *gpus):
    """GPUs are (name, type, driver is supported). Return the chosen device, the used names and the log."""
    row = lambda name, kind, ok: (name, kind, kind + name, False, False, False, False, True, ok)
    rows = [row(*gpu) for gpu in gpus]
    entries = [SimpleNamespace(name=r[0], type=r[1], id=r[2], use=True) for r in rows]
    entries.append(SimpleNamespace(name="CPU", type="CPU", id="CPU", use=True))
    prefs = SimpleNamespace(devices=entries, compute_device_type="NONE", get_devices=lambda: None,
                            get_device_list=lambda kind: [r for r in rows if r[1] == kind] + [row("CPU", "CPU", True)])
    bm.bpy.context.preferences.addons = {"cycles": SimpleNamespace(preferences=prefs)}
    scene, log = SimpleNamespace(cycles=SimpleNamespace(device="?")), []
    os.environ["SIM2RIM_DEVICE"] = want
    try:
        bm.setup_device(SimpleNamespace(log=lambda *a: log.append(" ".join(map(str, a)))), scene)
    except RuntimeError as exc:
        return str(exc)
    return scene.cycles.device, [e.name for e in entries if e.use], " | ".join(log)

old = [("L4", "OPTIX", False), ("L4", "CUDA", False)]
error = choose("gpu", *old)
assert "L4 is too old" in error and "580" in error, error
device, _, log = choose("auto", *old)
assert device == "CPU" and "too old" in log, log
assert "found no GPU device" in choose("gpu")
device, used, _ = choose("gpu", ("L4", "OPTIX", True), ("K80", "OPTIX", False))
assert device == "GPU" and used == ["L4"], used
assert choose("cpu", ("L4", "OPTIX", True))[0] == "CPU"
print("ok")
'''


class RenderDevice(unittest.TestCase):
    def test_old_driver_is_not_a_usable_gpu(self):
        out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "ok", out.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
