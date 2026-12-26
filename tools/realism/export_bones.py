"""Export rest and evaluated pose matrices for production armatures."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def bone_rest(body, arm):
    bones = list(arm.data.bones)
    return {
        "names": np.array([b.name for b in bones]),
        "parents": np.array([b.parent.name if b.parent else "" for b in bones]),
        "rest": np.array([np.array(b.matrix_local) for b in bones]),
        "len": np.array([b.length for b in bones]),
        "mw": np.array(arm.matrix_world),
    }


def bone_pose(body, arm, f, rest):
    # Use rest order explicitly, including controls without a Blender parent.
    return {f"f{f}": np.array([np.array(arm.pose.bones[str(name)].matrix) for name in rest["names"]])}


if __name__ == "__main__":
    from tools.realism.export_bodies import main

    main(bones=True)
