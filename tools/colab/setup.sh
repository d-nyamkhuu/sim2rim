#!/usr/bin/env bash
# Set up a Google Colab GPU VM (Ubuntu 24.04, NVIDIA L4/T4/A100/...) to render sim2rim clips, mirroring
# docker/Dockerfile: Blender 5.3.0 with sim2rim's dependencies in its bundled Python, MPFB 2.0.18 and the CC0
# MakeHuman packs (via tools/mpfb/setup.sh), plus the NVIDIA EGL/Vulkan registration EEVEE needs on Colab.
#
# Run from the repository root on the VM (as root):  bash tools/colab/setup.sh
# Then render with:                                  SIM2RIM_DEVICE=gpu sim2rim generate --out out/clip1 ...
#
# Speed tips (details in docs/COLAB.md): copy assets/mh_packs/*.zip and assets/humans/ from an earlier session
# (Drive or upload) before running; the MakeHuman mirror can be very slow and baked bodies are reused.
set -euo pipefail
cd "$(dirname "$0")/../.."

BLENDER_VERSION=5.3.0
BLENDER_SHA256=dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05
B=/opt/blender

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates curl unzip xz-utils ffmpeg fonts-dejavu-core \
  libgl1 libegl1 libglx-mesa0 libgl1-mesa-dri libvulkan1 libx11-6 libxext6 libxi6 libxxf86vm1 libxfixes3 \
  libxrender1 libxrandr2 libxinerama1 libxcursor1 libxkbcommon0 libxkbcommon-x11-0 libsm6 libice6 \
  libwayland-client0 libdecor-0-0 libfontconfig1 libfreetype6 libgomp1 > /dev/null

# 1) NVIDIA OpenGL/Vulkan for EEVEE. Colab ships the NVIDIA EGL/GLX libraries in /usr/lib64-nvidia but does not
#    register them, so Blender falls back to the llvmpipe software renderer and sim2rim refuses to run EEVEE
#    ("EEVEE needs a hardware graphics context on this worker; found llvmpipe"). Cycles (CUDA/OptiX) works without.
if [ -d /usr/lib64-nvidia ]; then
  echo /usr/lib64-nvidia > /etc/ld.so.conf.d/00-nvidia.conf
  ldconfig 2>/dev/null || true
  mkdir -p /usr/share/glvnd/egl_vendor.d /etc/vulkan/icd.d
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
  echo '{"file_format_version":"1.0.1","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.4.312"}}' \
    > /etc/vulkan/icd.d/nvidia_icd.json
fi

# 2) Blender 5.3.0 (checksum-pinned, same as the Docker image)
if [ ! -x "$B/blender" ]; then
  curl -fsSL -o /tmp/blender.tar.xz \
    "https://download.blender.org/release/Blender${BLENDER_VERSION%.*}/blender-${BLENDER_VERSION}-linux-x64.tar.xz"
  echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c -
  mkdir -p "$B" && tar -xf /tmp/blender.tar.xz -C "$B" --strip-components=1 && rm /tmp/blender.tar.xz
fi
ln -sf "$B/blender" /usr/local/bin/blender

# 3) sim2rim + dependencies inside Blender's Python (keeping Blender's own NumPy so its C extensions stay intact)
BPY=$(echo "$B"/${BLENDER_VERSION%.*}/python/bin/python3.*)
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
NUMPY_VER=$("$BPY" -c "import numpy; print(numpy.__version__)")
uv pip install --system --break-system-packages -q --python "$BPY" "numpy==${NUMPY_VER}" "pillow>=10" \
  "opencv-python-headless>=4.9" "scipy>=1.11" "trimesh>=4.0" "pycocotools>=2.0.7" "matplotlib>=3.7"
uv pip install --system --break-system-packages -q --no-deps --python "$BPY" -e .
ln -sf "$(dirname "$BPY")/sim2rim" /usr/local/bin/sim2rim

# 4) MPFB extension + CC0 MakeHuman packs (sha256-pinned; reuses zips already in assets/mh_packs/)
SIM2RIM_BLENDER=blender bash tools/mpfb/setup.sh

blender -b --factory-startup -noaudio --python-exit-code 1 --python-expr \
  "import gpu, addon_utils, sim2rim; gpu.init(); \
   assert 'bl_ext.user_default.mpfb' in [m.__name__ for m in addon_utils.modules()], 'MPFB missing'; \
   print('SIM2RIM_COLAB_OK', sim2rim.__version__, gpu.platform.renderer_get(), gpu.platform.backend_type_get())"
