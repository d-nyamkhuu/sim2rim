# Build with docker build -f docker/Dockerfile -t rim-blender .
# Source and third-party licensing are documented in docs/ASSETS.md.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM ubuntu:24.04

ARG BLENDER_SERIES=5.3
ARG BLENDER_VERSION=5.3.0
ARG BLENDER_SHA256=dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05

ENV DEBIAN_FRONTEND=noninteractive \
    BLENDER_SERIES=${BLENDER_SERIES} \
    BLENDER_USER_EXTENSIONS=/opt/blender-extensions \
    SIM2RIM_BLENDER=blender \
    SIM2RIM_ASSETS_DIR=/opt/sim2rim/assets \
    PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl unzip xz-utils ffmpeg fonts-dejavu-core \
        libgl1 libegl1 libglx-mesa0 libgl1-mesa-dri mesa-vulkan-drivers libvulkan1 \
        libx11-6 libxext6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxrandr2 \
        libxinerama1 libxcursor1 libxkbcommon0 libxkbcommon-x11-0 libsm6 libice6 \
        libwayland-client0 libdecor-0-0 libfontconfig1 libfreetype6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Blender 5.3.0 (includes bundled Python 3.13)
RUN curl -fsSL -o /tmp/blender.tar.xz \
        "https://download.blender.org/release/Blender${BLENDER_SERIES}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/blender \
    && tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm /tmp/blender.tar.xz \
    && ln -s /opt/blender/blender /usr/local/bin/blender

COPY --from=uv /uv /uvx /usr/local/bin/

# Use the same extension, verified asset packs and data layout as the local setup.
WORKDIR /opt/sim2rim
COPY tools/mpfb/setup.sh tools/mpfb/setup.sh
RUN mkdir -p /opt/blender-extensions \
    && bash tools/mpfb/setup.sh \
    && rm -rf assets/addons/*.zip assets/mh_packs \
    && chmod -R a+rX /opt/blender-extensions assets \
    && chmod a+rwx assets/humans

COPY pyproject.toml uv.lock LICENSE ./
COPY docs/ASSETS.md docs/
COPY sim2rim sim2rim
COPY rim rim
COPY tools tools
COPY assets assets

# Keep Blender's NumPy ABI and install the production CLI into its own Python.
# An editable install lets the CLI and render process share the asset tree.
RUN set -eu; \
    BLENDER_PY=$(echo /opt/blender/${BLENDER_SERIES}/python/bin/python3.*); \
    NUMPY_VER=$("$BLENDER_PY" -c "import numpy; print(numpy.__version__)"); \
    uv export --locked --python "$BLENDER_PY" --no-emit-project --no-emit-package numpy \
      --no-emit-package ruff --no-hashes -o /tmp/constraints.txt; \
    uv pip install -c /tmp/constraints.txt --break-system-packages --no-cache --python "$BLENDER_PY" \
      "numpy==${NUMPY_VER}" "matplotlib>=3.7" -e '.[production]'; \
    ln -s "$BLENDER_PY" /usr/local/bin/python; \
    for cli in rim sim2rim; do ln -s "$(dirname "$BLENDER_PY")/$cli" /usr/local/bin/; done

WORKDIR /work
RUN rim --help && sim2rim list \
    && blender -b --factory-startup -noaudio --python-exit-code 1 --python-expr \
       "import addon_utils, rim, sim2rim, numpy, PIL, cv2, scipy, trimesh; \
        from sim2rim.assets.humans import load_base; \
        assert 'bl_ext.user_default.mpfb' in [m.__name__ for m in addon_utils.modules()]; \
        assert len(load_base()['verts']) > 0; \
        print('RIM_CONTAINER_OK', sim2rim.__version__, numpy.__version__)"

LABEL org.opencontainers.image.description="Rim, sim2rim, Blender ${BLENDER_VERSION}, MPFB 2.0.18 and MakeHuman CC0 data" \
      org.opencontainers.image.licenses="MIT AND GPL-3.0-or-later AND CC0-1.0"

CMD ["sim2rim", "--help"]
