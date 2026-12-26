#!/usr/bin/env bash
# Fetch the CC0 MakeHuman asset packs sim2rim uses and (unless --data-only) install the MPFB 2.0.18
# extension into Blender ($SIM2RIM_BLENDER or `blender` on PATH).
#
# Usage:
#   tools/mpfb/setup.sh              # fetch CC0 data + install MPFB extension into Blender
#   tools/mpfb/setup.sh --data-only  # fetch CC0 data only (no Blender needed; e.g. for --no-mpfb)
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_ONLY=0
if [ "${1:-}" = "--data-only" ]; then
  DATA_ONLY=1
fi

ASSETS="${SIM2RIM_ASSETS_DIR:-$PWD/assets}"
MPFB_SHA256="c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad"
MPFB_URL="https://extensions.blender.org/download/sha256:${MPFB_SHA256}/add-on-mpfb-v2.0.18.zip"
ZIP="${ASSETS}/addons/mpfb-2.0.18.zip"

mkdir -p "${ASSETS}/addons/mpfb_src" "${ASSETS}/mh_packs" "${ASSETS}/mh_data/data" "${ASSETS}/humans"

# 1) MPFB extension archive (GPL-3.0 code, CC0 base mesh/targets/rig data)
if [ ! -f "$ZIP" ]; then
  curl -fL -o "$ZIP" "$MPFB_URL" \
    || { echo "Download MPFB 2.0.18 manually from https://extensions.blender.org/add-ons/mpfb/ into $ZIP" >&2; exit 1; }
fi
echo "${MPFB_SHA256}  ${ZIP}" | sha256sum -c -
unzip -qo "$ZIP" 'data/*' -d "${ASSETS}/addons/mpfb_src"

if [ "$DATA_ONLY" -eq 0 ]; then
  if [ -n "${SIM2RIM_BLENDER:-}" ]; then
    # shellcheck disable=SC2206
    BL=($SIM2RIM_BLENDER)
  elif command -v blender >/dev/null 2>&1; then
    BL=(blender)
  else
    echo "Blender not found on PATH. Install Blender 5.3, set SIM2RIM_BLENDER, or pass --data-only." >&2
    exit 1
  fi
  "${BL[@]}" -b --factory-startup -noaudio --command extension install-file -r user_default -e "$ZIP"
fi

# 2) CC0 MakeHuman asset packs (skins, hair, eyebrows, eyelashes, eyes, sneakers)
# sha256 pins (same as docker/Dockerfile): a changed or truncated download fails instead of baking odd assets.
for ps in "makehuman_system_assets:b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107" \
          "skins01:7495ab99287053bd19ff1636114e64b608994d9f7437fea6cc75ea387f96dba9" \
          "skins02:1613f1ef3afca53094511d26620ed7cf1d2dedc29ed3d384d60bdebe250698ae" \
          "hair01:49445d69848a313ec41a9970f6a0fe4bcf925c9f1c6ef40a76f119c2e07940c9"; do
  p="${ps%%:*}"; sum="${ps#*:}"; f="${p}_cc0.zip"
  if [ ! -f "${ASSETS}/mh_packs/$f" ]; then
    curl -fL -o "${ASSETS}/mh_packs/$f" "https://files.makehumancommunity.org/asset_packs/$p/$f" \
      || curl -fL -o "${ASSETS}/mh_packs/$f" "https://files2.makehumancommunity.org/asset_packs/$p/$f"
  fi
  echo "${sum}  ${ASSETS}/mh_packs/$f" | sha256sum -c - || { rm -f "${ASSETS}/mh_packs/$f"; exit 1; }
  unzip -qo "${ASSETS}/mh_packs/$f" -d "${ASSETS}/mh_data/data"
done

if [ "$DATA_ONLY" -eq 1 ]; then
  echo "MakeHuman CC0 assets (data-only) ready in ${ASSETS}"
else
  echo "MPFB + MakeHuman CC0 assets ready in ${ASSETS}"
fi
