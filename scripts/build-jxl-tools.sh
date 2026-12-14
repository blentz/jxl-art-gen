#!/usr/bin/env bash
# Build jxl_from_tree (a libjxl "devtool", not shipped by distro packages)
# plus cjxl/djxl, and drop them in ./bin.
#
#   scripts/build-jxl-tools.sh            # default tag
#   LIBJXL_REF=main scripts/build-jxl-tools.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REF="${LIBJXL_REF:-v0.13.0}"
SRC="$ROOT/third_party/libjxl"
BUILD="$SRC/build"
JOBS="${JOBS:-$(nproc)}"

if [[ ! -d "$SRC/.git" ]]; then
  git clone --depth 1 --branch "$REF" --recursive --shallow-submodules \
    https://github.com/libjxl/libjxl.git "$SRC"
fi

cmake -S "$SRC" -B "$BUILD" -G "$(command -v ninja >/dev/null && echo Ninja || echo 'Unix Makefiles')" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF \
  -DBUILD_SHARED_LIBS=OFF \
  -DJPEGXL_ENABLE_DEVTOOLS=ON \
  -DJPEGXL_ENABLE_TOOLS=ON \
  -DJPEGXL_ENABLE_BENCHMARK=OFF \
  -DJPEGXL_ENABLE_EXAMPLES=OFF \
  -DJPEGXL_ENABLE_JPEGLI=OFF \
  -DJPEGXL_ENABLE_DOXYGEN=OFF \
  -DJPEGXL_ENABLE_MANPAGES=OFF \
  -DJPEGXL_ENABLE_OPENEXR=OFF \
  -DJPEGXL_ENABLE_SJPEG=OFF \
  -DJPEGXL_ENABLE_VIEWERS=OFF \
  -DJPEGXL_ENABLE_PLUGINS=OFF \
  -DJPEGXL_ENABLE_FUZZERS=OFF

cmake --build "$BUILD" -j "$JOBS" --target jxl_from_tree cjxl djxl

mkdir -p "$ROOT/bin"
for t in jxl_from_tree cjxl djxl; do
  install -m 755 "$BUILD/tools/$t" "$ROOT/bin/$t"
done
echo "Installed to $ROOT/bin:"; ls -l "$ROOT/bin"
