#!/usr/bin/env bash
# Build the C libaom reference oracle that aom-rs measures bit-exactness against.
# Reuses artifacts built successfully from the pinned commit. See
# reference/BUILD_CONFIG.md for the authoritative config.
set -euo pipefail

# Pinned libaom: tag v3.15.3. The exact commit the shims are written against.
LIBAOM_TAG="v3.15.3"
LIBAOM_SHA="b141d9c45db236335351c8a4b2a14b3ade27c937"
LIBAOM_URL="https://aomedia.googlesource.com/aom"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/libaom"
BUILD="$SRC/build"
STAMP="$BUILD/.libaom-sha"

if [[ -f "$STAMP" && $(<"$STAMP") == "$LIBAOM_SHA" &&
      -f "$BUILD/libaom.a" && -x "$BUILD/aomenc" && -x "$BUILD/aomdec" &&
      $(git -C "$SRC" rev-parse HEAD) == "$LIBAOM_SHA" ]]; then
    echo "reference libaom already built ($BUILD/libaom.a) — nothing to do."
    exit 0
fi

# Fetch the pinned source if it isn't present (reference/libaom is gitignored).
if [[ ! -d "$SRC/.git" ]]; then
    echo "cloning libaom $LIBAOM_TAG into $SRC ..."
    git clone --no-checkout "$LIBAOM_URL" "$SRC"
fi
if ! git -C "$SRC" cat-file -e "$LIBAOM_SHA^{commit}"; then
    git -C "$SRC" fetch origin "refs/tags/$LIBAOM_TAG"
fi
git -C "$SRC" switch --quiet --detach "$LIBAOM_SHA"

# Configure + build with the bit-exactness config from BUILD_CONFIG.md.
#   CONFIG_MULTITHREAD=0  -> deterministic single-thread encoder output target.
#   DECODER + ENCODER + TESTS/EXAMPLES/TOOLS  -> aomenc/aomdec/libaom.a shipped.
mkdir -p "$BUILD"
rm -f "$STAMP"
cmake -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS=-ffp-contract=off \
    -DCONFIG_MULTITHREAD=0 \
    -DENABLE_TESTS=1 -DENABLE_EXAMPLES=1 -DENABLE_TOOLS=1 -DENABLE_APPS=1 \
    -DCONFIG_AV1_DECODER=1 -DCONFIG_AV1_ENCODER=1
cmake --build "$BUILD" --target aom aomenc aomdec --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
printf '%s\n' "$LIBAOM_SHA" > "$STAMP"

echo "built: $BUILD/{libaom.a, aomenc, aomdec}"
