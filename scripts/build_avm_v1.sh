#!/usr/bin/env bash
# Normative AVM v1.0.0 Reference Software Build Script (AOM-CTC v9.0)
# Pins the exact AVM release tag or commit hash for strict bitstream reproducibility.
set -euo pipefail

AVM_REPO="${AVM_REPO:-https://gitlab.com/AOMediaCodec/avm.git}"
AVM_TAG="${AVM_TAG:-research-v1.0.0}"
AVM_COMMIT="${AVM_COMMIT:-}"
BUILD_DIR="${1:-./third_party/avm_build}"

mkdir -p "$(dirname "$BUILD_DIR")"
if [ ! -d "./third_party/avm/.git" ]; then
    if [ -n "$AVM_COMMIT" ]; then
        git clone "$AVM_REPO" ./third_party/avm
        git -C ./third_party/avm checkout --detach "$AVM_COMMIT"
    else
        git clone --depth 1 --branch "$AVM_TAG" "$AVM_REPO" ./third_party/avm
    fi
fi

RESOLVED_COMMIT="$(git -C ./third_party/avm rev-parse HEAD)"
echo "[AVM] Pinned ref: ${AVM_COMMIT:-$AVM_TAG} -> commit ${RESOLVED_COMMIT}"

cmake -S ./third_party/avm -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCONFIG_ZERO_OFFSET_BITUPSHIFT=1 \
    -DENABLE_DOCS=0 \
    -DENABLE_TESTS=0

cmake --build "$BUILD_DIR" -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
echo "${RESOLVED_COMMIT}" > "${BUILD_DIR}/AVM_COMMIT.txt"
echo "[AVM] Built avmenc & avmdec in $BUILD_DIR (commit recorded in ${BUILD_DIR}/AVM_COMMIT.txt)"
