#!/usr/bin/env bash
# Normative AVM v1.0.0 Reference Software Build Script (AOM-CTC v9.0)
set -euo pipefail

AVM_REPO="${AVM_REPO:-https://gitlab.com/AOMediaCodec/avm.git}"
AVM_TAG="${AVM_TAG:-research-v1.0.0}"
BUILD_DIR="${1:-./third_party/avm_build}"

mkdir -p "$(dirname "$BUILD_DIR")"
if [ ! -d "./third_party/avm" ]; then
    git clone --depth 1 --branch "$AVM_TAG" "$AVM_REPO" ./third_party/avm || \
    git clone --depth 1 "$AVM_REPO" ./third_party/avm
fi

cmake -S ./third_party/avm -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCONFIG_ZERO_OFFSET_BITUPSHIFT=1 \
    -DENABLE_DOCS=0 \
    -DENABLE_TESTS=0

cmake --build "$BUILD_DIR" -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
echo "[AVM] Built avmenc & avmdec in $BUILD_DIR"
