#!/usr/bin/env bash
# Builds one wheel per platform into bindings/python/dist, from native-artifacts/native-<platform>/.
#   scripts/build_wheels.sh linux-x64 win32-x64
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
raw="$(mktemp -d)"
trap 'rm -rf "$raw"' EXIT
mkdir -p bindings/python/dist
for platform in "$@"; do
    case "$platform" in
        linux-x64) tag=manylinux_2_17_x86_64; lib=libpalito.so ;;
        darwin-arm64) tag=macosx_11_0_arm64; lib=libpalito.dylib ;;
        win32-x64) tag=win_amd64; lib=palito.dll ;;
        *) echo "unknown platform: $platform" >&2; exit 2 ;;
    esac
    rm -rf bindings/python/palito/_lib bindings/python/build bindings/python/palito.egg-info
    mkdir -p "bindings/python/palito/_lib/$platform"
    cp "native-artifacts/native-$platform/$lib" "bindings/python/palito/_lib/$platform/$lib"
    python -m build --wheel --no-isolation bindings/python --outdir "$raw"
    wheel tags --remove --python-tag py3 --abi-tag none --platform-tag "$tag" "$raw"/*.whl
    mv "$raw"/*.whl bindings/python/dist/
done
