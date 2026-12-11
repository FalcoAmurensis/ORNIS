#!/bin/sh
# Usage: sh native/jetson/cross-build.sh GCC_DIRECTORY NVIDIA_SYSROOT OUTPUT_DIRECTORY
# GCC_DIRECTORY is the unpacked Linaro GCC 7.3.1 2018.05 aarch64-linux-gnu release.
# Extract each ARM64 package with: dpkg-deb -x PACKAGE.deb NVIDIA_SYSROOT
# NVIDIA's r32.7 common archive: libnvinfer{8,-dev,-plugin8,-plugin-dev} 8.2.1-1+cuda10.2
# and cuda-{nvcc,cudart,cudart-dev}-10-2 10.2.300-1.
set -eu
test "$#" -eq 3 || { echo "usage: $0 GCC_DIRECTORY NVIDIA_SYSROOT OUTPUT_DIRECTORY" >&2; exit 2; }
cxx="$1/bin/aarch64-linux-gnu-g++"
nvlibs="$2/usr/lib/aarch64-linux-gnu"
cuda="$2/usr/local/cuda-10.2/targets/aarch64-linux"
src="$(dirname "$0")/trt82.cpp"
test "$("$cxx" -dumpfullversion)" = 7.3.1 || { echo "Expected NVIDIA's Linaro GCC 7.3.1" >&2; exit 1; }
test "$("$cxx" -dumpmachine)" = aarch64-linux-gnu || { echo "Expected an AArch64 compiler" >&2; exit 1; }
mkdir -p "$3"
tmp=$(mktemp "$3/.libbirdcam_trt82.XXXXXX")
trap 'rm -f "$tmp"' EXIT
"$cxx" -std=c++14 -O2 -fPIC -shared -march=armv8-a -Wall -Wextra -Werror \
    -isystem "$2/usr/include/aarch64-linux-gnu" -isystem "$cuda/include" "$src" \
    -L"$nvlibs" -L"$cuda/lib" -Wl,-z,defs -Wl,-soname,libbirdcam_trt82.so \
    -lnvinfer_plugin -lnvinfer -lcudart -o "$tmp"
chmod 755 "$tmp"
mv "$tmp" "$3/libbirdcam_trt82.so"
sha256sum "$3/libbirdcam_trt82.so"
