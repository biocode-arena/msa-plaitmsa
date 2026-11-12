#!/bin/sh
# Build PlaitMSA from source into ./bin (inside the tool directory).
# Two binaries: a portable x86-64 baseline and, when the compiler accepts the
# flags, an AVX2+FMA build that run.sh selects only if the CPU supports it.
set -e
cd "$(dirname "$0")"
mkdir -p bin
CXX="${CXX:-g++}"
FLAGS="-O3 -std=c++17 -pthread -fno-math-errno -fno-trapping-math"
"$CXX" $FLAGS -o bin/plaitmsa src/main.cpp
"$CXX" $FLAGS -mavx2 -mfma -o bin/plaitmsa_avx2 src/main.cpp 2>/dev/null || rm -f bin/plaitmsa_avx2
exit 0
