#!/bin/sh
# usage: run.sh <in.fasta> <out.afa> <threads>
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$DIR/bin/plaitmsa" ]; then
    sh "$DIR/build.sh" >&2 || exit 1
fi
BIN="$DIR/bin/plaitmsa"
if [ -x "$DIR/bin/plaitmsa_avx2" ] && grep -q avx2 /proc/cpuinfo 2>/dev/null && grep -q fma /proc/cpuinfo 2>/dev/null; then
    BIN="$DIR/bin/plaitmsa_avx2"
fi
mkdir -p "$(dirname "$2")" 2>/dev/null
exec "$BIN" "$1" "$2" "${3:-1}"
