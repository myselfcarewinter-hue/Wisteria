#!/usr/bin/env bash
# Fallback build without CMake. Preferred:
#   cmake -B build -G Ninja && cmake --build build
set -euo pipefail
cd "$(dirname "$0")"
OBJ=build/obj
mkdir -p "$OBJ"
export CXX="${CXX:-g++}" OBJ
export FLAGS="-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -Isrc"
LIBS="-pthread"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) LIBS="-static -lshell32 -lws2_32 -pthread";; esac

# Compile every source file once, 4 at a time. xargs fails if any compile fails.
printf '%s\n' src/*.cpp tools/*.cpp | xargs -P 4 -I{} sh -c '
  case "$1" in
    *kernels_avx2.cpp) X="-mavx2 -mfma -mf16c";;
    *kernels_avxvnni.cpp) X="-mavx2 -mfma -mf16c -mavxvnni";;
    *) X="";;
  esac
  $CXX $FLAGS $X -c "$1" -o "$OBJ/$(basename "$1" .cpp).o"' _ {}

CORE=""
for f in src/*.cpp; do CORE="$CORE $OBJ/$(basename "$f" .cpp).o"; done
for t in inspect run tokenize quantize perplexity bench serve; do $CXX "$OBJ/$t.o" $CORE -o "build/wisteria-$t" $LIBS; done
echo "built build/wisteria-{inspect,run,tokenize,quantize,perplexity,bench,serve}"
