#!/usr/bin/env bash
# Portable build script for Nodalis AC-OPF v3 CLI and C-ABI shared library.
# Supports macOS (.dylib) and Linux (.so) with automatic Eigen3 include detection.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$DIR/engine/src/nodalis_opf.cpp"
OUT="$DIR/engine/build"
mkdir -p "$OUT"

CXX="${CXX:-$(command -v clang++ || command -v g++ || command -v c++)}"
if [ -z "${CXX:-}" ]; then
  echo "ERROR: No C++17 compiler found (clang++/g++)." >&2
  exit 1
fi

if [ -z "${EIGEN_INC:-}" ]; then
  for cand in /usr/include/eigen3 /usr/local/include/eigen3; do
    if [ -d "$cand/Eigen" ]; then
      EIGEN_INC="$cand"
      break
    fi
  done
fi
if [ -z "${EIGEN_INC:-}" ] && command -v brew >/dev/null 2>&1; then
  BREW_EIGEN="$(brew --prefix eigen 2>/dev/null || true)/include/eigen3"
  if [ -d "$BREW_EIGEN/Eigen" ]; then
    EIGEN_INC="$BREW_EIGEN"
  fi
fi
if [ -z "${EIGEN_INC:-}" ] || [ ! -d "$EIGEN_INC/Eigen" ]; then
  echo "ERROR: Eigen3 headers not found. Set EIGEN_INC=/path/to/eigen3 (e.g., brew install eigen or apt install libeigen3-dev)." >&2
  exit 1
fi

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
  LIB_EXT="dylib"
  ARCH_FLAG="-mcpu=native"
else
  LIB_EXT="so"
  ARCH_FLAG="-march=native"
fi

# On AVX10 processors clang 18 warns about its own -march=native feature set.
WARN=(-Wall -Wextra -Werror)
if "$CXX" -Werror -Wno-error=invalid-feature-combination -x c++ -fsyntax-only /dev/null 2>/dev/null; then
  WARN+=(-Wno-error=invalid-feature-combination)
fi

"$CXX" -std=c++17 -O3 "$ARCH_FLAG" "${WARN[@]}" \
  -isystem "$EIGEN_INC" "$SRC" -o "$OUT/nodalis_opf_v3"
"$CXX" -std=c++17 -O3 "$ARCH_FLAG" "${WARN[@]}" -shared -fPIC -DNODALIS_BUILD_LIB \
  -isystem "$EIGEN_INC" "$SRC" -o "$OUT/libnodalis_opf_v3.$LIB_EXT"

ln -sfn nodalis_opf_v3 "$OUT/nodalis_opf_v2"
echo "built: $OUT/nodalis_opf_v3 $OUT/libnodalis_opf_v3.$LIB_EXT (CXX=$CXX, EIGEN_INC=$EIGEN_INC)"
