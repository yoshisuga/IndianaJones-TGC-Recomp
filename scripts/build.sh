#!/bin/bash
#
# Builds Indiana Jones and the Great Circle from YOUR copy of the game. Nothing from the game is stored in this repository.
#
# Usage: scripts/build.sh [path/to/The Great Circle]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
die() { echo "error: $*" >&2; exit 1; }
step() { echo "==> [$1/5] $2"; }

GAME_FILE="TheGreatCircle.exe"
# SHA-256 of the release this project is written against; empty: any build is accepted
GAME_SHA256="68ef9be325743e304062728f667fdc6b3fba42243f9065a9a6b48b1b23418311"

find_game() {
    local candidate="$HOME/Library/Application Support/Steam/steamapps/common/The Great Circle"
    [[ -f "$candidate/$GAME_FILE" ]] && echo "$candidate"
    return 0
}
GAME="${1:-$(find_game)}"
[[ -n "$GAME" ]] || die "the game was not found. Pass the folder that contains $GAME_FILE"

step 1 "Checking requirements"
for tool in clang make python3 git; do
    command -v "$tool" >/dev/null 2>&1 || die "'$tool' was not found. Install them: xcode-select --install"
done
[[ "$(uname -m)" == "arm64" ]] || die "this build targets Apple Silicon Macs"

step 2 "Verifying your copy of the game"
[[ -f "$GAME/$GAME_FILE" ]] || die "$GAME/$GAME_FILE was not found"
if [[ -n "$GAME_SHA256" ]]; then
    sha="$(shasum -a 256 "$GAME/$GAME_FILE" | awk '{print $1}')"
    [[ "$sha" == "$GAME_SHA256" ]] || die "$GAME_FILE is not the supported release (SHA-256 $sha)"
fi

step 3 "Preparing the tools"
[[ -x "$ROOT/.venv/bin/python" ]] || python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --quiet --disable-pip-version-check \
    "capstone==5.0.6" "lief==0.16.6"
export PATH="$ROOT/.venv/bin:$PATH"

cd "$ROOT"
ln -sf "$GAME/$GAME_FILE" orig.exe
step 4 "Translating the game's code to C"
make -s gen PYTHON=.venv/bin/python

step 5 "Compiling and packaging"
make -s -j"$(sysctl -n hw.ncpu)" build PYTHON=.venv/bin/python
make -s package PYTHON=.venv/bin/python
# another graphics choice builds into a folder of its own, which the SDK names in MAKEFLAGS (BUILD=build-<name>)
build_folder=build
for flag in ${MAKEFLAGS:-}; do
    case "$flag" in
    BUILD=*) build_folder="${flag#BUILD=}" ;;
    esac
done
echo "Done: the app is in $build_folder/"
