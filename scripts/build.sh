#!/bin/bash
#
# Builds Indiana Jones and the Great Circle from YOUR copy of the game. Nothing from the game is stored in this repository.
#
# Usage: scripts/build.sh [path/to/The Great Circle]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
die() { echo "error: $*" >&2; exit 1; }
step() { echo "==> [$1/7] $2"; }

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
macos="$(sw_vers -productVersion)"
(( ${macos%%.*} >= 26 )) || die "the renderer is Metal 4, which needs macOS 26 or later (this Mac has $macos)"
# Apple's Metal compiler compiles the game's shaders ahead into one library. It comes with Xcode, as its Metal
# Toolchain component, which Xcode 26 downloads separately: the script downloads it when it is missing. (The Command
# Line Tools have no Metal compiler; shaders left as Metal source for macOS to compile, SHADERS=msl, run far slower.)
XCODE_DEV="$(xcode-select -p 2>/dev/null || true)"
if [[ "$XCODE_DEV" != *.app/Contents/Developer ]]; then
    xcode_app="$(mdfind "kMDItemCFBundleIdentifier == 'com.apple.dt.Xcode'" 2>/dev/null | head -1)"
    [[ -z "$xcode_app" && -d /Applications/Xcode.app ]] && xcode_app=/Applications/Xcode.app
    [[ -n "$xcode_app" ]] || die "Xcode was not found. Install it from the App Store (it is free), open it once, then run this script again"
    XCODE_DEV="$xcode_app/Contents/Developer"
fi
export DEVELOPER_DIR="$XCODE_DEV"
if ! xcrun -sdk macosx -f metal >/dev/null 2>&1; then
    echo "    downloading Xcode's Metal Toolchain (about 1 GB, once)"
    xcodebuild -downloadComponent metaltoolchain \
        || die "downloading the Metal Toolchain failed. Open Xcode once (it asks you to agree to its license), or install it in Xcode > Settings > Components > Metal Toolchain, then run this script again"
    xcrun -sdk macosx -f metal >/dev/null 2>&1 || die "the Metal compiler is still missing after the download: install it in Xcode > Settings > Components > Metal Toolchain"
fi

step 2 "Verifying your copy of the game"
[[ -f "$GAME/$GAME_FILE" ]] || die "$GAME/$GAME_FILE was not found"
if [[ -n "$GAME_SHA256" ]]; then
    sha="$(shasum -a 256 "$GAME/$GAME_FILE" | awk '{print $1}')"
    [[ "$sha" == "$GAME_SHA256" ]] || die "$GAME_FILE is not the supported release, Steam build 23432849 (SHA-256 $sha). README.md, \"Supported game version\", says how to download that build"
fi

step 3 "Preparing the tools"
[[ -x "$ROOT/.venv/bin/python" ]] || python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --quiet --disable-pip-version-check \
    "capstone==5.0.6" "lief==0.16.6"
export PATH="$ROOT/.venv/bin:$PATH"
# SPIRV-Cross converts the game's shaders to Metal (tools/shaders.py); the app also carries it, for a shader the game
# makes later. The installer brings it (prebuilt/spirv-cross); a source checkout uses one on the PATH, else Homebrew's.
SPIRV_CROSS="$ROOT/prebuilt/spirv-cross"
if [[ ! -x "$SPIRV_CROSS" ]]; then
    if ! command -v spirv-cross >/dev/null 2>&1; then
        command -v brew >/dev/null 2>&1 || die "'spirv-cross' was not found. Install Homebrew (https://brew.sh), then: brew install spirv-cross"
        brew install spirv-cross
    fi
    SPIRV_CROSS="$(command -v spirv-cross)"
fi

cd "$ROOT"
ln -sf "$GAME/$GAME_FILE" orig.exe
step 4 "Translating the game's code to C"
make -s gen PYTHON=.venv/bin/python

step 5 "Compiling"
make -s -j"$(sysctl -n hw.ncpu)" build PYTHON=.venv/bin/python
# another graphics choice builds into a folder of its own, which the SDK names in MAKEFLAGS (BUILD=build-<name>)
build_folder=build
for flag in ${MAKEFLAGS:-}; do
    case "$flag" in
    BUILD=*) build_folder="${flag#BUILD=}" ;;
    esac
done

# The game's shaders are in its compressed archives; the engine hands each one to the renderer as it starts. The
# capture run (src/render/rn_shader.m) starts the game once without drawing anything, keeps every shader it is given
# (the ray tracing ones too) and quits by itself once frames are showing and no new shader has come for a while.
SPIRV="$ROOT/$build_folder/spirv"
step 6 "Collecting the game's shaders (the game starts once and closes by itself)"
if compgen -G "$SPIRV/*.spv" >/dev/null; then
    echo "    using the $(ls "$SPIRV" | grep -c '\.spv$') shaders collected before (remove $SPIRV to collect them again)"
else
    until pgrep -x steam_osx >/dev/null; do
        [[ -t 0 ]] || die "Steam is not running: the game needs it. Start Steam, sign in and run this script again"
        read -r -p "    Start Steam and sign in (the game needs it), then press Return. " _
    done
    mkdir -p "$SPIRV"
    status=0
    RT_RN_SHADER_CAPTURE="$SPIRV" "$ROOT/$build_folder/boot" "$ROOT/$build_folder/TheGreatCircle.exe" "$GAME" \
        >/dev/null 2>&1 || status=$?
    count=$(ls "$SPIRV" | grep -c '\.spv$' || true)
    if [[ $status -ne 0 || $count -eq 0 ]]; then
        rm -rf "$SPIRV"
        die "collecting the shaders failed (exit status $status, $count shaders); the log is ~/Library/Logs/IndianaJonesandtheGreatCircle-recomp.log"
    fi
    echo "    $count shaders"
fi

step 7 "Converting the shaders and packaging"
make -s shaders SPIRV_DIR="$SPIRV" SPIRV_CROSS="$SPIRV_CROSS" PYTHON=.venv/bin/python
make -s package SPIRV_CROSS="$SPIRV_CROSS" PYTHON=.venv/bin/python
# macOS compiles the ray tracing kernel (and a SHADERS=msl build's source shaders) now, once, and keeps the result, so
# the first game start does not spend a minute without ray tracing (the installer does it itself, once the app is in
# its final place: macOS keeps the result per app location)
if [[ -z "${SKIP_SHADER_COMPILE:-}" ]]; then
    echo "    compiling the ray tracing shaders with macOS's Metal compiler (about a minute)"
    app_binary="$ROOT/$build_folder/IndianaJonesandtheGreatCircle.app/Contents/MacOS/IndianaJonesandtheGreatCircle"
    RT_RN_COMPILE_SHADERS=1 "$app_binary" >/dev/null 2>&1 \
        || echo "    note: compiling the shaders failed; the game will compile them the first time it starts (log: ~/Library/Logs/IndianaJonesandtheGreatCircle-recomp.log)"
fi
echo "Done: the app is in $build_folder/"

# Steam updates would replace the build this port supports (README.md, "Supported game version"): offer to hold it
if [[ -t 0 ]]; then
    echo
    echo "Steam will update Indiana Jones and the Great Circle when a new version comes out, and this app only works with build"
    echo "23432849. Keep the game on that build? You can undo it any time with: scripts/updates.sh release"
    read -r -p "Hold game updates? [y/N] " answer
    if [[ "$answer" =~ ^[Yy] ]]; then
        if pgrep -x steam_osx >/dev/null; then
            echo "Steam is running. Quit Steam (Steam > Quit Steam), then run: scripts/updates.sh hold"
        else
            "$ROOT/scripts/updates.sh" hold || echo "Not held; you can try again later with: scripts/updates.sh hold"
        fi
    fi
fi
