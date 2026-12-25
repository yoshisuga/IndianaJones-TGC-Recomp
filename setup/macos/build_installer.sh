#!/bin/bash
#
# Builds the macOS distribution of Indiana Jones and the Great Circle Recomp (from DOOM The Dark Ages Recomp's, MIT):
#
#   IndianaJones-TGC-Recomp-macOS.dmg
#     Install Indiana Jones and the Great Circle Recomp.app   installer wizard (Installer.swift) carrying
#       source/                    this project's source, including the framework submodule - no game files
#       source/prebuilt/spirv-cross   SPIRV-Cross (Khronos, Apache-2.0), which converts the game's shaders on the user's Mac
#     Third-Party Notices.txt
#
# The installer builds the game on the user's Mac from their own copy of Indiana Jones and the Great Circle (the Windows release from
# Steam, build 23432849), by running scripts/build.sh.
#
# Requirements: Xcode Command Line Tools (swiftc, git) and SPIRV-Cross (on the PATH, e.g. Homebrew's, the Vulkan
# SDK's, or SPIRV_CROSS=<path>).
# The installer's icon is docs/logo.png when the project has one, else macOS's own (the game's icon is not carried: the
# installed app takes it from the player's copy).
# Usage: setup/macos/build_installer.sh [output dir]

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SETUP="${ROOT}/setup/macos"
OUT="${1:-${ROOT}/build-macos-dist}"
STAGE="${OUT}/stage"
MIN_MACOS="26.0"   # the renderer is Metal 4

APP_NAME="Indiana Jones and the Great Circle Recomp"
INSTALLER="${STAGE}/dmg/Install ${APP_NAME}.app"
DMG="${OUT}/IndianaJones-TGC-Recomp-macOS.dmg"

die() { echo "error: $*" >&2; exit 1; }

git -C "${ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "run this from a git checkout"
SPIRV_CROSS="${SPIRV_CROSS:-$(command -v spirv-cross || ls -d "$HOME"/VulkanSDK/*/macOS/bin/spirv-cross 2>/dev/null | sort | tail -1)}"
[[ -x "${SPIRV_CROSS}" ]] || die "SPIRV-Cross was not found: brew install spirv-cross, or set SPIRV_CROSS=<path to spirv-cross>"
VERSION="${VERSION:-$(git -C "${ROOT}" describe --tags 2>/dev/null || echo 0.1)}"
VERSION="${VERSION#v}"

rm -rf "${STAGE}"
mkdir -p "${INSTALLER}/Contents/MacOS" "${INSTALLER}/Contents/Resources/source"

# The project's own files: tracked, or new and not ignored (.gitignore is a whitelist that keeps out game code and
# data), here and in the framework submodule.
# The framework's third_party submodules (DXVK, FFmpeg, dxbc-spirv, SPIRV-Cross) are for its 32-bit Windows target
# and not used here; uninitialized, they are listed as bare directories, so only regular files are copied.
source_files() {
    git ls-files --cached --others --exclude-standard | grep -v "^framework$"
    git -C framework ls-files --cached --others --exclude-standard | sed "s#^#framework/#"
}
(cd "${ROOT}" && source_files | sort -u | grep -v "^docs/" \
    | grep -v -E "^framework/third_party/(dxvk|ffmpeg|dxbc-spirv|spirv-cross)(/|$)" | while read -r f; do
    [[ -f "$f" ]] || continue
    mkdir -p "${INSTALLER}/Contents/Resources/source/$(dirname "$f")"
    cp -p "$f" "${INSTALLER}/Contents/Resources/source/$f"
done)
# SPIRV-Cross (open source: Khronos, Apache-2.0), for scripts/build.sh to convert the game's shaders on the user's Mac.
# Nothing of the game's is carried: its shaders are collected from the user's own copy during the build.
mkdir -p "${INSTALLER}/Contents/Resources/source/prebuilt"
cp "${SPIRV_CROSS}" "${INSTALLER}/Contents/Resources/source/prebuilt/spirv-cross"
codesign --force --sign - "${INSTALLER}/Contents/Resources/source/prebuilt/spirv-cross" 2>/dev/null || true
printf 'spirv-cross: SPIRV-Cross by The Khronos Group, Apache License 2.0\nhttps://github.com/KhronosGroup/SPIRV-Cross\n' > "${INSTALLER}/Contents/Resources/source/prebuilt/THIRD_PARTY.txt"

sed -e "s/@VERSION@/${VERSION}/g" -e "s/@MIN_MACOS@/${MIN_MACOS}/g" "${SETUP}/InstallerInfo.plist" > "${INSTALLER}/Contents/Info.plist"
xcrun swiftc -O -swift-version 5 -target "arm64-apple-macos${MIN_MACOS}" "${SETUP}/Installer.swift" -o "${INSTALLER}/Contents/MacOS/installer"
[[ -f "${SETUP}/WelcomeImage.png" ]] && cp "${SETUP}/WelcomeImage.png" "${INSTALLER}/Contents/Resources/"
# The installer\'s icon: docs/logo.png; without it, the default app icon
ICON_SRC=""
[[ -f "${ROOT}/docs/logo.png" ]] && ICON_SRC="${ROOT}/docs/logo.png"
if [[ -n "${ICON_SRC}" ]]; then
    ICONSET="${STAGE}/AppIcon.iconset"
    rm -rf "${ICONSET}" && mkdir -p "${ICONSET}"
    for size in 16 32 128 256; do
        sips -z "${size}" "${size}" "${ICON_SRC}" --out "${ICONSET}/icon_${size}x${size}.png" >/dev/null
        if [[ ${size} -le 128 ]]; then
            sips -z $((size * 2)) $((size * 2)) "${ICON_SRC}" --out "${ICONSET}/icon_${size}x${size}@2x.png" >/dev/null
        fi
    done
    iconutil -c icns "${ICONSET}" -o "${INSTALLER}/Contents/Resources/AppIcon.icns"
fi

# Ad hoc signature: Apple Silicon only runs signed code. Distribution outside this Mac
# needs a Developer ID signature and notarization; set SIGN_ID to use one.
SIGN_ID="${SIGN_ID:--}"
SIGN_OPTS=()
[[ "${SIGN_ID}" != "-" ]] && SIGN_OPTS=(--options runtime --timestamp)
codesign --force --sign "${SIGN_ID}" "${SIGN_OPTS[@]+"${SIGN_OPTS[@]}"}" "${INSTALLER}"

cp "${ROOT}/THIRD_PARTY_NOTICES" "${STAGE}/dmg/Third-Party Notices.txt"
rm -f "${DMG}"
hdiutil create -volname "${APP_NAME}" -srcfolder "${STAGE}/dmg" -ov -format UDZO "${DMG}" >/dev/null
echo "Created ${DMG}"
