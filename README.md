# Indiana Jones and the Great Circle (IndianaJonesandtheGreatCircle-Recomp)

A static recompilation of Indiana Jones and the Great Circle to native arm64 macOS on
[Recomp-Framework](https://github.com/NightSightProductions/Recomp-Framework) (`framework/`, target `win64`).
Nothing from the game is stored here: the app is built from your own copy.

## What you need

- A Mac with an M3 or later chip (the game needs hardware ray tracing) and macOS 26. The game uses about 11 GB of memory
  at low settings and 14 to 17 GB at higher ones. Tested on one Mac so far, an M3 Max.
- The Windows version of the game from Steam, Steam build 23432849 (see below).
- Steam for Mac, running and signed in to the account that owns the game: while building and whenever you play.
- Xcode (free, from the App Store), opened once. The build downloads its Metal Toolchain if it is missing.
- About 6 GB of free disk space while building.

## Install

Download `IndianaJones-TGC-Recomp-macOS.dmg` from
[Releases](https://github.com/yoshisuga/IndianaJones-TGC-Recomp/releases), open it, start the installer from the disk image
(don't copy it out first) and choose your game folder. It translates and compiles the
game on your Mac, starts it once for a few seconds to collect its shaders, and installs
"Indiana Jones and the Great Circle.app". The installer contains no part of the game.

It is not notarized by Apple, so macOS blocks it the first time: allow it under System Settings > Privacy & Security.

The same without its window:

```
"Install Indiana Jones and the Great Circle Recomp.app/Contents/MacOS/installer" --game "/path/to/The Great Circle" --to /Applications
```

## Build from source

```
scripts/build.sh "/path/to/The Great Circle"
```

Needs SPIRV-Cross too (`brew install spirv-cross`), and in `framework/` this fork of Recomp-Framework, which has fixes the
game relies on:

```
git clone -b win64/not-functions-list https://github.com/yoshisuga/Recomp-Framework framework
```

Without a path, the script looks in the Steam library. The app is made in `build/`.

`setup/macos/build_installer.sh` makes the installer's disk image in `build-macos-dist/`.

## Known problems

- Temporal anti-aliasing is off, because it smears the picture. MetalFX upscaling is not connected.
- A red light smudge can show after fast turns.
- Saves stay on the Mac: they are not synced with Steam Cloud.
- Peru and the start of Gizeh have been tested; other levels have had little or no testing.

## Supported game version

This port works with **Steam build 23432849** only (`TheGreatCircle.exe` SHA-256
`68ef9be325743e304062728f667fdc6b3fba42243f9065a9a6b48b1b23418311`). A game update stops it until the port has a version for
the new build. To keep Steam from updating the game, quit Steam and run `scripts/updates.sh hold` (`release` undoes it),
or choose "Hold game updates" in the installer. Don't use "Verify integrity of game files" while it is held.

If Steam has updated the game, the app says so and copies the commands that download the supported build:

```
download_depot 2677660 2677661 6237523072047006667
download_depot 2677660 2677662 5084568945809971997
download_depot 2677660 2830501 6601360459876353050
```

Paste them into the Steam console (`steam://open/console`), then copy the downloaded files into the game folder.

## Layout

| Path | |
|---|---|
| `Makefile` | The project's settings; the build rules come from `framework/win64/win64.mk` |
| `src/` | The game's settings for the runtime and any native code of the project's own |
| `native.txt`, `patches.txt` | Guest functions and instructions the project replaces with C |
| `recomp.json` | Describes the project to the framework's recomp check (`framework/tests/recomps/check.py`) |
| `scripts/`, `setup/macos/` | The build, and the installer that runs it on a player's Mac |

## Credits

Built on NightSightProductions' Recomp-Framework and DOOM The Dark Ages Recomp (MIT): see `THIRD_PARTY_NOTICES`.
