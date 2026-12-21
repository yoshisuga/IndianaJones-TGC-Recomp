# Indiana Jones and the Great Circle (IndianaJonesandtheGreatCircle-Recomp)

A static recompilation of Indiana Jones and the Great Circle to native arm64 macOS on
[Recomp-Framework](https://github.com/NightSightProductions/Recomp-Framework) (`framework/`, target `win64`).
Nothing from the game is stored here: the app is built from your own copy.

## Build

```
scripts/build.sh "/path/to/The Great Circle"
```

Without a path, the script looks in the Steam library (`steamapps/common/The Great Circle`). It checks the game,
translates its code to C, compiles it and packages the app in `build/`.

## Layout

| Path | |
|---|---|
| `Makefile` | The project's settings; the build rules come from `framework/win64/win64.mk` |
| `src/` | The game's settings for the runtime and any native code of the project's own |
| `native.txt`, `patches.txt` | Guest functions and instructions the project replaces with C |
| `recomp.json` | Describes the project to the framework's recomp check (`framework/tests/recomps/check.py`) |
