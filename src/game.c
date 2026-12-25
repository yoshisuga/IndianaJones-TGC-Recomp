// Indiana Jones and the Great Circle on Recomp-Framework's win64 target: the game's settings (see framework/win64/runtime/game.h). Every name
// the runtime needs for this game comes from here.
#include "game.h"

int rn_start_check(void);

const RtGame rt_game = {
    .name = "Indiana Jones and the Great Circle",
    .start_check = rn_start_check,   // an M3 or later (hardware ray tracing), else a message (src/render/rn_device.m)
    .exe = "TheGreatCircle.exe",                         // the Windows executable in the game folder
    .win_dir = "C:\\Games\\IndianaJonesandtheGreatCircle",     // where the game believes it is installed (no trailing backslash)
    .data_name = "indiana-jones-and-the-great-circle-recomp",                  // ~/Library/Application Support/indiana-jones-and-the-great-circle-recomp: other drives, saves, settings
    .log_name = "IndianaJonesandtheGreatCircle-recomp",        // ~/Library/Logs/IndianaJonesandtheGreatCircle-recomp.log
    .env_prefix = "INDIANAJONESANDTHEGREATCIRCLE",           // INDIANAJONESANDTHEGREATCIRCLE_GAME_DIR, INDIANAJONESANDTHEGREATCIRCLE_STEAM_OFFLINE, INDIANAJONESANDTHEGREATCIRCLE_CLOUD ...
    .steam_folder = "The Great Circle",       // steamapps/common/The Great Circle, for finding the game
    .steam_app_id = 2677660,         // the game's Steam app ID (0: no Steam)
    .steam_remote_storage = RT_STEAM_STORAGE_LOCAL,   // its profile (settings, the EULA) and saves go only through Steam's
                                                      // storage API: kept on this Mac, in the data folder's steam_cloud/
    .relaunch_prefix = "TheGreatCircle",        // the game starting an exe named TheGreatCircle* relaunches the app
    .computer_name = "MAC",
    // The exe is wrapped in SteamStub, whose loader needs Steam's Windows client: the app carries a copy that starts
    // at the game's own entry point (tools/steamstub.py, made at build time from the player's file) and loads it
    // instead. Its SHA-256 is that of the copy made from the supported release (Steam build 23432849).
    .image = "TheGreatCircle.exe",
    .exe_sha256 = "8353f7d87ca7978fb56cb44ddb181459d6983a7495205bdf27193c1bd40afa7c",
    .source_sha256 = "68ef9be325743e304062728f667fdc6b3fba42243f9065a9a6b48b1b23418311",
    .steam_build = "23432849",
    // that build's depots (steamapps/appmanifest_2677660.acf), for the message after a Steam update: its button copies the
    // Steam console commands that download them
    .steam_depots = (const RtSteamDepot[]){
        { 2677661, "6237523072047006667", 124760039362 },
        { 2677662, "5084568945809971997", 411047360 },
        { 2830501, "6601360459876353050", 224920844 },
        { 0 },
    },
    .steam_update_help = "Afterwards, to keep Steam from updating the game again: quit Steam and run "
                         "scripts/updates.sh hold in the project's folder (README.md, \"Supported game version\").",
    // what SteamStub checked: the game only starts with Steam for Mac running and signed in to an account that owns it
    .steam_require_ownership = 1,
    // the exe is compiled for AVX2 and translated with it (RECOMP_AVX in the Makefile): CPUID reports it
    .cpu_avx2 = 1,
    // id Tech hides the cursor and re-centers it every frame
    .virtual_cursor = 1,
    // Temporal anti-aliasing off (r_antialiasing 4 is the game's default): its resolve smears and flashes on this
    // renderer (every other frame blurred, some frames one flat color) until that pass is fixed
    // No safe-mode question after a session that didn't end cleanly: the runtime answers "Yes" to every message box, and
    // safe mode deletes the saved video settings (TheGreatCircleConfig.local), so they were lost at every launch
    .extra_args = (const char *const[]){ "+set", "r_antialiasing", "0", "+set", "com_safemodeCheckAfterCrash", "0", NULL },
};

// RT_RN_COMPILE_SHADERS=1 (scripts/build.sh and the installer): macOS compiles the ray tracing kernels and the app quits,
// before the game loads anything. macOS keeps what it compiled for this app location, so the first game start does not
// wait for it.
#include <stdlib.h>
#include <unistd.h>
__attribute__((constructor)) static void compile_shaders_only(void) {
    if (!getenv("RT_RN_COMPILE_SHADERS")) return;
    extern int rn_compile_shaders(void);
    _exit(rn_compile_shaders());
}
