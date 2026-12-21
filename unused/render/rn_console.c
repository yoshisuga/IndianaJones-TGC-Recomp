// Optional console graphics settings. Off by default: without one of these variables the game keeps its PC settings.
//
//   RT_RN_SERIES_S=1   RT_RN_SERIES_X=1   RT_RN_PS5=1   RT_RN_PS5_PRO=1
//
// An addition to the Series S settings, also off by default; it does nothing without RT_RN_SERIES_S:
//
//   RT_RN_SERIES_S_PC_SHADING=1   leave r_DeferredTexturingDensityThreshold at its PC value. The console's value moves
//                                 part of the surface shading from one compute pass to the draws.
//
// The exe still carries the values its settings take on each console, as a list of {setting, value, platform mask}.
// At startup the graphics values of the chosen console are read from that list and set. They are then held: the PC
// quality menu sets many of the same settings later, and would otherwise undo them. Resolution and the menu's own
// quality levels are not in the list, so those stay as chosen in the game.
//
// The game's own switch for this (com_platform) is not used: it also changes input, menus and the boot video, and
// other code tests it.
#include <stdatomic.h>
#include <stdlib.h>
#include <strings.h>
#include "rn.h"

enum {
    G_SETTINGS     = 0x14a9707d0,   // the settings system; +8: its lists
    G_SETTING_SET  = 0x14214d5a0,   // (setting, value string, force)
    VT_FIND        = 0x20,          // (system, name) -> setting or 0
    LIST_OVERRIDES = 0x48,          // in the lists: array of platform overrides, then their count
    LIST_COUNT     = 0x50,
    G_GROUP_PC_LOW   = 0x1468d9b48,   // platform masks of the groups of platforms the game applies first
    G_GROUP_CONSOLE  = 0x1468d9b4c,
    G_GROUP_CONSOLE2 = 0x1468d9b50,
};

static const struct {
    const char *variable;
    const char *name;
    uint32_t mask;   // HARDWARE_PLATFORM_BIT_*
} consoles[] = {
    {"RT_RN_SERIES_S", "Xbox Series S", 0x40},     // LOCKHART
    {"RT_RN_SERIES_X", "Xbox Series X", 0x80},     // ANACONDA
    {"RT_RN_PS5",      "PS5",           0x100},    // PROSPERO
    {"RT_RN_PS5_PRO",  "PS5 Pro",       0x1000},   // TRINITY
};

#define MAX_HELD 128
static struct {
    uint64_t setting;
    uint64_t value;   // the game's own string
    bool off_allowed;
} held[MAX_HELD];
static _Atomic int held_count;

static bool starts_with(const char *s, const char *prefix) {
    return strncasecmp(s, prefix, strlen(prefix)) == 0;
}

// Graphics settings only, and none that are tied to the console's own hardware or that pick another render path.
static bool wanted(const char *name) {
    static const char *const left_out[] = {
        "r_VRS",                          // variable rate shading: the menu decides
        "r_VRCS",
        "r_hdrDisplay",                   // the display, not the picture's quality
        "r_shaderLimits_",                // how the console's GPU shares its cores
        "r_renderThreadStackSizeKB",
        "r_useDeferredTexturingLighting", // PS5 Pro: a different lighting path, never run in this port
    };
    for (size_t i = 0; i < sizeof left_out / sizeof *left_out; i++)
        if (starts_with(name, left_out[i])) return false;
    return starts_with(name, "r_") || starts_with(name, "destructible_") || starts_with(name, "prop_");
}

static bool switched_on(const char *variable) {
    const char *v = getenv(variable);
    return v && atoi(v) != 0;
}

static int chosen_console(void) {
    int chosen = -1;
    for (int i = 0; i < (int)(sizeof consoles / sizeof *consoles); i++) {
        if (!switched_on(consoles[i].variable)) continue;
        if (chosen < 0) chosen = i;
        else RN_LOG("console settings: %s ignored, %s is already chosen\n", consoles[i].variable, consoles[chosen].name);
    }
    return chosen;
}

static void hold(uint64_t setting, const char *name, uint64_t value, int *count) {
    int i = 0;
    while (i < *count && held[i].setting != setting) i++;
    if (i == MAX_HELD) {
        RN_LOG("console settings: no room for %s\n", name);
        return;
    }
    held[i].setting = setting;
    held[i].value = value;
    held[i].off_allowed = strcasecmp(name, "r_motionBlurQuality") == 0;   // a player's choice on the consoles too
    if (i == *count) ++*count;
}

// Called once, where the game has read its command line and applied its own platform (patches.txt, 14213ba8a).
void rn_console_apply(CPU *c) {
    extern void menu_apply(CPU *);   // src/menu.c: the video menu's choices
    menu_apply(c);
    int console = chosen_console();
    bool series_s = console >= 0 && consoles[console].mask == 0x40;
    bool pc_shading = switched_on("RT_RN_SERIES_S_PC_SHADING");
    if (pc_shading && !series_s) RN_LOG("console settings: RT_RN_SERIES_S_PC_SHADING ignored, it needs RT_RN_SERIES_S\n");
    if (console < 0) return;
    uint64_t system = rd64(G_SETTINGS);
    uint64_t lists = rd64(system + 8);
    uint64_t find = rd64(rd64(system) + VT_FIND);
    int overrides = (int)rd32(lists + LIST_COUNT);
    // The game's order (F_14214ef00): values shared by a group of platforms first, then the others, which win.
    const uint32_t groups[5] = {rd32(G_GROUP_PC_LOW), 2, 4, rd32(G_GROUP_CONSOLE), rd32(G_GROUP_CONSOLE2)};
    int count = 0;
    for (int pass = 0; pass <= 5; pass++) {
        for (int i = 0; i < overrides; i++) {
            uint64_t data = rd64(rd64(rd64(lists + LIST_OVERRIDES) + 8 * (uint64_t)i));
            uint32_t mask = rd32(data + 0x10);
            if (!(mask & consoles[console].mask)) continue;
            int group = 0;
            while (group < 5 && groups[group] != mask) group++;
            if (group != pass) continue;   // pass 5: in no group
            uint64_t name = rd64(data);
            if (!wanted(PTR(name))) continue;
            if (series_s && pc_shading && strcasecmp(PTR(name), "r_DeferredTexturingDensityThreshold") == 0) {
                RN_LOG("console settings: r_DeferredTexturingDensityThreshold left at its PC value (RT_RN_SERIES_S_PC_SHADING)\n");
                continue;
            }
            uint64_t args[2] = {system, name};
            uint64_t setting = guest_call(c, find, 2, args);
            if (setting) hold(setting, PTR(name), rd64(data + 8), &count);
            else RN_LOG("console settings: the game has no %s\n", (const char *)PTR(name));
        }
    }
    atomic_store_explicit(&held_count, count, memory_order_release);
    for (int i = 0; i < count; i++) {
        uint64_t info = rd64(held[i].setting);
        RN_LOG("console settings: %s %s (was %s)\n", (const char *)PTR(rd64(info + 0x28)), (const char *)PTR(held[i].value), (const char *)PTR(rd64(info)));
        uint64_t args[3] = {held[i].setting, held[i].value, 1};
        guest_call(c, G_SETTING_SET, 3, args);
    }
    RN_LOG("console settings: %s, %d graphics settings held\n", consoles[console].name, count);
}

// Called wherever the game sets a setting (patches.txt, 14214d5aa). Returns the value to use: the game's, unless the
// setting is held.
uint64_t rn_console_value(uint64_t setting, uint64_t value) {
    extern uint64_t menu_setting_value(uint64_t, uint64_t);   // src/menu.c
    value = menu_setting_value(setting, value);
    int count = atomic_load_explicit(&held_count, memory_order_acquire);
    for (int i = 0; i < count; i++) {
        if (held[i].setting != setting) continue;
        if (held[i].off_allowed && value && strcmp(PTR(value), "0") == 0) return value;
        return held[i].value;
    }
    return value;
}

// Path tracing stays off until its denoiser works (patches.txt, 140c2f482): the engine's "path tracing supported" flag
// is cleared, which hides the graphics menu's option. RT_RN_PATH_TRACING=1 keeps the engine's own value.
uint8_t rn_path_tracing(uint8_t supported) {
    if (getenv("RT_RN_PATH_TRACING")) return supported;
    if (supported) RN_LOG("path tracing: hidden (its denoiser, NRD through nri.dll, is not implemented; RT_RN_PATH_TRACING=1 to allow)\n");
    return 0;
}
