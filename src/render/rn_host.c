// What the framework's window and input code expects from the graphics layer (runtime/vulkan.c provides these in
// the framework's Vulkan games; this renderer replaces that file).
#include <stdio.h>
#include "rn.h"

// the game's window (the HWND the engine renders to): gamepad hot-plug messages and scripted input go there. Set by
// the renderer when the engine creates its surface.
uint64_t rt_last_surface_hwnd;

// a screenshot asked for by scripted input (RT_INPUT "shot=path"): taken at the next present
char rn_shot_path[1024];
_Atomic int rn_shot_pending;
void rt_request_screenshot(const char *path) { snprintf(rn_shot_path, sizeof rn_shot_path, "%s", path); rn_shot_pending = 1; }

// F9 / F10 in window.c: the Vulkan layer's frame snapshot and pipeline bisection. Free for the renderer's own debug
// tools later.
void rt_vk_snapshot_request(void) { }
void rt_vk_skip_next(void) { }
