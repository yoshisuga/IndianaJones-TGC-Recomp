#!/usr/bin/env python3
"""Regenerate src/render/rn_vk_names.h: every Vulkan command the game and its graphics DLLs can call.

Usage: vk_names.py OUT.h HEADER_DIR IMAGE...

The game imports some commands from vulkan-1.dll and loads the rest through vkGetInstanceProcAddr /
vkGetDeviceProcAddr; NRI.dll and the FidelityFX DLLs load all of theirs that way, from the procedure address the
game hands them. Each image is scanned for names; only those the Vulkan headers in HEADER_DIR declare as commands
(PFN_<name>) are kept, which drops handle type names (vkBuffer, vkImage...) that appear in log strings."""
import pathlib
import re
import sys

out, header_dir, images = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3:]
commands = set()
for header in header_dir.rglob("vulkan*.h"):
    commands.update(re.findall(r"\bPFN_(vk[A-Z]\w+)\)", header.read_text(errors="replace")))
# the Windows-only commands, from vulkan_win32.h (which needs windows.h, so it is not among the headers)
commands.update(["vkCreateWin32SurfaceKHR", "vkGetPhysicalDeviceWin32PresentationSupportKHR",
                 "vkAcquireFullScreenExclusiveModeEXT", "vkReleaseFullScreenExclusiveModeEXT",
                 "vkGetDeviceGroupSurfacePresentModes2EXT", "vkGetPhysicalDeviceSurfacePresentModes2EXT",
                 "vkGetMemoryWin32HandleKHR", "vkGetMemoryWin32HandlePropertiesKHR",
                 "vkImportSemaphoreWin32HandleKHR", "vkGetSemaphoreWin32HandleKHR",
                 "vkImportFenceWin32HandleKHR", "vkGetFenceWin32HandleKHR"])
names = set()
for image in images:
    data = pathlib.Path(image).read_bytes()
    names.update(m.decode() for m in re.findall(rb"(?<![A-Za-z0-9_])(vk[A-Z][A-Za-z0-9]+)(?![A-Za-z0-9_])", data))
found = sorted(names & commands)
with open(out, "w") as f:
    f.write("// Every Vulkan command DOOMTheDarkAges.exe, NRI.dll and the FidelityFX DLLs name (imported, or loaded through\n"
            "// vkGet*ProcAddr), as an X-macro: X(name). Used by rn_trap.c to give each command its own trap.\n"
            "// Regenerate with tools/vk_names.py (make vk-names).\n")
    for name in found:
        f.write("X(%s)\n" % name)
print("%s: %d commands" % (out, len(found)))
