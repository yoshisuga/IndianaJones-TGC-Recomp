// The performance overlay's lines about the graphics API (patches.txt, F_1404aedfe and the system info F_140891840):
// the game prints "Vulkan driver <api version>" and "Vulkan engine 1.4.304.1" (the Vulkan SDK it was built with, a
// fixed string). Here they name what runs: the Metal version the GPU supports and the macOS version (the GPU driver
// ships with macOS).
#import <Metal/Metal.h>
#include <stdio.h>
#include <sys/sysctl.h>
#include "rn.h"
#include "rn_objects.h"

const char *rn_overlay_api(void) {   // "Metal 4", from the device
    static char text[32];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        id<MTLDevice> d = rn_gpu.mtl ? RN_OBJ(id<MTLDevice>, rn_gpu.mtl) : MTLCreateSystemDefaultDevice();
        snprintf(text, sizeof text, "%s", [d supportsFamily:MTLGPUFamilyMetal4]   ? "Metal 4"
                                          : [d supportsFamily:MTLGPUFamilyMetal3] ? "Metal 3"
                                                                                   : "Metal");
    });
    return text;
}

const char *rn_overlay_os(void) {   // "macOS 26.2 (25C56)"
    static char text[64];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        char version[32] = "?", build[32] = "?";
        size_t n = sizeof version;
        sysctlbyname("kern.osproductversion", version, &n, NULL, 0);
        n = sizeof build;
        sysctlbyname("kern.osversion", build, &n, NULL, 0);
        snprintf(text, sizeof text, "macOS %s (%s)", version, build);
    });
    return text;
}
