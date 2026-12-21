// id Tech 7's shaders on Metal (RE1 style: the engine's own shader objects).
//
// A render program (idDeclRenderProg) carries up to 7 stage blobs (+0x2a50 + 0x18*k: {data, size}) and creates a
// shader object for each (141c128a0 -> 141c12a20, into +0x2b40[k]). The game ships the stages as SPIR-V; it is the
// input of the build-time conversion to Metal (SPIRV-Cross -> MSL -> metallib), nothing more: no Vulkan runs.
//
// 141c12a20 (rn_shader_create): the shader object is an RnShader holding the SPIR-V and its hash. With
// RT_RN_SHADER_DUMP=1 every new blob is written to ~/Library/Caches/IndianaJonesTGC-recomp/spirv/<hash>.spv, the input
// of tools/shaders.py (MSL and the metallib the renderer loads).
#import <Metal/Metal.h>
#include <sys/stat.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_pipeline.h"


static uint64_t fnv64(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ull; }
    return h;
}

static const char *dump_dir(void) {
    static char dir[1024];
    static int state = -1;
    if (state < 0) {
        state = 0;
        const char *to = getenv("RT_RN_SHADER_CAPTURE");   // (the capture run names the folder)
        if (to && *to) {
            strlcpy(dir, to, sizeof dir);
            mkdir(dir, 0755);
            state = 1;
        } else if (getenv("RT_RN_SHADER_DUMP")) {
            const char *home = getenv("HOME");
            snprintf(dir, sizeof dir, "%s/Library/Caches/IndianaJonesTGC-recomp", home ? home : "/tmp");
            mkdir(dir, 0755);
            strlcat(dir, "/spirv", sizeof dir);
            mkdir(dir, 0755);
            state = 1;
        }
    }
    return state ? dir : NULL;
}

// The capture run (RT_RN_SHADER_CAPTURE=<folder>, scripts/build.sh): a build with no shaders yet starts the game
// once to collect them from the engine, which creates every render program's stages as it starts, the ray tracing
// ones (raygen, hit, miss) included; ray tracing is switched on as well (as RT_RN_RT_FORCE does, where the GPU has it).
// Nothing is drawn meanwhile. The engine makes a couple of stages first and the rest (977 of 979) in one burst about
// 10 s later; the run ends 5 s after that burst (at least 100 shaders, frames being presented, no new shader). It does not wait for the ray tracing pipeline: the engine makes that when a level loads, not on the main
// menu. Not collected: the path tracing and DLSS ray reconstruction programs, which the engine leaves out when those
// are unsupported (on the Mac, 32 of the 1011 stages). Exit status 0: complete; 3: it gave up waiting.
_Atomic uint64_t rn_capture_presents;   // rn_frame.m
_Atomic int rn_capture_rt;              // rn_rt.m: the ray tracing pipeline was created
static _Atomic uint64_t capture_last; static _Atomic uint32_t capture_n;
bool rn_capturing(void) { static int on = -1; if (on < 0) { const char *e = getenv("RT_RN_SHADER_CAPTURE"); on = e && *e; } return on; }
static void *capture_watch(void *arg) {
    uint64_t t0 = rn_now();
    for (;;) {
        usleep(500000);
        uint64_t now = rn_now();
        bool ready = rn_capture_presents >= 120 && capture_n >= 100;
        double idle = (now - capture_last) / 1e9, all = (now - t0) / 1e9;
        if ((ready && idle > 5) || all > 300) {
            RN_LOG("capture: %u shaders in %.0f s (%llu frames, ray tracing pipeline %s)%s\n", (unsigned)capture_n, all,
                   (unsigned long long)rn_capture_presents, rn_capture_rt ? "seen" : rn_rt_enabled() ? "not seen" : "not offered on this GPU",
                   ready ? "" : ": gave up waiting");
            _exit(ready ? 0 : 3);
        }
    }
    return NULL;
}
// the engine's shader module for one stage of a render program, from its SPIR-V blob {data, size}
static void shader_create(uint64_t blob, uint64_t name, uint64_t out);
// id Tech 8: 140b44500(const {data, int size, ...} stages[] (0x18 bytes each), int stage, const char *name,
// RnShader **out): the old shader object is replaced (the engine destroyed its VkShaderModule there)
// vkCreateShaderModule (Indy's MOTOR, rn_vk_indy.m): the same shader object, from the create info's SPIR-V
void rn_shader_module(const void *code, size_t size, uint64_t out) {
    struct { uint64_t data; int32_t size; } blob = { (uint64_t)(uintptr_t)code, (int32_t)size };
    wr64(out, 0);
    shader_create((uint64_t)(uintptr_t)&blob, 0, out);
}
void rn_shader_create(CPU *c) { shader_create(A0 + 0x18ull * (uint64_t)(int64_t)(int32_t)A1, A2, A3); }
static void shader_create(uint64_t blob, uint64_t name, uint64_t out) {
    RnShader *old = PTR(rd64(out));
    if (old) { free(old->spirv); free(old); wr64(out, 0); }
    int64_t size = (int64_t)(int32_t)rd32(blob + 8);   // (an int: the engine reads it with movsxd)
    if (size <= 0) return;
    const uint8_t *data = PTR(rd64(blob));
    RnShader *s = calloc(1, sizeof *s);
    s->spirv = malloc((size_t)size);
    memcpy(s->spirv, data, (size_t)size);
    s->words = (uint32_t)(size / 4);
    s->hash = fnv64(data, (size_t)size);
    if (name) strlcpy(s->name, PTR(name), sizeof s->name);
    if (rn_capturing()) {
        capture_last = rn_now(); capture_n++;
        static _Atomic int started;
        if (!atomic_exchange(&started, 1)) { pthread_t t; pthread_create(&t, NULL, capture_watch, NULL); }
    }
    const char *dir = dump_dir();
    if (dir) {
        char p[1200];
        snprintf(p, sizeof p, "%s/%016llx.spv", dir, (unsigned long long)s->hash);
        struct stat st;
        if (stat(p, &st) != 0) {
            FILE *f = fopen(p, "wb");
            if (f) { fwrite(data, 1, (size_t)size, f); fclose(f); }
            snprintf(p, sizeof p, "%s/%016llx.name", dir, (unsigned long long)s->hash);
            f = fopen(p, "w");
            if (f) { fputs(s->name, f); fclose(f); }
        }
    }
    if (!rn_capturing()) { extern void rn_shader_late(uint64_t, const void *, size_t, const char *); rn_shader_late(s->hash, data, (size_t)size, s->name); }
    static _Atomic uint64_t n;
    if (rn_trace && ++n % 500 == 0) RN_LOG("shaders: %llu created\n", n);
    wr64(out, RN_TOKEN(s));
}
