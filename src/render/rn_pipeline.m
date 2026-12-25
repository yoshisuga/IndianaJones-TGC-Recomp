// id Tech 7's pipelines on Metal.
//
// The engine creates a pipeline when its pipeline cache misses, synchronously inside a draw (141c36450 ->
// 141c2f6f0), from the program's shader objects (rn_shader.m) and its state key. The create site (patched) builds a
// Metal render pipeline from the description the engine assembled there; the render target formats come from the
// render pass cache entry, which records the context's formats when the engine creates it (patched site in
// 141c36990). Shaders come from build/shaders/doom.metallib (tools/shaders.py) with its manifest: which argument
// buffer and push constant indices each one uses and where each (set, binding) sits in its argument buffers.
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <mach-o/dyld.h>
#include <unistd.h>
#include <spawn.h>
#include <errno.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_pipeline.h"

// ---------------- the shader library and its manifest ----------------
static id<MTLLibrary> library;
// shaders as Metal source: plain function name -> @[its library, its qualified name], once its file is compiled
static NSMutableDictionary<NSString *, NSArray *> *src_fn;
static pthread_mutex_t src_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t src_cv = PTHREAD_COND_INITIALIZER;
static int src_pending, src_failed;
static int rt_modules;
static RnShaderInfo *infos;   // sorted by hash
static uint32_t ninfo;

static int by_hash(const void *a, const void *b) {
    uint64_t x = ((const RnShaderInfo *)a)->hash, y = ((const RnShaderInfo *)b)->hash;
    return x < y ? -1 : x > y;
}
static RnShaderInfo *info_add(uint64_t h, uint32_t *cap) {
    if (ninfo && infos[ninfo - 1].hash == h) return &infos[ninfo - 1];
    if (ninfo == *cap) { *cap = *cap ? *cap * 2 : 1024; infos = realloc(infos, *cap * sizeof *infos); }
    RnShaderInfo *s = &infos[ninfo++];
    memset(s, 0, sizeof *s);
    s->hash = h; s->push_index = -1;
    for (int i = 0; i < RN_SETS; i++) s->set_index[i] = -1;
    return s;
}
// one manifest line (tools/shaders.py) into a shader's entry
static void manifest_line(RnShaderInfo *s, char k, const char *rest) {
    int a, b, c2, d; char kind, st[8];
    switch (k) {
    case 'S': sscanf(rest, "%7s", st); s->stage = st[0] == 'v' ? RN_VERT : st[0] == 'f' ? RN_FRAG : RN_COMP; break;
    case 'P': if (sscanf(rest, "%d", &a) == 1) s->push_index = a; break;
    case 'T': if (sscanf(rest, "%d %d %d", &a, &b, &c2) == 3 && a < RN_SETS) { s->set_index[a] = b; s->set_size[a] = c2; } break;
    case 'F':
        if (sscanf(rest, "%d %d %d %d %c", &a, &b, &c2, &d, &kind) == 5 && a < RN_SETS) {
            s->field = realloc(s->field, (s->nfield + 1) * sizeof *s->field);
            s->field[s->nfield++] = (RnField){(uint8_t)a, (uint8_t)kind, (uint16_t)b, (uint32_t)c2, (uint32_t)d};
            if (d == 0) s->set_unsized[a] = (uint16_t)s->nfield;
        }
        break;
    case 'X': s->raw_writes = true; break;
    case 'M': s->minmax = true; break;
    case 'W': sscanf(rest, "%d %d %d", &a, &b, &c2); s->wg[0] = a; s->wg[1] = b; s->wg[2] = c2; break;
    case 'R': if (sscanf(rest, "%d", &a) == 1) { s->rt_index = a + 1; s->rt_raygen = strstr(rest, "rgen") != NULL; if (a + 1 > rt_modules) rt_modules = a + 1; } break;
    }
}
static void load(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        { extern bool rn_capturing(void); if (rn_capturing()) { RN_LOG("shaders: none loaded (the capture run)\n"); return; } }
        char exe[1024]; uint32_t n = sizeof exe;
        if (_NSGetExecutablePath(exe, &n) != 0) exe[0] = 0;
        char *slash = strrchr(exe, '/'); if (slash) *slash = 0;
        const char *dirs[] = {"%s/shaders", "%s/../Resources", "%s/../Resources/shaders", "%s/../build/shaders", "build/shaders"};
        const char *sdirs[] = {"%s/../Resources/shaders_msl", "%s/shaders/source", "%s/../build/shaders/source", "build/shaders/source"};
        char dir[1200] = "", p[1300];
        id<MTLDevice> gpu = rn_gpu.mtl ? RN_OBJ(id<MTLDevice>, rn_gpu.mtl) : MTLCreateSystemDefaultDevice();
        // the precompiled library, unless RT_RN_SHADERS_MSL asks for the source
        for (int i = 0; i < 5 && !getenv("RT_RN_SHADERS_MSL"); i++) {
            if (getenv("RT_RN_SHADER_DIR")) snprintf(dir, sizeof dir, "%s", getenv("RT_RN_SHADER_DIR"));   // (another build of the library, to compare)
            else snprintf(dir, sizeof dir, dirs[i], exe);
            snprintf(p, sizeof p, "%s/doom.metallib", dir);
            if (access(p, R_OK) == 0) break;
            dir[0] = 0;
        }
        if (dir[0]) {
            NSError *err = nil;
            library = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(p)] error:&err];
            if (!library) { RN_LOG("shaders: %s: %s\n", p, err.localizedDescription.UTF8String); return; }
        } else {
            // Metal source (a build without Apple's offline compiler: tools/shaders.py --source): batch_*.metal, each
            // shader in a namespace of its own (n<hash>::s_<hash>), and rt.metal. macOS compiles them, all at once,
            // and keeps what it compiled: about 30 s the first time (scripts/build.sh does it:
            // RT_RN_COMPILE_SHADERS), nothing after. A function asked for meanwhile waits for all of them.
            for (int i = 0; i < 4; i++) {
                snprintf(dir, sizeof dir, sdirs[i], exe);
                snprintf(p, sizeof p, "%s/manifest.txt", dir);
                if (access(p, R_OK) == 0) break;
                dir[0] = 0;
            }
            if (!dir[0]) { RN_LOG("shaders: no doom.metallib and no shader source (make shaders)\n"); return; }
            src_fn = [NSMutableDictionary new];
            uint64_t t0 = rn_now();
            NSArray<NSString *> *files = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(dir) error:nil];
            NSMutableArray<NSString *> *names = [NSMutableArray new], *srcs = [NSMutableArray new];
            for (NSString *f in files) {
                if (![f hasSuffix:@".metal"]) continue;
                NSString *src = [NSString stringWithContentsOfFile:[@(dir) stringByAppendingPathComponent:f] encoding:NSUTF8StringEncoding error:nil];
                if (src) { [names addObject:f]; [srcs addObject:src]; }
            }
            pthread_mutex_lock(&src_mu); src_pending = (int)srcs.count; pthread_mutex_unlock(&src_mu);
            RN_LOG("shaders: compiling %d Metal source files from %s\n", src_pending, dir);
            for (NSUInteger i = 0; i < srcs.count; i++) {
                NSString *f = names[i];
                MTLCompileOptions *o = [MTLCompileOptions new];
                o.languageVersion = MTLLanguageVersion3_1;   // (as tools/shaders.py compiles them: native texture atomics)
                o.mathMode = MTLMathModeSafe;   // (no fast math: NaN must not end loops differently than on Vulkan)
                [gpu newLibraryWithSource:srcs[i] options:o completionHandler:^(id<MTLLibrary> l, NSError *e) {
                    pthread_mutex_lock(&src_mu);
                    if (l) for (NSString *q in l.functionNames) {
                        NSRange r = [q rangeOfString:@"::" options:NSBackwardsSearch];
                        src_fn[r.location == NSNotFound ? q : [q substringFromIndex:r.location + 2]] = @[l, q];
                    } else { src_failed++; RN_LOG("shaders: %s: %.800s\n", f.UTF8String, e.localizedDescription.UTF8String); }
                    if (--src_pending == 0) RN_LOG("shaders: Metal source compiled (%.1f s, %d files failed)\n", (rn_now() - t0) / 1e9, src_failed);
                    pthread_cond_broadcast(&src_cv);
                    pthread_mutex_unlock(&src_mu);
                }];
            }
        }
        snprintf(p, sizeof p, "%s/manifest.txt", dir);
        FILE *f = fopen(p, "r");
        if (!f) { RN_LOG("shaders: no manifest.txt\n"); return; }
        char line[256]; uint32_t cap = 0;
        while (fgets(line, sizeof line, f)) {
            char k; unsigned long long h; char rest[200] = "";
            if (sscanf(line, "%c %llx %199[^\n]", &k, &h, rest) < 2) continue;
            RnShaderInfo *s = NULL;
            if (k == 'R')   // the ray tracing lines come last: they belong to the shader's existing entry
                for (uint32_t i = 0; i < ninfo && !s; i++) if (infos[i].hash == h) s = &infos[i];
            if (!s) s = info_add(h, &cap);
            manifest_line(s, k, rest);
        }
        fclose(f);
        qsort(infos, ninfo, sizeof *infos, by_hash);
        RN_LOG("shaders: %u from %s\n", ninfo, dir);
    });
}
int rn_rt_modules(void) { load(); return rt_modules; }
// (the source build: waits for the files still compiling)
static id<MTLFunction> src_function(const char *name) {
    pthread_mutex_lock(&src_mu);
    while (src_pending) pthread_cond_wait(&src_cv, &src_mu);
    NSArray *e = src_fn[@(name)];
    pthread_mutex_unlock(&src_mu);
    return e ? [(id<MTLLibrary>)e[0] newFunctionWithName:e[1]] : nil;
}
// RT_RN_COMPILE_SHADERS (src/game.c, before the game starts): what macOS compiles for this app, done once at install,
// so that the first launch does not wait for it: the source build's shaders, and the ray tracing kernel (rn_rt.m's
// rt_main pipeline, the same descriptor: about a minute on an M5, and the game traces no rays until it is ready).
// macOS keeps the result per app location. 0: done, or nothing to do.
int rn_compile_shaders(void) {
    load();
    int failed = 0;
    if (src_fn) {
        pthread_mutex_lock(&src_mu);
        while (src_pending) pthread_cond_wait(&src_cv, &src_mu);
        int n = (int)src_fn.count;
        failed = src_failed || !n;
        pthread_mutex_unlock(&src_mu);
        RN_LOG("shaders: %d functions ready\n", n);
    }
    // (one pipeline for each raygen, as rn_rt.m's rt_kernels_start makes them)
    for (uint32_t i = 0; rt_modules && i < ninfo; i++) {
        if (!infos[i].rt_index || !infos[i].rt_raygen) continue;
        id<MTLFunction> main = (__bridge_transfer id<MTLFunction>)rn_library_function_int("rt_main", 65000, (int)infos[i].rt_index - 1);
        if (!main) { failed = 1; continue; }
        MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = main;
        uint64_t t0 = rn_now();
        NSError *e = nil;
        id<MTLComputePipelineState> pso = [main.device newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone
                                                                                 reflection:nil error:&e];
        if (pso) RN_LOG("shaders: ray tracing kernel %u compiled (%.1f s)\n", infos[i].rt_index - 1, (rn_now() - t0) / 1e9);
        else { RN_LOG("shaders: ray tracing kernel %u failed: %s\n", infos[i].rt_index - 1, e.localizedDescription.UTF8String); failed = 1; }
    }
    return failed;
}
void *rn_library_function(const char *name) {
    load();
    id<MTLFunction> f = src_fn ? src_function(name) : library ? [library newFunctionWithName:@(name)] : nil;
    return f ? (__bridge_retained void *)f : NULL;
}
// the function with its int function constant [[function_constant(index)]] set
void *rn_library_function_int(const char *name, uint32_t index, int value) {
    load();
    MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
    [v setConstantValue:&value type:MTLDataTypeInt atIndex:index];
    id<MTLLibrary> l = library; NSString *q = @(name);
    if (src_fn) {
        pthread_mutex_lock(&src_mu);
        while (src_pending) pthread_cond_wait(&src_cv, &src_mu);
        NSArray *e = src_fn[q];
        pthread_mutex_unlock(&src_mu);
        l = e ? e[0] : nil; if (e) q = e[1];
    }
    NSError *err = nil;
    id<MTLFunction> f = [l newFunctionWithName:q constantValues:v error:&err];
    if (l && !f) RN_LOG("shaders: %s with constant %d: %s\n", name, value, err.localizedDescription.UTF8String);
    return f ? (__bridge_retained void *)f : NULL;
}
// ---------------- shaders the library does not have ----------------
// The install collects the engine's shaders by starting it once (the capture run), and the engine creates a few only
// later (the tone map table's compute shader, on entering a level). One of those is converted when the engine creates
// it: tools/shaders.py --one (the app carries the tools and SPIRV-Cross: Resources/shadertools; a build in the
// repository uses tools/), kept in ~/Library/Application Support/doom-the-dark-ages-recomp/shaders-late, compiled by macOS.
// A moment's wait the first time, nothing after.
static id<MTLFunction> minmax_specialized(id<MTLLibrary> lib, NSString *name, id<MTLFunction> f);   // (below)
typedef struct Late { struct Late *next; RnShaderInfo info; void *fn; } Late;
static Late *late;
static pthread_mutex_t late_mu = PTHREAD_MUTEX_INITIALIZER;
static Late *late_find(uint64_t hash) {
    pthread_mutex_lock(&late_mu);
    Late *l = late; while (l && l->info.hash != hash) l = l->next;
    pthread_mutex_unlock(&late_mu);
    return l;
}
extern char **environ;
void rn_shader_late(uint64_t hash, const void *spirv, size_t size, const char *name) {
    load();
    if (!ninfo || late_find(hash)) return;   // (no library at all: nothing to add to)
    RnShaderInfo key = {.hash = hash};
    if (bsearch(&key, infos, ninfo, sizeof *infos, by_hash)) return;
    static pthread_mutex_t one = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&one);
    if (late_find(hash)) { pthread_mutex_unlock(&one); return; }
    uint64_t t0 = rn_now();
    char dir[1024], spv[1100], msl[1100], man[1100];
    snprintf(dir, sizeof dir, "%s/Library/Application Support/doom-the-dark-ages-recomp", getenv("HOME") ? getenv("HOME") : "/tmp");
    mkdir(dir, 0755); strlcat(dir, "/shaders-late", sizeof dir); mkdir(dir, 0755);
    snprintf(spv, sizeof spv, "%s/%016llx.spv", dir, (unsigned long long)hash);
    snprintf(msl, sizeof msl, "%s/%016llx.metal", dir, (unsigned long long)hash);
    snprintf(man, sizeof man, "%s/%016llx.manifest", dir, (unsigned long long)hash);
    bool converted = false;
    if (access(man, R_OK) != 0 || access(msl, R_OK) != 0) {
        FILE *f = fopen(spv, "wb"); if (f) { fwrite(spirv, 1, size, f); fclose(f); }
        char exe[1024]; uint32_t n = sizeof exe; if (_NSGetExecutablePath(exe, &n) != 0) exe[0] = 0;
        char *slash = strrchr(exe, '/'); if (slash) *slash = 0;
        const char *tdirs[] = {"%s/../Resources/shadertools", "%s/../../../../tools", "%s/../tools"};
        char tool[1300] = "", xc[1300] = "";
        for (int i = 0; i < 3; i++) {
            char td[1200]; snprintf(td, sizeof td, tdirs[i], exe);
            snprintf(tool, sizeof tool, "%s/shaders.py", td);
            if (access(tool, R_OK) == 0) { snprintf(xc, sizeof xc, "%s/spirv-cross", td); if (access(xc, X_OK) != 0) xc[0] = 0; break; }
            tool[0] = 0;
        }
        if (tool[0]) {
            char *argv[10]; int na = 0;
            argv[na++] = "/usr/bin/python3"; argv[na++] = "-I"; argv[na++] = tool; argv[na++] = "--one"; argv[na++] = spv; argv[na++] = dir;
            if (xc[0]) { argv[na++] = "--spirv-cross"; argv[na++] = xc; }
            argv[na] = NULL;
            pid_t pid; int st = -1;
            if (posix_spawn(&pid, argv[0], NULL, NULL, argv, environ) == 0) { while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {} }
            converted = st == 0;
        }
        if (!converted) {
            RN_LOG("shaders: %016llx (%s) is not in the library and could not be converted (%s)\n", (unsigned long long)hash, name ? name : "",
                   tool[0] ? "the converter failed" : "no shader tools with this build");
            pthread_mutex_unlock(&one); return;
        }
    }
    Late *l = calloc(1, sizeof *l);
    l->info.hash = hash; l->info.push_index = -1;
    for (int i = 0; i < RN_SETS; i++) l->info.set_index[i] = -1;
    FILE *f = fopen(man, "r"); char line[256];
    while (f && fgets(line, sizeof line, f)) {
        char k; unsigned long long h; char rest[200] = "";
        if (sscanf(line, "%c %llx %199[^\n]", &k, &h, rest) >= 2 && h == hash && k != 'R') manifest_line(&l->info, k, rest);
    }
    if (f) fclose(f);
    @autoreleasepool {
        NSString *src = [NSString stringWithContentsOfFile:@(msl) encoding:NSUTF8StringEncoding error:nil];
        MTLCompileOptions *o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion3_1; o.mathMode = MTLMathModeSafe;
        NSError *e = nil;
        id<MTLLibrary> lib = src ? [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newLibraryWithSource:src options:o error:&e] : nil;
        char fnname[64]; snprintf(fnname, sizeof fnname, "n%016llx::s_%016llx", (unsigned long long)hash, (unsigned long long)hash);
        id<MTLFunction> fn = minmax_specialized(lib, @(fnname), [lib newFunctionWithName:@(fnname)]);
        if (!fn) {
            RN_LOG("shaders: %016llx (%s) converted but not compiled: %.600s\n", (unsigned long long)hash, name ? name : "", e.localizedDescription.UTF8String ?: "no such function");
            free(l->info.field); free(l); pthread_mutex_unlock(&one); return;
        }
        l->fn = (__bridge_retained void *)fn;
    }
    pthread_mutex_lock(&late_mu); l->next = late; late = l; pthread_mutex_unlock(&late_mu);
    RN_LOG("shaders: %016llx (%s) was not in the library: %s (%.2f s)\n", (unsigned long long)hash, name ? name : "",
           converted ? "converted and compiled" : "taken from shaders-late", (rn_now() - t0) / 1e9);
    pthread_mutex_unlock(&one);
}
RnShaderInfo *rn_shader_info(uint64_t hash) {
    load();
    RnShaderInfo key = {.hash = hash};
    RnShaderInfo *s = ninfo ? bsearch(&key, infos, ninfo, sizeof *infos, by_hash) : NULL;
    if (!s && late) { Late *l = late_find(hash); if (l) s = &l->info; }
    return s;
}
// ---------------- minimum / maximum samplers ----------------
// The engine's depth pyramids are built and read through samplers that return the minimum or maximum of the texels a
// linear filter blends (MTLSamplerDescriptor.reductionMode, rn_image.m). Measured: an M5 honours the setting, an M4
// ignores it and averages, with no error and nothing in the API that tells them apart. So the GPU is asked: a 2x2
// texture of 1, 2, 3, 4 sampled at its centre through a maximum sampler gives 4 where the setting works, 2.5 where it
// does not. Where it does not, the shaders that sample through such samplers (tools/minmax_samplers.txt, manifest
// line M) read and reduce the texels themselves: their function constant rn_minmax is set (tools/shaders.py).
// RT_RN_MINMAX=emulate or =hardware overrides the check (emulate on an M5 shows what an M3 or M4 draws).
bool rn_minmax_emulated(void) {
    static dispatch_once_t once; static bool emulate;
    dispatch_once(&once, ^{
        const char *env = getenv("RT_RN_MINMAX");
        if (env && (!strcmp(env, "emulate") || !strcmp(env, "hardware"))) {
            emulate = !strcmp(env, "emulate");
            RN_LOG("minmax samplers: %s (RT_RN_MINMAX)\n", emulate ? "reduced in the shaders" : "the GPU's");
            return;
        }
        float got = -1;
        if (@available(macOS 26.0, *)) {
            id<MTLDevice> d = rn_gpu.mtl ? RN_OBJ(id<MTLDevice>, rn_gpu.mtl) : MTLCreateSystemDefaultDevice();
            NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                "kernel void rn_minmax_probe(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *o [[buffer(0)]]) {\n"
                "  o[0] = t.sample(s, float2(0.5), level(0.0)).r;\n}\n";
            NSError *e = nil;
            id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e];
            id<MTLFunction> f = [lib newFunctionWithName:@"rn_minmax_probe"];
            id<MTLComputePipelineState> pso = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:2 height:2 mipmapped:YES];
            td.storageMode = MTLStorageModeShared;
            id<MTLTexture> t = [d newTextureWithDescriptor:td];
            float texels[4] = {1, 2, 3, 4};
            [t replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:texels bytesPerRow:8];
            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];   // as the engine's: linear, mip nearest, clamped
            sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear; sd.mipFilter = MTLSamplerMipFilterNearest;
            sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            sd.reductionMode = MTLSamplerReductionModeMaximum;
            id<MTLSamplerState> s = [d newSamplerStateWithDescriptor:sd];
            id<MTLBuffer> o = [d newBufferWithLength:16 options:MTLResourceStorageModeShared];
            id<MTLCommandQueue> q = [d newCommandQueue];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (pso && t && s && o && enc) {
                [enc setComputePipelineState:pso]; [enc setTexture:t atIndex:0]; [enc setSamplerState:s atIndex:0];
                [enc setBuffer:o offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusCompleted) got = *(float *)o.contents;
            } else [enc endEncoding];
        }
        emulate = got != 4.0f;
        RN_LOG("minmax samplers: a maximum sampler gave %.2f (4 expected): %s\n", got,
               emulate ? "the GPU ignores the reduction mode, the shaders reduce" : "the GPU's");
    });
    return emulate;
}
// a function that has rn_minmax, specialized: on where this GPU needs it, else the plain sample
// A function with function constants can only go into a pipeline specialized (newFunctionWithName:constantValues:),
// even with no values to give: SPIRV-Cross turns each SPIR-V specialization constant into [[function_constant(id)]]
// with id = its constant_id, defaulting when unset. Values come from the stage's VkSpecializationInfo (Indy's MOTOR
// uses them; id Tech 8 does not), and rn_minmax_in from rn_minmax_emulated (tools/shaders.py adds it).
static id<MTLFunction> specialized(id<MTLLibrary> lib, NSString *name, id<MTLFunction> f, const VkSpecializationInfo *spec) {
    if (!f || !f.functionConstantsDictionary.count) return f;
    MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
    for (MTLFunctionConstant *k in f.functionConstantsDictionary.allValues) {
        if ([k.name isEqualToString:@"rn_minmax_in"]) {
            bool on = rn_minmax_emulated();
            [v setConstantValue:&on type:MTLDataTypeBool withName:@"rn_minmax_in"];
            continue;
        }
        for (uint32_t i = 0; spec && i < spec->mapEntryCount; i++) {
            const VkSpecializationMapEntry *m = &spec->pMapEntries[i];
            if (m->constantID != k.index || m->offset + m->size > spec->dataSize) continue;
            const uint8_t *data = (const uint8_t *)spec->pData + m->offset;
            if (k.type == MTLDataTypeBool) {   // a VkBool32 in the data, a one-byte bool in Metal
                uint32_t word = 0;
                memcpy(&word, data, MIN(m->size, sizeof word));
                bool b = word != 0;
                [v setConstantValue:&b type:MTLDataTypeBool atIndex:k.index];
            } else {
                [v setConstantValue:data type:k.type atIndex:k.index];
            }
        }
    }
    NSError *e = nil;
    id<MTLFunction> g = [lib newFunctionWithName:name constantValues:v error:&e];
    if (!g) RN_LOG("specialize: %s: %s\n", name.UTF8String, e.localizedDescription.UTF8String);
    return g;
}
static id<MTLFunction> minmax_specialized(id<MTLLibrary> lib, NSString *name, id<MTLFunction> f) {
    return specialized(lib, name, f, NULL);
}

void *rn_shader_function_spec(uint64_t hash, const VkSpecializationInfo *spec) {
    load();
    char name[32]; snprintf(name, sizeof name, "s_%016llx", (unsigned long long)hash);
    if (late) { Late *l = late_find(hash); if (l) return (__bridge_retained void *)(__bridge id<MTLFunction>)l->fn; }
    if (src_fn) {
        pthread_mutex_lock(&src_mu);
        while (src_pending) pthread_cond_wait(&src_cv, &src_mu);
        NSArray *e = src_fn[@(name)];
        pthread_mutex_unlock(&src_mu);
        id<MTLFunction> f = e ? specialized(e[0], e[1], [(id<MTLLibrary>)e[0] newFunctionWithName:e[1]], spec) : nil;
        return f ? (__bridge_retained void *)f : NULL;
    }
    if (!library) return NULL;
    id<MTLFunction> f = specialized(library, @(name), [library newFunctionWithName:@(name)], spec);
    return f ? (__bridge_retained void *)f : NULL;
}
void *rn_shader_function(uint64_t hash) { return rn_shader_function_spec(hash, NULL); }

// ---------------- render pass cache entries: the target formats ----------------
// patched site in 141c36990 (rdi = the context): ctx+0x38c colors, +0x390[] formats, +0x384 depth format
uint64_t rn_pass_token(uint64_t ctx) {
    RnPassInfo *p = calloc(1, sizeof *p);
    p->ncolor = MIN(rd32(ctx + 0x38c), 8u);
    for (uint32_t i = 0; i < p->ncolor; i++) p->color[i] = rn_mtl_format((VkFormat)rd32(ctx + 0x390 + 4ull * i));
    p->depth = rn_mtl_format((VkFormat)rd32(ctx + 0x384));
    return RN_TOKEN(p);
}

// ---------------- pipelines ----------------
static MTLVertexFormat vertex_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R32_SFLOAT: return MTLVertexFormatFloat;
    case VK_FORMAT_R32G32_SFLOAT: return MTLVertexFormatFloat2;
    case VK_FORMAT_R32G32B32_SFLOAT: return MTLVertexFormatFloat3;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return MTLVertexFormatFloat4;
    case VK_FORMAT_R32_UINT: return MTLVertexFormatUInt;
    case VK_FORMAT_R32G32_UINT: return MTLVertexFormatUInt2;
    case VK_FORMAT_R32G32B32_UINT: return MTLVertexFormatUInt3;
    case VK_FORMAT_R32G32B32A32_UINT: return MTLVertexFormatUInt4;
    case VK_FORMAT_R32_SINT: return MTLVertexFormatInt;
    case VK_FORMAT_R16G16_SFLOAT: return MTLVertexFormatHalf2;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return MTLVertexFormatHalf4;
    case VK_FORMAT_R16G16_UNORM: return MTLVertexFormatUShort2Normalized;
    case VK_FORMAT_R16G16_SNORM: return MTLVertexFormatShort2Normalized;
    case VK_FORMAT_R16G16B16A16_UNORM: return MTLVertexFormatUShort4Normalized;
    case VK_FORMAT_R16G16B16A16_SNORM: return MTLVertexFormatShort4Normalized;
    case VK_FORMAT_R16G16_UINT: return MTLVertexFormatUShort2;
    case VK_FORMAT_R16G16B16A16_UINT: return MTLVertexFormatUShort4;
    case VK_FORMAT_R16G16_SINT: return MTLVertexFormatShort2;
    case VK_FORMAT_R16G16B16A16_SINT: return MTLVertexFormatShort4;
    case VK_FORMAT_R8G8B8A8_UNORM: return MTLVertexFormatUChar4Normalized;
    case VK_FORMAT_R8G8B8A8_SNORM: return MTLVertexFormatChar4Normalized;
    case VK_FORMAT_R8G8B8A8_UINT: return MTLVertexFormatUChar4;
    case VK_FORMAT_R8G8B8A8_SINT: return MTLVertexFormatChar4;
    case VK_FORMAT_B8G8R8A8_UNORM: return MTLVertexFormatUChar4Normalized_BGRA;
    case VK_FORMAT_R8G8_UNORM: return MTLVertexFormatUChar2Normalized;
    case VK_FORMAT_R8G8_UINT: return MTLVertexFormatUChar2;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return MTLVertexFormatUInt1010102Normalized;
    case VK_FORMAT_A2B10G10R10_SNORM_PACK32: return MTLVertexFormatInt1010102Normalized;
    default: return MTLVertexFormatInvalid;
    }
}
static MTLBlendFactor blend_factor(VkBlendFactor f) {
    static const MTLBlendFactor t[] = {MTLBlendFactorZero, MTLBlendFactorOne, MTLBlendFactorSourceColor,
        MTLBlendFactorOneMinusSourceColor, MTLBlendFactorDestinationColor, MTLBlendFactorOneMinusDestinationColor,
        MTLBlendFactorSourceAlpha, MTLBlendFactorOneMinusSourceAlpha, MTLBlendFactorDestinationAlpha,
        MTLBlendFactorOneMinusDestinationAlpha, MTLBlendFactorBlendColor, MTLBlendFactorOneMinusBlendColor,
        MTLBlendFactorBlendAlpha, MTLBlendFactorOneMinusBlendAlpha, MTLBlendFactorSourceAlphaSaturated,
        MTLBlendFactorSource1Color, MTLBlendFactorOneMinusSource1Color, MTLBlendFactorSource1Alpha,
        MTLBlendFactorOneMinusSource1Alpha};
    return (unsigned)f < sizeof t / sizeof *t ? t[f] : MTLBlendFactorOne;
}
static MTLBlendOperation blend_op(VkBlendOp o) {
    static const MTLBlendOperation t[] = {MTLBlendOperationAdd, MTLBlendOperationSubtract,
        MTLBlendOperationReverseSubtract, MTLBlendOperationMin, MTLBlendOperationMax};
    return (unsigned)o < 5 ? t[o] : MTLBlendOperationAdd;
}
static MTLCompareFunction compare(VkCompareOp o) {
    static const MTLCompareFunction t[] = {MTLCompareFunctionNever, MTLCompareFunctionLess, MTLCompareFunctionEqual,
        MTLCompareFunctionLessEqual, MTLCompareFunctionGreater, MTLCompareFunctionNotEqual,
        MTLCompareFunctionGreaterEqual, MTLCompareFunctionAlways};
    return (unsigned)o < 8 ? t[o] : MTLCompareFunctionAlways;
}
static MTLStencilOperation stencil_op(VkStencilOp o) {
    static const MTLStencilOperation t[] = {MTLStencilOperationKeep, MTLStencilOperationZero,
        MTLStencilOperationReplace, MTLStencilOperationIncrementClamp, MTLStencilOperationDecrementClamp,
        MTLStencilOperationInvert, MTLStencilOperationIncrementWrap, MTLStencilOperationDecrementWrap};
    return (unsigned)o < 8 ? t[o] : MTLStencilOperationKeep;
}
static MTLStencilDescriptor *stencil(const VkStencilOpState *s) {
    MTLStencilDescriptor *d = [MTLStencilDescriptor new];
    d.stencilCompareFunction = compare(s->compareOp);
    d.stencilFailureOperation = stencil_op(s->failOp);
    d.depthFailureOperation = stencil_op(s->depthFailOp);
    d.depthStencilPassOperation = stencil_op(s->passOp);
    d.readMask = s->compareMask; d.writeMask = s->writeMask;
    return d;
}
static bool has_stencil(MTLPixelFormat f) { return f == MTLPixelFormatDepth32Float_Stencil8 || f == MTLPixelFormatStencil8; }
static bool is_depth(MTLPixelFormat f) {
    return f == MTLPixelFormatDepth32Float || f == MTLPixelFormatDepth16Unorm || f == MTLPixelFormatDepth32Float_Stencil8;
}

// tools/shaders.py gives every shader with an acceleration structure a 'c' field (the instances' custom indices)
uint32_t rn_pipeline_structures(const RnPipeline *p) {
    uint32_t stages = 0;
    for (int k = 0; k < RN_STAGES; k++) {
        const RnShaderInfo *si = p->stage[k];
        for (uint32_t f = 0; si && f < si->nfield; f++)
            if (si->field[f].kind == 'c') stages |= 1u << k;
        if (si && si->raw_writes) stages |= 1u << k;
    }
    return stages;
}

static RnPipeline *graphics(const VkGraphicsPipelineCreateInfo *ci) {
    id<MTLDevice> dev = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    RnPipeline *p = calloc(1, sizeof *p);
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    for (uint32_t i = 0; i < ci->stageCount; i++) {
        const VkPipelineShaderStageCreateInfo *st = &ci->pStages[i];
        RnShader *s = (RnShader *)(uintptr_t)st->module;
        if (!s) continue;
        int k = st->stage == VK_SHADER_STAGE_VERTEX_BIT ? RN_VERT : st->stage == VK_SHADER_STAGE_FRAGMENT_BIT ? RN_FRAG : -1;
        if (k < 0) { RN_LOG("pipeline: stage 0x%x not supported yet (%s)\n", st->stage, s->name); continue; }
        p->stage[k] = rn_shader_info(s->hash);
        id<MTLFunction> fn = (__bridge_transfer id<MTLFunction>)rn_shader_function_spec(s->hash, st->pSpecializationInfo);
        if (!fn || !p->stage[k]) {
            static int said; if (said++ < 20) RN_LOG("pipeline: shader %016llx (%s) not in the library: run with RT_RN_SHADER_DUMP=1, then make shaders\n", (unsigned long long)s->hash, s->name);
            free(p); return NULL;
        }
        if (k == RN_VERT) d.vertexFunction = fn; else d.fragmentFunction = fn;
        if (s->name[0]) strlcpy(p->name, s->name, sizeof p->name);
        else if (k == RN_FRAG || !p->name[0]) snprintf(p->name, sizeof p->name, "%c%016llx", k == RN_FRAG ? 'f' : 'v', (unsigned long long)s->hash);   // (Indy's: no names)
    }
    if (!d.vertexFunction) { free(p); return NULL; }
    p->structures = rn_pipeline_structures(p);
    // vertex input: binding b -> buffer index RN_VB_INDEX(b)
    const VkPipelineVertexInputStateCreateInfo *vi = ci->pVertexInputState;
    if (vi && vi->vertexAttributeDescriptionCount) {
        MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
        for (uint32_t i = 0; i < vi->vertexAttributeDescriptionCount; i++) {
            const VkVertexInputAttributeDescription *a = &vi->pVertexAttributeDescriptions[i];
            MTLVertexFormat f = vertex_format(a->format);
            if (f == MTLVertexFormatInvalid) { RN_LOG("pipeline: vertex format %d not mapped\n", a->format); continue; }
            vd.attributes[a->location].format = f;
            vd.attributes[a->location].offset = a->offset;
            vd.attributes[a->location].bufferIndex = RN_VB_INDEX(a->binding);
            if (a->binding < 32) p->vb_mask |= 1u << a->binding;
        }
        for (uint32_t i = 0; i < vi->vertexBindingDescriptionCount; i++) {
            const VkVertexInputBindingDescription *b = &vi->pVertexBindingDescriptions[i];
            MTLVertexBufferLayoutDescriptor *l = vd.layouts[RN_VB_INDEX(b->binding)];
            l.stride = b->stride ? b->stride : 4;
            l.stepFunction = b->stride == 0 ? MTLVertexStepFunctionConstant
                           : b->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE ? MTLVertexStepFunctionPerInstance : MTLVertexStepFunctionPerVertex;
            if (l.stepFunction == MTLVertexStepFunctionConstant) l.stepRate = 0;
            if (b->binding < 16 && l.stepFunction == MTLVertexStepFunctionPerVertex) p->vb_stride[b->binding] = b->stride;
        }
        d.vertexDescriptor = vd;
    }
    // targets
    // id Tech 8 uses dynamic rendering: the target formats come from VkPipelineRenderingCreateInfo (no render pass)
    RnPassInfo dyn = {0}, *pass = (RnPassInfo *)(uintptr_t)ci->renderPass;
    for (const VkBaseInStructure *n = ci->pNext; n; n = n->pNext) {
        if (n->sType != VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) continue;
        const VkPipelineRenderingCreateInfo *r = (const VkPipelineRenderingCreateInfo *)n;
        dyn.ncolor = MIN(r->colorAttachmentCount, 8u);
        for (uint32_t i = 0; i < dyn.ncolor; i++) dyn.color[i] = rn_mtl_format(r->pColorAttachmentFormats[i]);
        dyn.depth = rn_mtl_format(r->depthAttachmentFormat ? r->depthAttachmentFormat : r->stencilAttachmentFormat);
        pass = &dyn;
    }
    const VkPipelineColorBlendStateCreateInfo *cb = ci->pColorBlendState;
    if (pass) {
        for (uint32_t i = 0; i < pass->ncolor; i++) {
            MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[i];
            c.pixelFormat = (MTLPixelFormat)pass->color[i];
            if (cb && i < cb->attachmentCount) {
                const VkPipelineColorBlendAttachmentState *b = &cb->pAttachments[i];
                c.blendingEnabled = b->blendEnable;
                c.sourceRGBBlendFactor = blend_factor(b->srcColorBlendFactor);
                c.destinationRGBBlendFactor = blend_factor(b->dstColorBlendFactor);
                c.rgbBlendOperation = blend_op(b->colorBlendOp);
                c.sourceAlphaBlendFactor = blend_factor(b->srcAlphaBlendFactor);
                c.destinationAlphaBlendFactor = blend_factor(b->dstAlphaBlendFactor);
                c.alphaBlendOperation = blend_op(b->alphaBlendOp);
                VkBlendFactor fs[4] = {b->srcColorBlendFactor, b->dstColorBlendFactor, b->srcAlphaBlendFactor, b->dstAlphaBlendFactor};
                for (int k = 0; k < 4; k++) if (b->blendEnable && fs[k] >= VK_BLEND_FACTOR_CONSTANT_COLOR && fs[k] <= VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA) p->blend_const = true;
                c.writeMask = (b->colorWriteMask & 1 ? MTLColorWriteMaskRed : 0) | (b->colorWriteMask & 2 ? MTLColorWriteMaskGreen : 0) |
                              (b->colorWriteMask & 4 ? MTLColorWriteMaskBlue : 0) | (b->colorWriteMask & 8 ? MTLColorWriteMaskAlpha : 0);
            }
        }
        if (p->blend_const) {
            memcpy(p->blend, cb->blendConstants, sizeof p->blend);
            static int said; if (said++ < 8) RN_LOG("pipeline %s: constant blend %.3f %.3f %.3f %.3f\n", p->name, p->blend[0], p->blend[1], p->blend[2], p->blend[3]);
        }
        if (is_depth((MTLPixelFormat)pass->depth)) d.depthAttachmentPixelFormat = (MTLPixelFormat)pass->depth;
        if (has_stencil((MTLPixelFormat)pass->depth)) d.stencilAttachmentPixelFormat = (MTLPixelFormat)pass->depth;
    }
    const VkPipelineInputAssemblyStateCreateInfo *ia = ci->pInputAssemblyState;
    VkPrimitiveTopology topo = ia ? ia->topology : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p->prim = topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ? MTLPrimitiveTypePoint : topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ? MTLPrimitiveTypeLine
            : topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ? MTLPrimitiveTypeLineStrip : topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ? MTLPrimitiveTypeTriangleStrip
            : MTLPrimitiveTypeTriangle;
    d.inputPrimitiveTopology = p->prim == MTLPrimitiveTypePoint ? MTLPrimitiveTopologyClassPoint
                             : (p->prim == MTLPrimitiveTypeLine || p->prim == MTLPrimitiveTypeLineStrip) ? MTLPrimitiveTopologyClassLine
                             : MTLPrimitiveTopologyClassTriangle;
    const VkPipelineMultisampleStateCreateInfo *ms = ci->pMultisampleState;
    d.rasterSampleCount = ms && ms->rasterizationSamples ? ms->rasterizationSamples : 1;
    d.alphaToCoverageEnabled = ms && ms->alphaToCoverageEnable;
    {   // RT_RN_LOG_PIPE=substr: log the state of matching pipelines
        static const char *want; static int init; if (!init) { want = getenv("RT_RN_LOG_PIPE"); init = 1; }
        if (want && strstr(p->name, want)) {
            RN_LOG("pipe %s: pass %p ncolor %u depth %u\n", p->name, (void *)pass, pass ? pass->ncolor : 0, pass ? pass->depth : 0);
            for (uint32_t i = 0; cb && i < cb->attachmentCount; i++) { const VkPipelineColorBlendAttachmentState *b = &cb->pAttachments[i];
                RN_LOG("  rt%u blend %u src %d dst %d op %d | a src %d dst %d op %d mask %x\n", i, b->blendEnable, b->srcColorBlendFactor, b->dstColorBlendFactor,
                       b->colorBlendOp, b->srcAlphaBlendFactor, b->dstAlphaBlendFactor, b->alphaBlendOp, b->colorWriteMask); }
            for (uint32_t i = 0; vi && i < vi->vertexAttributeDescriptionCount; i++) { const VkVertexInputAttributeDescription *a = &vi->pVertexAttributeDescriptions[i];
                RN_LOG("  attr loc %u bind %u fmt %d off %u\n", a->location, a->binding, a->format, a->offset); }
            for (uint32_t i = 0; vi && i < vi->vertexBindingDescriptionCount; i++) { const VkVertexInputBindingDescription *b = &vi->pVertexBindingDescriptions[i];
                RN_LOG("  bind %u stride %u rate %d\n", b->binding, b->stride, b->inputRate); }
            const VkPipelineDepthStencilStateCreateInfo *ds = ci->pDepthStencilState;
            if (ds) RN_LOG("  depth test %u write %u op %d stencil %u\n", ds->depthTestEnable, ds->depthWriteEnable, ds->depthCompareOp, ds->stencilTestEnable);
            if (ms) RN_LOG("  samples %d a2c %u\n", ms->rasterizationSamples, ms->alphaToCoverageEnable);
        }
    }
    NSError *err = nil;
    uint64_t t0_rn_cost_pipe = rn_now();
    d.supportIndirectCommandBuffers = YES;   // (rn_draw.m: indirect count draws run from indirect command buffers)
    id<MTLRenderPipelineState> ps = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    rn_cost(RN_COST_PIPE, t0_rn_cost_pipe);
    if (!ps) {
        static int said; if (said++ < 20) RN_LOG("pipeline %s: %s\n", p->name, err.localizedDescription.UTF8String);
        free(p); return NULL;
    }
    p->mtl = RN_RETAIN(ps);
    // fixed state set per draw
    const VkPipelineRasterizationStateCreateInfo *rs = ci->pRasterizationState;
    if (rs) {
        p->cull = rs->cullMode == VK_CULL_MODE_FRONT_BIT ? MTLCullModeFront : rs->cullMode == VK_CULL_MODE_BACK_BIT ? MTLCullModeBack : MTLCullModeNone;
        p->ccw = rs->frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE;
        p->depth_bias = rs->depthBiasEnable;
        p->clip = !rs->depthClampEnable;
        p->fill_lines = rs->polygonMode == VK_POLYGON_MODE_LINE;
    }
    const VkPipelineDepthStencilStateCreateInfo *ds = ci->pDepthStencilState;
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    if (ds && pass && pass->depth) {
        if (ds->depthTestEnable) dd.depthCompareFunction = compare(ds->depthCompareOp);
        dd.depthWriteEnabled = ds->depthTestEnable && ds->depthWriteEnable;
        if (ds->stencilTestEnable && has_stencil((MTLPixelFormat)pass->depth)) {
            dd.frontFaceStencil = stencil(&ds->front);
            dd.backFaceStencil = stencil(&ds->back);
            p->dsd = RN_RETAIN(dd);
            p->dss_mask = calloc(256, sizeof *p->dss_mask);
        }
    }
    p->dss = RN_RETAIN([dev newDepthStencilStateWithDescriptor:dd]);
    return p;
}

// the pipeline's depth-stencil state with the engine's dynamic stencil compare / write mask (both faces)
void *rn_pipeline_dss(RnPipeline *p, uint32_t mask) {
    if (!p->dss_mask) return p->dss;
    mask &= 0xff;
    void *s = atomic_load_explicit(&p->dss_mask[mask], memory_order_acquire);
    if (s) return s;
    @autoreleasepool {
        MTLDepthStencilDescriptor *dd = [RN_OBJ(MTLDepthStencilDescriptor *, p->dsd) copy];
        MTLStencilDescriptor *f = [dd.frontFaceStencil copy], *b = [dd.backFaceStencil copy];
        f.readMask = f.writeMask = b.readMask = b.writeMask = mask;
        dd.frontFaceStencil = f; dd.backFaceStencil = b;
        void *made = RN_RETAIN([RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newDepthStencilStateWithDescriptor:dd]);
        void *expected = NULL;
        if (!atomic_compare_exchange_strong(&p->dss_mask[mask], &expected, made)) { RN_RELEASE(made); return expected; }
        return made;
    }
}

// patched vkCreateGraphicsPipelines site in 141c2f6f0: count create infos -> pipelines
void rn_pipeline_create(uint32_t count, uint64_t infos, uint64_t out) {
    @autoreleasepool {
        for (uint32_t i = 0; i < count; i++) {
            RnPipeline *p = graphics((const VkGraphicsPipelineCreateInfo *)PTR(infos) + i);
            wr64(out + 8ull * i, RN_TOKEN(p));
        }
    }
    static _Atomic uint64_t n;
    if (rn_trace && ++n % 100 == 0) RN_LOG("pipelines: %llu created\n", n);
}

// the background pipeline compiler's render pass (patched site in 141c2bf80): the formats from the description the
// engine built for it (attachments + its one subpass)
uint64_t rn_pass_token_desc(uint64_t desc) {
    const VkRenderPassCreateInfo *ci = PTR(desc);
    RnPassInfo *p = calloc(1, sizeof *p);
    if (ci->subpassCount) {
        const VkSubpassDescription *sp = &ci->pSubpasses[0];
        p->ncolor = MIN(sp->colorAttachmentCount, 8u);
        for (uint32_t i = 0; i < p->ncolor; i++) {
            uint32_t a = sp->pColorAttachments[i].attachment;
            p->color[i] = a < ci->attachmentCount ? rn_mtl_format(ci->pAttachments[a].format) : 0;
        }
        if (sp->pDepthStencilAttachment && sp->pDepthStencilAttachment->attachment < ci->attachmentCount)
            p->depth = rn_mtl_format(ci->pAttachments[sp->pDepthStencilAttachment->attachment].format);
    }
    return RN_TOKEN(p);
}

// patched vkCreateComputePipelines site in 141c2f610 (the program's compute stage, prog+0x2b50): description -> out
void rn_compute_create(uint64_t info, uint64_t out) {
    const VkComputePipelineCreateInfo *ci = PTR(info);
    RnShader *s = (RnShader *)(uintptr_t)ci->stage.module;
    RnPipeline *p = NULL;
    @autoreleasepool {
        RnShaderInfo *si = s ? rn_shader_info(s->hash) : NULL;
        id<MTLFunction> fn = si ? (__bridge_transfer id<MTLFunction>)rn_shader_function_spec(s->hash, ci->stage.pSpecializationInfo) : nil;
        if (!fn) {
            static int said; if (s && said++ < 20) RN_LOG("compute %016llx (%s) not in the library\n", (unsigned long long)s->hash, s->name);
        } else {
            NSError *err = nil;
            uint64_t t0_c = rn_now();
            id<MTLComputePipelineState> ps = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newComputePipelineStateWithFunction:fn error:&err];
            rn_cost(RN_COST_CPIPE, t0_c);
            if (!ps) { static int said; if (said++ < 20) RN_LOG("compute %s: %s\n", s->name, err.localizedDescription.UTF8String); }
            else {
                p = calloc(1, sizeof *p);
                p->compute = true; p->mtl = RN_RETAIN(ps); p->stage[RN_COMP] = si;
                p->structures = rn_pipeline_structures(p);
                if (s->name[0]) strlcpy(p->name, s->name, sizeof p->name);
                else snprintf(p->name, sizeof p->name, "c%016llx", (unsigned long long)s->hash);
                uint64_t want = (uint64_t)MAX(si->wg[0], 1u) * MAX(si->wg[1], 1u) * MAX(si->wg[2], 1u);
                static _Atomic int said;
                if (want > ps.maxTotalThreadsPerThreadgroup && said++ < 40)
                    RN_LOG("compute %s: %llu threads a group (%ux%ux%u), the pipeline takes at most %lu (threadgroup memory %lu bytes)\n", p->name,
                           (unsigned long long)want, si->wg[0], si->wg[1], si->wg[2], (unsigned long)ps.maxTotalThreadsPerThreadgroup, (unsigned long)ps.staticThreadgroupMemoryLength);
            }
        }
    }
    wr64(out, RN_TOKEN(p));
}

// Dark Ages' vkCreateComputePipelines site (F_140b6c230, always one create info)
void rn_compute_create_n(uint32_t count, uint64_t infos, uint64_t out) {
    for (uint32_t i = 0; i < count; i++) rn_compute_create(infos + sizeof(VkComputePipelineCreateInfo) * i, out + 8ull * i);
}
