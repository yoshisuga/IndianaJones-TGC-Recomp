// Debugging: where a NaN or an infinity first shows up in a frame (Metal 4). touch
// ~/Library/Caches/IndianaJonesTGC-recomp/nan-now, or RT_RN_NAN_EVERY=seconds: in the next frame every compute
// dispatch's written float textures are counted on the GPU right after it (a barrier, a small kernel, a barrier), and
// a few frames later the log gets one "nan:" line for each image that held a NaN or an infinity (with the box they are
// in), in the order the dispatches were recorded, and a summary. The whole list goes to nan-<n>.txt in that folder.
// Nothing is copied: the counts go to one small shared buffer. Off unless triggered.
// The same frame's render passes are checked too, as each ends: their float color targets, named by the pass's first and
// last draw. Negative color (RGBA16F / RGBA32F images, which hold colors) is counted as well and reported with them.
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <stdatomic.h>
#include <pthread.h>
#include <sys/stat.h>
#include "rn_mtl.h"
#include "rn.h"
#include "rn_objects.h"
#include "rn_pipeline.h"

uint64_t rn_ring_gpu(uint32_t size, uint8_t **cpu);   // rn_draw.m

#define NAN_MAX 4096u
typedef struct { char name[96]; uint32_t w, h, fmt, field; void *cmd; } Entry;
static Entry entries[NAN_MAX];
static _Atomic uint32_t nentries;
static id<MTLBuffer> counts;   // per entry: NaN pixels, inf pixels, box x0 y0 x1 y1, pixels checked, (spare)
static id<MTLComputePipelineState> pso_;
static _Atomic int armed_frame, collect_frame, serial;
static int frame_now;

static id<MTLComputePipelineState> pso(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct T { texture2d<float, access::read> t; };\n"
            "kernel void rn_nan_count(device const T &a [[buffer(0)]], device atomic_uint *c [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
            "  if (p.x >= a.t.get_width() || p.y >= a.t.get_height()) return;\n"
            "  float4 v = a.t.read(p);\n"
            "  bool n = any(isnan(v)), i = any(isinf(v));\n"
            "  atomic_fetch_add_explicit(&c[6], 1u, memory_order_relaxed);\n"
            "  if (!n && !i && any(v.rgb < 0.0)) atomic_fetch_add_explicit(&c[7], 1u, memory_order_relaxed);\n"
            "  if (!n && !i) return;\n"
            "  atomic_fetch_add_explicit(&c[n ? 0 : 1], 1u, memory_order_relaxed);\n"
            "  atomic_fetch_min_explicit(&c[2], p.x, memory_order_relaxed); atomic_fetch_min_explicit(&c[3], p.y, memory_order_relaxed);\n"
            "  atomic_fetch_max_explicit(&c[4], p.x, memory_order_relaxed); atomic_fetch_max_explicit(&c[5], p.y, memory_order_relaxed);\n"
            "}\n";
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;   // (isnan and isinf must stay)
        NSError *e = nil;
        id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:o error:&e];
        id<MTLFunction> f = [lib newFunctionWithName:@"rn_nan_count"];
        if (f) pso_ = [d newComputePipelineStateWithFunction:f error:&e];
        counts = [d newBufferWithLength:NAN_MAX * 32 options:MTLResourceStorageModeShared];
        if (counts) { rn_resident((__bridge void *)counts, true); rn_resident_commit(); }
        RN_LOG("nan: counter %s\n", pso_ && counts ? "ready" : e.localizedDescription.UTF8String);
    });
    return pso_;
}

static bool is_float(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatR16Float: case MTLPixelFormatRG16Float: case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatR32Float: case MTLPixelFormatRG32Float: case MTLPixelFormatRGBA32Float:
    case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGB9E5Float: return true;
    default: return false;
    }
}

bool rn_nan_on(void) { return armed_frame && frame_now == armed_frame; }

// ---- peek: RT_RN_PEEK=<parts of compute pipeline names, comma separated>; touch .../peek-now (names written into it
// replace those), or RT_RN_PEEK_EVERY=seconds. In the next frame, at the first dispatch of each matching pipeline, every 2D image it writes ('w') is copied
// just before it (kind 'b') and every image it reads or writes ('t', 'w') just after it, as float4 per pixel (longest
// side capped at 2048 by skipping pixels), into one shared buffer; a few frames later each goes to
// peek-<n>/<k>-<pipeline>-<b|t|w>-s<set>b<binding>-<w>x<h>-f<format>-step<s>.f32 in the cache folder, with an
// index.txt that also has each dispatch's thread group counts. tools/peek.py turns them into PNGs.
#define PEEK_MAX 128u
#define PEEK_NAMES 8
#define PEEK_BYTES (640ull << 20)
typedef struct { char kind; uint32_t set, binding, w, h, ow, oh, step, fmt; uint64_t off; char label[64]; int which; void *tex; } Peek;
// and who writes them: in the peeked frame and the next, every compute dispatch's written images and every draw's render
// targets (textures, parents of views), so writers.txt can name each peeked image's writers
#define WR_MAX 32768u
typedef struct { char name[88]; void *tex[10]; void *cmd; int frame; char kind; } Wr;
static Wr *wr;
static _Atomic uint32_t nwr;
static Peek peeks[PEEK_MAX];
static uint32_t npeeks, peek_matches[PEEK_NAMES], peek_grid[PEEK_NAMES][3];
static id<MTLBuffer> peek_buf;
static id<MTLComputePipelineState> peek_pso[3];   // float (sampled), depth, uint, int is read as uint bits
static int peek_armed, peek_collect, peek_serial, peek_nnames;
static _Thread_local int peek_active = -1;   // (encoders are recorded on several threads)
static bool peek_done[PEEK_NAMES];
static char peek_name[PEEK_NAMES][128], peek_names_env[512];
static uint64_t peek_used;

static bool peek_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct F { texture2d<float> t; uint step, ow, oh; };\n"
            "struct D { depth2d<float> t; uint step, ow, oh; };\n"
            "struct U { texture2d<uint, access::read> t; uint step, ow, oh; };\n"
            "constexpr sampler near(coord::normalized, filter::nearest, address::clamp_to_edge);\n"
            "kernel void peek_f(device const F &a [[buffer(0)]], device float4 *o [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
            "  if (p.x >= a.ow || p.y >= a.oh) return;\n"
            "  float2 uv = (float2(p * a.step) + 0.5) / float2(a.t.get_width(), a.t.get_height());\n"
            "  o[p.y * a.ow + p.x] = a.t.sample(near, uv, level(0)); }\n"
            "kernel void peek_d(device const D &a [[buffer(0)]], device float4 *o [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
            "  if (p.x >= a.ow || p.y >= a.oh) return;\n"
            "  float2 uv = (float2(p * a.step) + 0.5) / float2(a.t.get_width(), a.t.get_height());\n"
            "  o[p.y * a.ow + p.x] = float4(a.t.sample(near, uv, level(0)), 0, 0, 0); }\n"
            "kernel void peek_u(device const U &a [[buffer(0)]], device float4 *o [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
            "  if (p.x >= a.ow || p.y >= a.oh) return;\n"
            "  uint2 q = min(p * a.step, uint2(a.t.get_width() - 1, a.t.get_height() - 1));\n"
            "  o[p.y * a.ow + p.x] = as_type<float4>(a.t.read(q)); }\n";   // (the bits: peek.py reads them as uint)
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;
        NSError *e = nil;
        id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:o error:&e];
        const char *fn[3] = { "peek_f", "peek_d", "peek_u" };
        for (int i = 0; i < 3 && lib; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:@(fn[i])];
            if (f) peek_pso[i] = [d newComputePipelineStateWithFunction:f error:&e];
        }
        RN_LOG("peek: %s\n", peek_pso[0] && peek_pso[1] && peek_pso[2] ? "ready" : e.localizedDescription.UTF8String);
    });
    return peek_pso[0] && peek_pso[1] && peek_pso[2];
}

static int peek_class(MTLPixelFormat f) {   // 0 float/unorm (sampled), 1 depth, 2 integer, -1 skip
    switch (f) {
    case MTLPixelFormatDepth16Unorm: case MTLPixelFormatDepth32Float: case MTLPixelFormatDepth32Float_Stencil8: return 1;
    case MTLPixelFormatStencil8: case MTLPixelFormatX32_Stencil8: case MTLPixelFormatInvalid: return -1;
    case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
    case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
    case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint:
    case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA8Sint: case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRGBA16Sint:
    case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint: case MTLPixelFormatRGB10A2Uint: return 2;
    default: return 0;
    }
}

static void peek_images(RnCmd *cmd, void *enc, const RnShaderInfo *si, RnSet **sets, uint32_t nset, bool before, int which) {
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)enc;
    bool barred = false;
    for (int pass = 0; pass < (before ? 1 : 2); pass++) {   // the written images first (so the memory cap never drops them)
        for (uint32_t f = 0; f < si->nfield; f++) {
            const RnField *fl = &si->field[f];
            if (fl->kind != (pass ? 't' : 'w') || fl->count != 1) continue;   // (bindless arrays left out)
            RnSet *set = fl->set < nset ? sets[fl->set] : NULL;
            uint32_t s = set ? rn_slot_of(set->layout, fl->binding, 0, set->nslot) : UINT32_MAX;
            if (s == UINT32_MAX || s >= set->nslot) continue;
            RnImageView *v = set->slot[s].obj;
            if (!v || v->magic != RN_VIEW_MAGIC || !v->tex) continue;
            id<MTLTexture> __unsafe_unretained t = RN_OBJ(id<MTLTexture>, v->tex);
            char kind = before ? 'b' : pass ? 't' : 'w';
            int c = peek_class(t.pixelFormat);
            const char *why = NULL;
            if (t.textureType != MTLTextureType2D) why = "not 2D";
            else if (t.sampleCount > 1) why = "multisampled";
            else if (c < 0) why = "format";
            else if (!(t.usage & MTLTextureUsageShaderRead)) why = "not readable";
            uint32_t w = (uint32_t)t.width, h = (uint32_t)t.height, step = 1;
            while (w / step > 2048 || h / step > 2048) step++;
            uint32_t ow = (w + step - 1) / step, oh = (h + step - 1) / step;
            uint64_t bytes = (uint64_t)ow * oh * 16;
            if (!why && peek_used + bytes > PEEK_BYTES) why = "memory cap";
            if (!why && npeeks >= PEEK_MAX) why = "count cap";
            if (why) { RN_LOG("peek: %s: skipped %c set %u binding %u (%ux%u type %u fmt %u): %s\n", peek_name[which], kind, fl->set, fl->binding,
                              w, h, (unsigned)t.textureType, (unsigned)t.pixelFormat, why); continue; }
            Peek *pk = &peeks[npeeks++];
            *pk = (Peek){ kind, fl->set, fl->binding, w, h, ow, oh, step, (uint32_t)t.pixelFormat, peek_used, "", which, (__bridge void *)(t.parentTexture ?: t) };
            if (t.label) snprintf(pk->label, sizeof pk->label, "%s", t.label.UTF8String);
            peek_used += (bytes + 255) & ~255ull;
            uint8_t *cpu; uint64_t arg = rn_ring_gpu(24, &cpu);
            MTLResourceID rid = t.gpuResourceID; uint32_t par[3] = { step, ow, oh };
            memcpy(cpu, &rid, 8); memcpy(cpu + 8, par, 12);
            if (!barred) { rn_enc_barrier(enc, RN_ENC_COMPUTE); barred = true; }
            [e setComputePipelineState:peek_pso[c]];
            rn_bind_address(enc, cmd->at, RN_COMP, arg, 0);
            rn_bind_address(enc, cmd->at, RN_COMP, peek_buf.gpuAddress + pk->off, 1);
            [e dispatchThreads:MTLSizeMake(ow, oh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
    }
    if (barred) rn_enc_barrier(enc, RN_ENC_COMPUTE);
}

// before a compute dispatch (rn_draw.m rn_dispatch), with its thread group counts (0: indirect). The caller sets the
// pipeline again afterwards (the copies replace it).
static bool wr_on(void) { return wr && peek_armed && (frame_now == peek_armed || frame_now == peek_armed + 1); }
static Wr *wr_add(const char *name, void *cmd, char kind) {
    uint32_t i = atomic_fetch_add(&nwr, 1);
    if (i >= WR_MAX) return NULL;
    Wr *w = &wr[i];
    memset(w, 0, sizeof *w);
    snprintf(w->name, sizeof w->name, "%s", name ? name : "?");
    w->cmd = cmd; w->frame = frame_now; w->kind = kind;
    return w;
}

// after a draw (rn_draw.m): its render targets
static _Thread_local char pass_first[96], pass_last[96];
static _Thread_local uint32_t pass_draws;
void rn_nan_draw(RnCmd *cmd, const char *name) {
    if (rn_nan_on() && name) {
        if (!pass_draws++) snprintf(pass_first, sizeof pass_first, "%s", name);
        snprintf(pass_last, sizeof pass_last, "%s", name);
    }
    if (!wr_on()) return;
    Wr *w = wr_add(name, cmd, 'r');
    if (w) memcpy(w->tex, cmd->rt_att, sizeof w->tex);
}

bool rn_nan_before_dispatch(RnCmd *cmd, void *enc, const char *name, const RnShaderInfo *si, RnSet **sets, uint32_t nset,
                            uint32_t gx, uint32_t gy, uint32_t gz) {
    peek_active = -1;
    if (wr_on()) {
        Wr *w = wr_add(name, cmd, 'c');
        for (uint32_t f = 0, k = 0; w && f < si->nfield && k < 10; f++) {
            const RnField *fl = &si->field[f];
            if (fl->kind != 'w') continue;
            RnSet *set = fl->set < nset ? sets[fl->set] : NULL;
            uint32_t s = set ? rn_slot_of(set->layout, fl->binding, 0, set->nslot) : UINT32_MAX;
            if (s == UINT32_MAX || s >= set->nslot) continue;
            RnImageView *v = set->slot[s].obj;
            if (!v || v->magic != RN_VIEW_MAGIC || !v->tex) continue;
            id<MTLTexture> __unsafe_unretained t = RN_OBJ(id<MTLTexture>, v->tex);
            w->tex[k++] = (__bridge void *)(t.parentTexture ?: t);
        }
    }
    if (!peek_nnames || !peek_armed || frame_now != peek_armed || !name) return false;
    for (int i = 0; i < peek_nnames; i++) {
        if (!strstr(name, peek_name[i])) continue;
        peek_matches[i]++;
        if (peek_done[i]) return false;
        peek_done[i] = true;
        peek_grid[i][0] = gx; peek_grid[i][1] = gy; peek_grid[i][2] = gz;
        peek_active = i;
        uint32_t n0 = npeeks;
        peek_images(cmd, enc, si, sets, nset, true, i);
        return npeeks != n0;
    }
    return false;
}

static void peek_after(RnCmd *cmd, void *enc, const RnShaderInfo *si, RnSet **sets, uint32_t nset) {
    int i = peek_active;
    peek_active = -1;
    if (i >= 0) peek_images(cmd, enc, si, sets, nset, false, i);
}

static void peek_names(const char *list) {   // (only while nothing is armed: the recording threads read the names)
    snprintf(peek_names_env, sizeof peek_names_env, "%s", list);
    char tmp[512]; snprintf(tmp, sizeof tmp, "%s", list);
    peek_nnames = 0;
    for (char *save = NULL, *tok = strtok_r(tmp, ", \n", &save); tok && peek_nnames < PEEK_NAMES; tok = strtok_r(NULL, ", \n", &save))
        snprintf(peek_name[peek_nnames++], sizeof peek_name[0], "%s", tok);
}

static void peek_frame(int f) {
    static int every = -1; static uint64_t last;
    if (every < 0) {
        const char *n = getenv("RT_RN_PEEK");
        peek_names(n ? n : "");
        every = getenv("RT_RN_PEEK_EVERY") ? atoi(getenv("RT_RN_PEEK_EVERY")) : 0;
    }
    if (!peek_nnames) return;
    const char *home = getenv("HOME") ? getenv("HOME") : "/tmp";
    if (peek_collect && f >= peek_collect) {
        char dir[1024]; snprintf(dir, sizeof dir, "%s/Library/Caches/IndianaJonesTGC-recomp/peek-%d", home, ++peek_serial);
        mkdir(dir, 0755);
        char path[1200]; snprintf(path, sizeof path, "%s/index.txt", dir);
        FILE *ix = fopen(path, "w");
        for (int k = 0; ix && k < peek_nnames; k++)
            fprintf(ix, "# frame %d, pipeline matching \"%s\": %u dispatches of it, the first one peeked, groups %u x %u x %u\n", peek_armed,
                    peek_name[k], peek_matches[k], peek_grid[k][0], peek_grid[k][1], peek_grid[k][2]);
        for (uint32_t i = 0; i < npeeks; i++) {
            const Peek *pk = &peeks[i];
            snprintf(path, sizeof path, "%s/%02u-%s-%c-s%ub%u-%ux%u-f%u-step%u.f32", dir, i, peek_name[pk->which], pk->kind, pk->set, pk->binding, pk->w, pk->h, pk->fmt, pk->step);
            FILE *o = fopen(path, "wb");
            if (o) { fwrite(((const uint8_t *)rn_contents(peek_buf)) + pk->off, 16, (size_t)pk->ow * pk->oh, o); fclose(o); }
            if (ix) fprintf(ix, "%s %c set %u binding %u %ux%u fmt %u step %u out %ux%u class %d label %s\n", strrchr(path, '/') + 1, pk->kind, pk->set,
                            pk->binding, pk->w, pk->h, pk->fmt, pk->step, pk->ow, pk->oh, peek_class((MTLPixelFormat)pk->fmt), pk->label[0] ? pk->label : "-");
        }
        if (ix) fclose(ix);
        snprintf(path, sizeof path, "%s/writers.txt", dir);
        FILE *wf = fopen(path, "w");
        uint32_t nw = MIN(atomic_load(&nwr), WR_MAX);
        for (uint32_t i = 0; wf && i < npeeks; i++) {
            fprintf(wf, "%02u %s %c set %u binding %u %ux%u fmt %u (tex %p), written by:\n", i, peek_name[peeks[i].which], peeks[i].kind, peeks[i].set,
                    peeks[i].binding, peeks[i].w, peeks[i].h, peeks[i].fmt, peeks[i].tex);
            for (uint32_t j = 0; j < nw; j++) {
                bool hit = false;
                for (int k = 0; k < 10; k++) if (wr[j].tex[k] && wr[j].tex[k] == peeks[i].tex) hit = true;
                if (hit) fprintf(wf, "   #%u frame %d %s %s cmd %p\n", j, wr[j].frame, wr[j].kind == 'c' ? "dispatch" : "draw", wr[j].name, wr[j].cmd);
            }
        }
        if (wf) { fprintf(wf, "(%u dispatches and draws recorded%s)\n", nw, atomic_load(&nwr) > WR_MAX ? ", the list was full" : ""); fclose(wf); }
        RN_LOG("peek: frame %d: %u images (\"%s\") -> %s\n", peek_armed, npeeks, peek_names_env, dir);
        rn_resident((__bridge void *)peek_buf, false); rn_resident_commit();
        peek_buf = nil;
        peek_armed = peek_collect = 0;
    }
    if (peek_armed || peek_collect) return;
    bool go = false;
    if (f % 30 == 0) {
        char trig[1024]; snprintf(trig, sizeof trig, "%s/Library/Caches/IndianaJonesTGC-recomp/peek-now", home);
        FILE *tf = fopen(trig, "r");
        if (tf) {   // (names in it replace RT_RN_PEEK's)
            char list[512] = {0};
            size_t n = fread(list, 1, sizeof list - 1, tf);
            fclose(tf); unlink(trig); go = true;
            list[n] = 0;
            if (strspn(list, ", \n") < n) peek_names(list);
        }
    }
    if (every > 0) { uint64_t now = rn_now(); if (!last) last = now; if (now - last >= (uint64_t)every * 1000000000ull) { last = now; go = true; } }
    if (!go || !peek_init()) return;
    id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    peek_buf = [d newBufferWithLength:PEEK_BYTES options:MTLResourceStorageModeShared];
    if (!peek_buf) { RN_LOG("peek: no memory for the copies\n"); return; }
    rn_resident((__bridge void *)peek_buf, true); rn_resident_commit();
    if (!wr) wr = calloc(WR_MAX, sizeof *wr);
    atomic_store(&nwr, 0);
    npeeks = 0; peek_used = 0; memset(peek_matches, 0, sizeof peek_matches); memset(peek_done, 0, sizeof peek_done); peek_active = -1;
    peek_armed = f + 1; peek_collect = f + 6;
}

// after a compute dispatch (rn_draw.m rn_dispatch): count what it wrote
void rn_nan_after_dispatch(RnCmd *cmd, void *enc, const char *name, const RnShaderInfo *si, RnSet **sets, uint32_t nset) {
    if (peek_active >= 0) peek_after(cmd, enc, si, sets, nset);
    if (!rn_nan_on() || !pso()) return;
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)enc;
    bool barred = false;
    for (uint32_t f = 0; f < si->nfield; f++) {
        const RnField *fl = &si->field[f];
        if (fl->kind != 'w') continue;
        RnSet *set = fl->set < nset ? sets[fl->set] : NULL;
        uint32_t base = set ? rn_slot_of(set->layout, fl->binding, 0, set->nslot) : UINT32_MAX;
        if (base == UINT32_MAX) continue;
        uint32_t count = MIN(fl->count ? fl->count : set->nslot - base, 16u);
        for (uint32_t k = 0; k < count && base + k < set->nslot; k++) {
            RnImageView *v = set->slot[base + k].obj;
            if (!v || v->magic != RN_VIEW_MAGIC || !v->tex) continue;
            id<MTLTexture> __unsafe_unretained t = RN_OBJ(id<MTLTexture>, v->tex);
            if (t.textureType != MTLTextureType2D || t.sampleCount > 1 || !is_float(t.pixelFormat) || !(t.usage & MTLTextureUsageShaderRead)) continue;
            uint32_t i = atomic_fetch_add(&nentries, 1);
            if (i >= NAN_MAX) return;
            Entry *en = &entries[i];
            snprintf(en->name, sizeof en->name, "%s", name);
            en->w = (uint32_t)t.width; en->h = (uint32_t)t.height; en->fmt = (uint32_t)t.pixelFormat; en->field = fl->binding; en->cmd = cmd;
            uint32_t *c = ((uint32_t *)rn_contents(counts)) + 8 * i;
            c[0] = c[1] = c[6] = c[7] = 0; c[2] = c[3] = UINT32_MAX; c[4] = c[5] = 0;
            uint8_t *cpu; uint64_t arg = rn_ring_gpu(8, &cpu);
            MTLResourceID rid = t.gpuResourceID; memcpy(cpu, &rid, 8);
            if (!barred) { rn_enc_barrier(enc, RN_ENC_COMPUTE); barred = true; }   // (after the dispatch's writes)
            [e setComputePipelineState:pso_];
            rn_bind_address(enc, cmd->at, RN_COMP, arg, 0);
            rn_bind_address(enc, cmd->at, RN_COMP, counts.gpuAddress + 32ull * i, 1);
            [e dispatchThreads:MTLSizeMake(t.width, t.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
    }
    if (barred) rn_enc_barrier(enc, RN_ENC_COMPUTE);   // (before anything after rewrites what was counted)
}

// The particles' brightness inputs (debugging the super shotgun blast): for the first uberparticles draws of a checked
// frame, the constant block's frame number and multipliers are logged as recorded (fields of uberparticles' set 0
// binding 0: _m56 at 740, _m104/_m105 at 932/936, _m112/_m113 at 964/968) and the exposure buffer (set 0 binding 13,
// read as exposure[frame % 3]) is copied on the GPU when the pass ends, and logged when the frame is collected.
#define PART_MAX 8
static struct { uint64_t src, sat; uint32_t frame, nsat; char name[64]; } part[PART_MAX];
// and the saturation of every particle record (set 0 binding 42: 284-byte records, the saturation a float at 140),
// counted on the GPU in bins: [0] < 0, [1] 0..1, [2] 1..2, [3] 2..4, [4] 4..8, [5] >= 8, [6] NaN, [7] the largest
static id<MTLBuffer> sat_out; static id<MTLComputePipelineState> sat_pso;
static _Atomic uint32_t npart;
static _Thread_local uint32_t part_pending[PART_MAX], npart_pending;
static id<MTLBuffer> part_out;
static id<MTLComputePipelineState> copy_pso(void) {
    static id<MTLComputePipelineState> p; static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil; id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLLibrary> lib = [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void rn_copy16(device const uint *a [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = a[i]; }\n"
            "kernel void rn_satstat(device const float *a [[buffer(0)]], device atomic_uint *o [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
            "  if (i >= n) return; float v = a[i * 71u + 35u];\n"
            "  uint b = isnan(v) ? 6u : v < 0.0f ? 0u : v < 1.0f ? 1u : v < 2.0f ? 2u : v < 4.0f ? 3u : v < 8.0f ? 4u : 5u;\n"
            "  atomic_fetch_add_explicit(&o[b], 1u, memory_order_relaxed);\n"
            "  if (v > 0.0f && !isinf(v)) atomic_fetch_max_explicit(&o[7], as_type<uint>(v), memory_order_relaxed);\n"
            "}\n" options:nil error:&e];
        id<MTLFunction> f = [lib newFunctionWithName:@"rn_copy16"];
        if (f) p = [d newComputePipelineStateWithFunction:f error:&e];
        id<MTLFunction> g = [lib newFunctionWithName:@"rn_satstat"];
        if (g) sat_pso = [d newComputePipelineStateWithFunction:g error:&e];
        sat_out = [d newBufferWithLength:PART_MAX * 32 options:MTLResourceStorageModeShared];
        if (sat_out) rn_resident((__bridge void *)sat_out, true);
        part_out = [d newBufferWithLength:PART_MAX * 64 options:MTLResourceStorageModeShared];
        if (part_out) { rn_resident((__bridge void *)part_out, true); rn_resident_commit(); }
        if (!p) RN_LOG("nan: particle copy: %s\n", e.localizedDescription.UTF8String);
    });
    return p;
}
void rn_nan_draw_sets(RnCmd *cmd, const char *name, RnSet **sets, uint32_t nset) {
    (void)cmd;
    if (!rn_nan_on() || !name || (strcmp(name, "uberparticles") && strncmp(name, "uberparticles$", 14)) || !nset || !sets[0] || atomic_load(&npart) >= PART_MAX) return;
    RnSet *set = sets[0];
    uint32_t s0 = rn_slot_of(set->layout, 0, 0, set->nslot), s13 = rn_slot_of(set->layout, 13, 0, set->nslot);
    if (s0 >= set->nslot) return;
    RnBuffer *ub = set->slot[s0].obj;
    if (!ub || !ub->mtl) return;
    id<MTLBuffer> __unsafe_unretained um = RN_OBJ(id<MTLBuffer>, ub->mtl);
    if (um.storageMode != MTLStorageModeShared) return;
    const uint8_t *k = ((const uint8_t *)rn_contents(um)) + ub->offset + set->slot[s0].offset;
    uint32_t frame; float m104, m105, m112, m113;
    memcpy(&frame, k + 740, 4); memcpy(&m104, k + 932, 4); memcpy(&m105, k + 936, 4); memcpy(&m112, k + 964, 4); memcpy(&m113, k + 968, 4);
    uint32_t i = atomic_fetch_add(&npart, 1);
    if (i >= PART_MAX) return;
    snprintf(part[i].name, sizeof part[i].name, "%s", name); part[i].frame = frame; part[i].src = 0;
    RnBuffer *eb = s13 < set->nslot ? set->slot[s13].obj : NULL;
    if (eb && eb->mtl) part[i].src = RN_OBJ(id<MTLBuffer>, eb->mtl).gpuAddress + eb->offset + set->slot[s13].offset;
    uint32_t s42 = rn_slot_of(set->layout, 42, 0, set->nslot);
    RnBuffer *pb = s42 < set->nslot ? set->slot[s42].obj : NULL;
    part[i].sat = 0; part[i].nsat = 0;
    if (pb && pb->mtl && copy_pso() && sat_pso && sat_out) {
        uint64_t range = set->slot[s42].range == VK_WHOLE_SIZE ? pb->size - set->slot[s42].offset : set->slot[s42].range;
        part[i].sat = RN_OBJ(id<MTLBuffer>, pb->mtl).gpuAddress + pb->offset + set->slot[s42].offset;
        part[i].nsat = (uint32_t)MIN(range / 284, 1u << 20);
        memset(((uint8_t *)rn_contents(sat_out)) + 32 * i, 0, 32);
    }
    if ((part[i].src || part[i].sat) && npart_pending < PART_MAX) part_pending[npart_pending++] = i;
    RN_LOG("nan: particle draw %u %s: frame %u (slot %u), m104 %g, m105 %g, m112 %g, m113 %g, exposure buffer %s\n", i, name, frame, frame % 3,
           m104, m105, m112, m113, part[i].src ? "copied at the pass end" : "not bound");
}
static void part_copy(RnCmd *cmd, void *enc) {
    for (uint32_t j = 0; j < npart_pending; j++) {
        uint32_t i = part_pending[j];
        if (part[i].src) {
            [(__bridge id<MTL4ComputeCommandEncoder>)enc setComputePipelineState:copy_pso()];
            rn_bind_address(enc, cmd->at, RN_COMP, part[i].src, 0);
            rn_bind_address(enc, cmd->at, RN_COMP, part_out.gpuAddress + 64ull * i, 1);
            [(__bridge id<MTL4ComputeCommandEncoder>)enc dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        }
        if (part[i].sat && part[i].nsat) {
            uint8_t *cpu; uint64_t na = rn_ring_gpu(16, &cpu); memcpy(cpu, &part[i].nsat, 4);
            [(__bridge id<MTL4ComputeCommandEncoder>)enc setComputePipelineState:sat_pso];
            rn_bind_address(enc, cmd->at, RN_COMP, part[i].sat, 0);
            rn_bind_address(enc, cmd->at, RN_COMP, sat_out.gpuAddress + 32ull * i, 1);
            rn_bind_address(enc, cmd->at, RN_COMP, na, 2);
            [(__bridge id<MTL4ComputeCommandEncoder>)enc dispatchThreads:MTLSizeMake(part[i].nsat, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }
    npart_pending = 0;
}

// a render pass ended (rn_debug.m rn_enc_end): its float color targets, counted in a compute encoder of their own
static bool holds_color(uint32_t fmt) { return fmt == MTLPixelFormatRGBA16Float || fmt == MTLPixelFormatRGBA32Float; }
void rn_nan_pass_end(RnCmd *cmd) {
    uint32_t draws = pass_draws; pass_draws = 0;
    if (!rn_nan_on() || !draws || !cmd->mtl || !pso()) { npart_pending = 0; return; }
    void *enc = NULL;
    if (npart_pending && copy_pso()) {
        enc = rn_cb_encoder(cmd->mtl, RN_ENC_COMPUTE, nil, cmd->at);
        if (!enc) return;
        rn_order_begin(enc, RN_ENC_COMPUTE);
        [(__bridge id<MTL4ComputeCommandEncoder>)enc setComputePipelineState:copy_pso()];
        part_copy(cmd, enc);
        [(__bridge id<MTL4ComputeCommandEncoder>)enc setComputePipelineState:pso_];
    }
    for (int k = 0; k < 8; k++) {
        id<MTLTexture> __unsafe_unretained t = (__bridge id<MTLTexture>)cmd->dbg_tex[k];
        if (!t || t.textureType != MTLTextureType2D || t.sampleCount > 1 || !is_float(t.pixelFormat) || !(t.usage & MTLTextureUsageShaderRead)) continue;
        uint32_t i = atomic_fetch_add(&nentries, 1);
        if (i >= NAN_MAX) break;
        if (!enc) {
            enc = rn_cb_encoder(cmd->mtl, RN_ENC_COMPUTE, nil, cmd->at);
            if (!enc) return;
            rn_order_begin(enc, RN_ENC_COMPUTE);
            [(__bridge id<MTL4ComputeCommandEncoder>)enc setComputePipelineState:pso_];
        }
        Entry *en = &entries[i];
        snprintf(en->name, sizeof en->name, "pass %.40s .. %.40s (%u)", pass_first, pass_last, draws);
        en->w = (uint32_t)t.width; en->h = (uint32_t)t.height; en->fmt = (uint32_t)t.pixelFormat; en->field = 100 + k; en->cmd = cmd;
        uint32_t *c = ((uint32_t *)rn_contents(counts)) + 8 * i;
        c[0] = c[1] = c[6] = c[7] = 0; c[2] = c[3] = UINT32_MAX; c[4] = c[5] = 0;
        uint8_t *cpu; uint64_t arg = rn_ring_gpu(8, &cpu);
        MTLResourceID rid = t.gpuResourceID; memcpy(cpu, &rid, 8);
        rn_bind_address(enc, cmd->at, RN_COMP, arg, 0);
        rn_bind_address(enc, cmd->at, RN_COMP, counts.gpuAddress + 32ull * i, 1);
        [(__bridge id<MTL4ComputeCommandEncoder>)enc dispatchThreads:MTLSizeMake(t.width, t.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    if (enc) { rn_order_end(enc, RN_ENC_COMPUTE); [(__bridge_transfer id<MTL4ComputeCommandEncoder>)enc endEncoding]; }
}

// each presented frame (rn_debug.m)
void rn_nan_frame(int f) {
    frame_now = f;
    peek_frame(f);
    static int every = -1; static uint64_t last;
    if (every < 0) every = getenv("RT_RN_NAN_EVERY") ? atoi(getenv("RT_RN_NAN_EVERY")) : 0;
    if (collect_frame && f >= collect_frame) {
        uint32_t n = MIN(atomic_load(&nentries), NAN_MAX), bad = 0, first = UINT32_MAX, negs = 0, first_neg = UINT32_MAX;
        int s = ++serial;
        char path[1024]; snprintf(path, sizeof path, "%s/Library/Caches/IndianaJonesTGC-recomp/nan-%d.txt", getenv("HOME") ? getenv("HOME") : "/tmp", s);
        FILE *out = fopen(path, "w");
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t *c = ((const uint32_t *)rn_contents(counts)) + 8 * i;
            const Entry *en = &entries[i];
            if (out) fprintf(out, "%u %s binding %u %ux%u fmt %u cmd %p: %u NaN, %u inf, %u negative of %u, box %u,%u-%u,%u\n", i, en->name, en->field, en->w, en->h, en->fmt,
                             en->cmd, c[0], c[1], c[7], c[6], c[2], c[3], c[4], c[5]);
            if (c[7] && holds_color(en->fmt)) {
                if (first_neg == UINT32_MAX) first_neg = i;
                if (negs++ < 30) RN_LOG("nan: #%u %s binding %u %ux%u fmt %u: %u negative color pixels\n", i, en->name, en->field, en->w, en->h, en->fmt, c[7]);
            }
            if (!c[0] && !c[1]) continue;
            if (first == UINT32_MAX) first = i;
            if (bad++ < 60) RN_LOG("nan: #%u %s binding %u %ux%u fmt %u: %u NaN, %u inf, box %u,%u-%u,%u\n", i, en->name, en->field, en->w, en->h, en->fmt,
                                   c[0], c[1], c[2], c[3], c[4], c[5]);
        }
        if (out) fclose(out);
        for (uint32_t i = 0; i < MIN(atomic_load(&npart), PART_MAX); i++) {
            if (part[i].sat && sat_out) {
                const uint32_t *b = ((const uint32_t *)rn_contents(sat_out)) + 8 * i; float mx; memcpy(&mx, &b[7], 4);
                RN_LOG("nan: particle draw %u: saturation of %u records: <0 %u, 0-1 %u, 1-2 %u, 2-4 %u, 4-8 %u, >=8 %u, NaN %u, largest %g\n",
                       i, part[i].nsat, b[0], b[1], b[2], b[3], b[4], b[5], b[6], mx);
            }
            if (!part[i].src || !part_out) continue;
            const float *x = ((const float *)rn_contents(part_out)) + 16 * i;
            RN_LOG("nan: particle draw %u: exposure buffer %g %g %g %g | %g %g %g %g (frame %u reads slot %u)\n", i, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7],
                   part[i].frame, part[i].frame % 3);
        }
        atomic_store(&npart, 0);
        RN_LOG("nan: frame %d: %u images checked, %u with NaN or inf%s%s, %u color images with negatives%s%s (all: %s)\n", collect_frame - 5, n, bad,
               first != UINT32_MAX ? ", first in " : "", first != UINT32_MAX ? entries[first].name : "",
               negs, first_neg != UINT32_MAX ? ", first in " : "", first_neg != UINT32_MAX ? entries[first_neg].name : "", path);
        collect_frame = 0; armed_frame = 0;
    }
    if (armed_frame || collect_frame) return;
    bool go = false;
    if (f % 30 == 0) {
        static char trig[1024];
        if (!trig[0]) snprintf(trig, sizeof trig, "%s/Library/Caches/IndianaJonesTGC-recomp/nan-now", getenv("HOME") ? getenv("HOME") : "/tmp");
        if (access(trig, F_OK) == 0) { unlink(trig); go = true; }
    }
    if (every > 0) { uint64_t now = rn_now(); if (!last) last = now; if (now - last >= (uint64_t)every * 1000000000ull) { last = now; go = true; } }
    if (!go || !pso()) return;
    atomic_store(&nentries, 0);
    armed_frame = f + 1; collect_frame = f + 6;
}
