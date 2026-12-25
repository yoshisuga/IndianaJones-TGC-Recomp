// The size check of indirect dispatches. Their group counts are written by the GPU (tile classification -> deferred
// lighting, particles, ...): a garbage count asks for billions of threadgroups, the firmware cannot stop them ("CDM
// Kill timeout") and resets the GPU, taking WindowServer with it. So a kernel copies the counts into the argument ring
// first, zeroed when they are absurd (a dimension over 65535, or over 2^22 groups), and the dispatch reads the copy.
//
// The copy needs a barrier before the dispatch that reads it, and the GPU runs dry at each one: with a check for every
// dispatch that was some 650 barriers a frame. Counts are therefore checked in groups. Between two of the engine's
// barriers no count can change (Vulkan wants a barrier between a write and the dispatch that reads it, and all the
// engine's barriers come through rn_cmd_barrier), so the first dispatch after a barrier checks every count that the
// dispatches after it read the last time, and one barrier serves them all. Which those are is remembered by the buffer
// and the first count's offset. A count that was not expected gets its own check, and is expected from then on:
// nothing is dispatched unchecked.
//
// RT_RN_NO_GROUP_CLAMP=1 turns the check off; RT_RN_CLAMP_EACH=1 checks each dispatch by itself, as before;
// RT_RN_CLAMP_CHECK=1 compares each count taken from a group with the engine's own right before its dispatch, and
// logs how many differ (there should be none).
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <os/lock.h>
#include "rn_mtl.h"
#include "rn.h"
#include "rn_objects.h"
#include "rn_pipeline.h"

uint64_t rn_ring_gpu(uint32_t size, uint8_t **cpu);   // rn_draw.m
void rn_bind_address(void *enc, void **at, int stage, uint64_t address, uint32_t index);   // rn_mtl.m

#define GROUP_MAX 512u    // counts in one group
#define GROUPS 4u         // groups (buffers) open at once in a command buffer
#define KNOWN 512u        // remembered groups
#define KEEP_USES 240u    // a count not read for this many uses of its group is dropped from it

// the counts checked since the last barrier, of one buffer
typedef struct Group {
    RnBuffer *buf;
    uint64_t first;             // the offset the group is remembered by
    uint32_t n, next;           // next: where the next dispatch's count is expected
    uint32_t off[GROUP_MAX];
    uint64_t at[GROUP_MAX];     // the checked copy's GPU address
    bool used[GROUP_MAX];
} Group;
typedef struct RnClamp { uint32_t n; Group group[GROUPS]; } RnClamp;

// what a group held the last times
typedef struct Known {
    RnBuffer *buf;
    uint64_t first;
    uint32_t uses, n;
    uint64_t last;              // for eviction
    uint32_t off[GROUP_MAX], seen[GROUP_MAX];
} Known;
static Known *known[KNOWN];
static uint64_t known_clock;
static os_unfair_lock known_mu = OS_UNFAIR_LOCK_INIT;

static _Atomic uint64_t n_group, n_alone, n_hit, n_checked;
static id<MTLBuffer> differ;    // RT_RN_CLAMP_CHECK: how many counts differed

static id<MTLComputePipelineState> pso_of(int which) {   // 0 the check, 1 the comparison
    static id<MTLComputePipelineState> pso[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        if (getenv("RT_RN_NO_GROUP_CLAMP")) return;
        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "static uint3 checked(device const uint *s) {\n"
            "  uint3 g = uint3(s[0], s[1], s[2]);\n"
            "  bool bad = any(g > 65535u) || ulong(g.x) * ulong(g.y) * ulong(g.z) > (1ul << 22);\n"
            "  return bad ? uint3(0) : g;\n"
            "}\n"
            "kernel void rn_clamp_groups(device const uint *src [[buffer(0)]], device const uint *off [[buffer(1)]],\n"
            "                            device uint4 *dst [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
            "  dst[i] = uint4(checked(src + off[i] / 4), 0);\n"
            "}\n"
            "kernel void rn_clamp_differ(device const uint *src [[buffer(0)]], device const uint4 *copy [[buffer(1)]],\n"
            "                            device atomic_uint *n [[buffer(2)]]) {\n"
            "  if (any(checked(src) != copy->xyz)) atomic_fetch_add_explicit(n, 1u, memory_order_relaxed);\n"
            "}\n";
        NSError *e = nil;
        id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e];
        NSString *names[2] = {@"rn_clamp_groups", @"rn_clamp_differ"};
        for (int i = 0; i < 2 && lib; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pso[i] = [d newComputePipelineStateWithFunction:f error:&e];
        }
        RN_LOG("indirect dispatch clamp: %s\n", pso[0] ? (getenv("RT_RN_CLAMP_EACH") ? "on, each by itself" : "on, in groups") : e.localizedDescription.UTF8String);
        if (pso[1] && getenv("RT_RN_CLAMP_CHECK")) {
            differ = [d newBufferWithLength:16 options:MTLResourceStorageModeShared];
            memset(rn_contents(differ), 0, 16);
            rn_resident((__bridge void *)differ, true);
            rn_resident_commit();
            RN_LOG("indirect dispatch clamp: comparing each grouped count (RT_RN_CLAMP_CHECK)\n");
        }
    });
    return pso[which];
}
static bool each_alone(void) {
    static int v = -1;
    if (v < 0) v = getenv("RT_RN_CLAMP_EACH") != NULL;
    return v;
}

static uint32_t known_slot(const RnBuffer *b, uint64_t first) {
    return (uint32_t)((((uintptr_t)b >> 4) ^ first) * 0x9E3779B97F4A7C15ull >> 40) % KNOWN;
}
// the remembered group (known_mu held); make: in the place of the one unused for longest when there is none
static Known *known_find(RnBuffer *b, uint64_t first, bool make) {
    uint32_t h = known_slot(b, first);
    uint32_t oldest = h;
    for (uint32_t i = 0; i < 8; i++) {
        uint32_t s = (h + i) % KNOWN;
        Known *k = known[s];
        if (k && k->buf == b && k->first == first) return k;
        if (!k) { if (known[oldest]) oldest = s; }
        else if (known[oldest] && k->last < known[oldest]->last) oldest = s;
    }
    if (!make) return NULL;
    Known *k = known[oldest];
    if (!k) k = known[oldest] = malloc(sizeof *k);
    k->buf = b;
    k->first = first;
    k->uses = k->n = 0;
    k->last = ++known_clock;
    return k;
}
// a group is over: what its dispatches read is what it will hold the next time
static void remember(const Group *g) {
    os_unfair_lock_lock(&known_mu);
    Known *k = known_find(g->buf, g->first, true);
    k->uses++;
    k->last = ++known_clock;
    for (uint32_t i = 0, at = 0; i < g->n; i++) {
        if (!g->used[i]) continue;
        uint32_t j = at;   // (mostly in the remembered order)
        while (j < k->n && k->off[j] != g->off[i]) j++;
        if (j == k->n) for (j = 0; j < k->n && k->off[j] != g->off[i];) j++;
        if (j == k->n) {
            if (k->n == GROUP_MAX) continue;
            k->off[k->n++] = g->off[i];
        }
        k->seen[j] = k->uses;
        at = j + 1;
    }
    uint32_t n = 0;
    for (uint32_t i = 0; i < k->n; i++) {
        if (k->uses - k->seen[i] > KEEP_USES) continue;
        k->off[n] = k->off[i];
        k->seen[n++] = k->seen[i];
    }
    k->n = n;
    os_unfair_lock_unlock(&known_mu);
}

// the engine's barrier, or a new compute encoder: counts may have been written, so nothing checked before holds
void rn_clamp_reset(RnCmd *cmd) {
    RnClamp *c = cmd->clamp;
    if (!c) return;
    for (uint32_t i = 0; i < c->n; i++) remember(&c->group[i]);
    c->n = 0;
}

static void check(id<MTL4ComputeCommandEncoder> e, RnCmd *cmd, uint64_t src, const uint32_t *off, uint32_t n, uint64_t *dst) {
    uint8_t *cpu;
    uint64_t list = rn_ring_gpu(4 * n, &cpu);
    memcpy(cpu, off, 4ull * n);
    *dst = rn_ring_gpu(16 * n, &cpu);
    [e setComputePipelineState:pso_of(0)];
    rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, src, 0);
    rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, list, 1);
    rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, *dst, 2);
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(n, 32u), 1, 1)];
    rn_count_site(2);
    rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);   // (the dispatches' argument reads wait for the copies)
    n_checked += n;
}
static void report(void) {
    static _Atomic uint64_t last;
    uint64_t now = rn_now(), was = last;
    if (now - was < 5000000000ull || !atomic_compare_exchange_strong(&last, &was, now)) return;
    static uint64_t p[4];
    uint64_t v[4] = {n_group, n_alone, n_hit, n_checked};
    char cmp[64] = "";
    if (differ) snprintf(cmp, sizeof cmp, "; %u counts differed so far", *((const uint32_t *)rn_contents(differ)));
    RN_LOG("indirect dispatch clamp: since the last line %llu groups, %llu checked alone, %llu served by a group, %llu counts checked%s\n",
           v[0] - p[0], v[1] - p[1], v[2] - p[2], v[3] - p[3], cmp);
    memcpy(p, v, sizeof p);
}

// The GPU address of the checked copy of the counts at off in b (0: no check, dispatch from the original). May encode
// the check into e, with its own pipeline and bindings: call it before the dispatch's are set.
uint64_t rn_clamp_groups(void *enc, RnCmd *cmd, RnBuffer *b, uint64_t off) {
    if (!pso_of(0)) return 0;
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)enc;
    uint64_t base = RN_OBJ(id<MTLBuffer>, b->mtl).gpuAddress + b->offset;
    uint64_t dst;
    report();
    if (each_alone() || off > UINT32_MAX || off % 4 || off + 12 > b->size) {
        uint32_t zero = 0;
        n_alone++;
        check(e, cmd, base + off, &zero, 1, &dst);
        return dst;
    }
    RnClamp *c = cmd->clamp;
    if (!c) {
        c = cmd->clamp = malloc(sizeof *c);
        c->n = 0;
    }
    Group *g = NULL;
    for (uint32_t i = 0; i < c->n && !g; i++) if (c->group[i].buf == b) g = &c->group[i];
    if (g) {
        uint32_t i = g->next;
        while (i < g->n && g->off[i] != off) i++;
        if (i >= g->n) for (i = 0; i < g->n && g->off[i] != off;) i++;
        if (i < g->n) {
            g->next = i + 1;
            g->used[i] = true;
            n_hit++;
            if (differ) {
                [e setComputePipelineState:pso_of(1)];
                rn_bind_address(enc, cmd->at, RN_COMP, base + off, 0);
                rn_bind_address(enc, cmd->at, RN_COMP, g->at[i], 1);
                rn_bind_address(enc, cmd->at, RN_COMP, differ.gpuAddress, 2);
                [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            return g->at[i];
        }
        uint32_t o = (uint32_t)off;   // not expected
        n_alone++;
        check(e, cmd, base, &o, 1, &dst);
        if (g->n < GROUP_MAX) {
            g->off[g->n] = o;
            g->at[g->n] = dst;
            g->used[g->n] = true;
            g->next = ++g->n;
        }
        return dst;
    }
    if (c->n == GROUPS) {   // (more buffers than that between two barriers: the first one's group makes room)
        remember(&c->group[0]);
        memmove(&c->group[0], &c->group[1], (GROUPS - 1) * sizeof(Group));
        c->n--;
    }
    g = &c->group[c->n++];
    g->buf = b;
    g->first = off;
    g->off[0] = (uint32_t)off;
    g->n = 1;
    os_unfair_lock_lock(&known_mu);
    const Known *k = known_find(b, off, false);
    for (uint32_t i = 0; k && i < k->n && g->n < GROUP_MAX; i++)   // (the size: a new buffer may have the address of an old one)
        if (k->off[i] != off && k->off[i] + 12ull <= b->size) g->off[g->n++] = k->off[i];
    os_unfair_lock_unlock(&known_mu);
    check(e, cmd, base, g->off, g->n, &dst);
    for (uint32_t i = 0; i < g->n; i++) g->at[i] = dst + 16ull * i;
    memset(g->used, 0, g->n);
    g->used[0] = true;
    g->next = 1;
    n_group++;
    return dst;
}
