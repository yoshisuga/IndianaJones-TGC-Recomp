// Ray tracing (VK_KHR_ray_tracing_pipeline / acceleration_structure) on Metal, enabled with RT_RN_RT=1 (rn_device.m
// advertises the extensions, tools/patches.txt opens the engine's gate at 141cc30e2).
//
//   buffer device addresses   a buffer's address is its MTLBuffer's gpuAddress (+ its offset in the shared allocation),
//                             so shaders that read through PhysicalStorageBuffer pointers read the real memory; every
//                             address handed out is registered so an address maps back to its MTLBuffer
//   acceleration structures   a Metal structure per address (Vulkan's are memory: see below). The engine's
//                             VkAccelerationStructureInstanceKHR records name a BLAS by its buffer address: a TLAS
//                             build converts the records on the GPU, addresses to resource ids, and builds from them
//   pipelines                 an RnRtPipeline: the stages' shaders and the groups. A group handle is {magic, pipeline,
//                             group index}: the trace kernel reads the shader binding table's records the engine
//                             writes and dispatches on the group index
//   deferred operations       everything completes at once (VK_SUCCESS, the engine's synchronous path)
#import <Metal/Metal.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/stat.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_pipeline.h"
#include "rn_mtl.h"
#include "rn_vk_indy.h"
#include <string.h>

#define RT_MAGIC 0x52545049u   // 'RTPI': group handle word 0
typedef struct RnRtPipeline RnRtPipeline;
static void rt_kernels_start(const RnRtPipeline *rp);

// ---------------- buffer device addresses ----------------
// A buffer's device address is its MTLBuffer's gpuAddress (+ the VkBuffer's offset in a shared allocation). Every
// MTLBuffer whose address was handed out is listed by its address range, so an address the engine passes back (build
// inputs, instance arrays) is found again. The list holds only live buffers: whoever releases an MTLBuffer forgets it
// first (rn_bda_forget: vkDestroyBuffer, vkFreeMemory), and since live buffers never share addresses, anything a new
// buffer's range overlaps is stale and dropped. (A stale entry is a dangling object: a build that resolved its
// vertices through one read another buffer's memory.)
typedef struct { uint64_t base, end; void *mtl; } Bda;   // mtl unretained
static Bda *bda; static uint32_t nbda, cbda;
static pthread_rwlock_t bda_mu = PTHREAD_RWLOCK_INITIALIZER;
static void bda_add(id<MTLBuffer> m) {
    uint64_t base = m.gpuAddress, end = base + m.length;
    pthread_rwlock_rdlock(&bda_mu);
    bool have = false;
    for (uint32_t i = 0; i < nbda && !have; i++) have = bda[i].mtl == (__bridge void *)m && bda[i].base == base && bda[i].end == end;
    pthread_rwlock_unlock(&bda_mu);
    if (have) return;
    pthread_rwlock_wrlock(&bda_mu);
    for (uint32_t i = 0; i < nbda;) if (bda[i].base < end && base < bda[i].end) bda[i] = bda[--nbda]; else i++;
    if (nbda == cbda) { cbda = cbda ? cbda * 2 : 256; bda = realloc(bda, cbda * sizeof *bda); }
    bda[nbda++] = (Bda){base, end, (__bridge void *)m};
    pthread_rwlock_unlock(&bda_mu);
}
void rn_bda_forget(void *mtl) {
    if (!mtl) return;
    pthread_rwlock_wrlock(&bda_mu);
    for (uint32_t i = 0; i < nbda;) if (bda[i].mtl == mtl) bda[i] = bda[--nbda]; else i++;
    pthread_rwlock_unlock(&bda_mu);
}
// the MTLBuffer holding device address a, and a's offset in it (nil if no live buffer handed out covers it)
static id<MTLBuffer> bda_find_(uint64_t a, uint64_t *off, int line) {
    id<MTLBuffer> r = nil;
    pthread_rwlock_rdlock(&bda_mu);
    for (uint32_t i = 0; i < nbda; i++) if (a >= bda[i].base && a < bda[i].end) {
        r = (__bridge id<MTLBuffer>)bda[i].mtl; *off = a - bda[i].base; break;
    }
    pthread_rwlock_unlock(&bda_mu);
    if (!r && a) { static int said; if (said++ < 20) RN_LOG("rt: device address 0x%llx is in no live buffer handed out (rn_rt.m:%d)\n", (unsigned long long)a, line); }
    return r;
}

#define bda_find(a, off) bda_find_((a), (off), __LINE__)
// rn_draw.m: is device address a inside a live buffer whose address was handed out? (*off, *len: where, how long)
bool rn_bda_live(uint64_t a, uint64_t *off, uint64_t *len) {
    bool r = false;
    pthread_rwlock_rdlock(&bda_mu);
    for (uint32_t i = 0; i < nbda && !r; i++) if (a >= bda[i].base && a < bda[i].end) { r = true; *off = a - bda[i].base; *len = bda[i].end - bda[i].base; }
    pthread_rwlock_unlock(&bda_mu);
    return r;
}
// debugging (rn_draw.m draw dumps): the CPU's view of device address a, if its buffer has one (*left: bytes to its end)
const void *rn_bda_peek(uint64_t a, uint64_t *left) {
    const void *r = NULL;
    pthread_rwlock_rdlock(&bda_mu);
    for (uint32_t i = 0; i < nbda && !r; i++) if (a >= bda[i].base && a < bda[i].end) {
        id<MTLBuffer> __unsafe_unretained m = (__bridge id<MTLBuffer>)bda[i].mtl;
        if (m.storageMode == MTLStorageModeShared) { r = ((const uint8_t *)rn_contents(m)) + (a - bda[i].base); *left = bda[i].end - a; }
    }
    pthread_rwlock_unlock(&bda_mu);
    return r;
}
// vkGetBufferDeviceAddress(KHR)(device, VkBufferDeviceAddressInfo*) -> VkDeviceAddress
static uint64_t buffer_address(const VkBufferDeviceAddressInfo *info) {
    RnBuffer *b = (RnBuffer *)(uintptr_t)info->buffer;
    if (b && b->fake) {   // (a sparse buffer put off until the engine binds into it)
        static _Atomic int said; if (said++ < 20) RN_LOG("device address: buffer %p (%llu bytes, usage 0x%x) gets a placeholder address\n", (void *)b, (unsigned long long)b->size, b->usage);
        return b->fake + b->offset;
    }
    if (!b || !b->mtl) {   // the engine would store 0 (+ offsets) in its tables, and a shader reading through that faults
        static _Atomic int said; if (said++ < 40) RN_LOG("device address: buffer %p (%llu bytes, usage 0x%x, sparse %d, memory %p) has no Metal buffer: address 0\n",
            (void *)b, b ? (unsigned long long)b->size : 0ull, b ? b->usage : 0, b ? b->sparse_binding : 0, b ? (void *)b->mem : NULL);
        return 0;
    }
    id<MTLBuffer> m = RN_OBJ(id<MTLBuffer>, b->mtl);
    bda_add(m);
    return m.gpuAddress + b->offset;
}
void I_vulkan_1_dll_vkGetBufferDeviceAddressKHR(CPU *c) { RET(buffer_address(PTR(A1))); }
void I_vulkan_1_dll_vkGetBufferDeviceAddress(CPU *c) { RET(buffer_address(PTR(A1))); }

// ---------------- deferred operations: all complete at once ----------------
void I_vulkan_1_dll_vkCreateDeferredOperationKHR(CPU *c) { *(uint64_t *)PTR(A2) = RN_TOKEN(calloc(1, 8)); RET(VK_SUCCESS); }
void I_vulkan_1_dll_vkDestroyDeferredOperationKHR(CPU *c) { free(PTR(A1)); }
void I_vulkan_1_dll_vkGetDeferredOperationMaxConcurrencyKHR(CPU *c) { RET(1); }
void I_vulkan_1_dll_vkGetDeferredOperationResultKHR(CPU *c) { RET(VK_SUCCESS); }
void I_vulkan_1_dll_vkDeferredOperationJoinKHR(CPU *c) { RET(VK_SUCCESS); }

// ---------------- ray tracing pipelines ----------------
typedef struct RnRtGroup { uint32_t type, general, closest, any, isect; } RnRtGroup;
struct RnRtPipeline {
    uint32_t magic;
    uint32_t nstage, ngroup;
    RnShader **shader; uint32_t *stage;   // per stage: the module, VkShaderStageFlagBits
    RnRtGroup *group;
    uint32_t max_recursion;
    void *layout;
};

// vkCreateRayTracingPipelinesKHR(device, deferredOp, cache, count, infos, alloc, pipelines)
RN_POOLED(I_vulkan_1_dll_vkCreateRayTracingPipelinesKHR) {
    { extern _Atomic int rn_capture_rt; rn_capture_rt = 1; }
    uint32_t n = (uint32_t)A3;
    const VkRayTracingPipelineCreateInfoKHR *ci = PTR(AN(4));
    uint64_t *out = PTR(AN(6));
    for (uint32_t i = 0; i < n; i++) {
        const VkRayTracingPipelineCreateInfoKHR *p = &ci[i];
        RnRtPipeline *rp = calloc(1, sizeof *rp);
        rp->magic = RT_MAGIC; rp->nstage = p->stageCount; rp->ngroup = p->groupCount;
        rp->max_recursion = p->maxPipelineRayRecursionDepth; rp->layout = (void *)(uintptr_t)p->layout;
        rp->shader = calloc(p->stageCount, sizeof *rp->shader); rp->stage = calloc(p->stageCount, sizeof *rp->stage);
        for (uint32_t s = 0; s < p->stageCount; s++) {
            rp->shader[s] = (RnShader *)(uintptr_t)p->pStages[s].module; rp->stage[s] = p->pStages[s].stage;
        }
        rp->group = calloc(p->groupCount, sizeof *rp->group);
        for (uint32_t g = 0; g < p->groupCount; g++) {
            const VkRayTracingShaderGroupCreateInfoKHR *G = &p->pGroups[g];
            rp->group[g] = (RnRtGroup){G->type, G->generalShader, G->closestHitShader, G->anyHitShader, G->intersectionShader};
        }
        if (p->pLibraryInfo && p->pLibraryInfo->libraryCount) RN_LOG("rt: pipeline libraries are not supported (%u)\n", p->pLibraryInfo->libraryCount);
        RN_LOG("rt: pipeline %p: %u stages, %u groups, recursion %u\n", (void *)rp, rp->nstage, rp->ngroup, rp->max_recursion);
        for (uint32_t g = 0; g < rp->ngroup; g++) {
            RnRtGroup *G = &rp->group[g];
            #define SH(i) ((i) < rp->nstage && rp->shader[i] ? (unsigned long long)rp->shader[i]->hash : 0ull)
            RN_LOG("rt:   group %u type %u: general %016llx closest %016llx any %016llx\n", g, G->type, SH(G->general), SH(G->closest), SH(G->any));
            #undef SH
        }
        out[i] = RN_TOKEN(rp);
        rt_kernels_start(rp);   // compiled meanwhile: ready by the first trace
    }
    RET(VK_SUCCESS);
}
// vkGetRayTracingShaderGroupHandlesKHR(device, pipeline, firstGroup, groupCount, dataSize, pData): 32 bytes a handle
void I_vulkan_1_dll_vkGetRayTracingShaderGroupHandlesKHR(CPU *c) {
    RnRtPipeline *rp = PTR(A1);
    uint32_t first = (uint32_t)A2, count = (uint32_t)A3;
    uint8_t *data = PTR(AN(5));
    for (uint32_t g = 0; g < count; g++) {
        uint32_t h[8] = {RT_MAGIC, first + g, (uint32_t)(uintptr_t)rp, (uint32_t)((uintptr_t)rp >> 32)};
        memcpy(data + 32 * g, h, 32);
    }
    RET(VK_SUCCESS);
}
void I_vulkan_1_dll_vkGetRayTracingCaptureReplayShaderGroupHandlesKHR(CPU *c) { I_vulkan_1_dll_vkGetRayTracingShaderGroupHandlesKHR(c); }

// ---------------- acceleration structures ----------------
// In Vulkan an acceleration structure is memory: a handle is a view of a range of a buffer, a build writes that range,
// and whatever was built there last is what any handle on it, any instance naming its address, and any descriptor
// holding one of its handles sees, in queue order. The engine leans on all of it: it makes a second handle over a live
// structure's memory, rebuilds through it and destroys either handle; it refits through one handle what it built
// through another; its TLAS instances name a BLAS by buffer address.
//
// So the Metal structure belongs to the address, not to the handle: an RtSlot per address, shared by every handle
// made there and gone with the last of them. Builds, refits, copies, the instances' references and descriptors all
// resolve handle -> slot -> the Metal structure last built at that address.
//
// The instances' references are resolved on the GPU (the instance buffers are not CPU readable) through a table
// {address, resource id}. It has to say what the queue has built when the TLAS build runs: a slot's structure is
// listed once the command buffer holding its build is committed, a TLAS's conversion reads the table as it is when
// its own command buffer is committed (the engine records a frame's command buffers before it submits them, in
// order), and it sees the builds encoded earlier in its own command buffer through a list of those.
typedef struct RtSlot {
    struct RtSlot *next;                    // the map's chain
    uint64_t va;                            // the address (0: a handle on no buffer, a slot of its own outside the map)
    uint32_t handles;
    void *mtl;                              // id<MTLAccelerationStructure>
    void *prev;                             // the structure the table still lists, until mtl's build is committed
    uint64_t listed;                        // the resource id the table has for va (0: none)
    bool built;                             // mtl holds a build (tracing an empty structure hangs the GPU)
    uint64_t shape;                         // what mtl was built from (rt_shape): a refit needs the same
    uint32_t nfull, since_full;             // full builds in its chain of updates, and refits since the last one
    uint64_t need;                          // the size the structure in mtl needs (what its build asked for)
    void *scratch; uint64_t scratch_size;   // id<MTLBuffer>, ours (the engine's scratch is not used)
    void *inst; uint32_t inst_cap;          // a TLAS's converted instance descriptors (id<MTLBuffer>), and after them the custom index table
    // With work beside builds (rn_debug.m) the conversion does not wait for builds, and the one before may still read
    // the descriptors: each build's go to the next of these. The table stays in inst: shaders read it, builds don't.
    struct { void *buf; uint32_t cap; uint64_t frame; } desc[8]; uint32_t desc_at;
    void *build_desc;                       // the buffer the next build reads (inst or one of desc)
    uint32_t gen;                           // counts the builds and copies into the slot (compaction: is it still that one?)
    bool upd;                               // built to be updated: never compacted
    uint8_t cstate;                         // compaction: 0 not looked at, 1 its size is being measured, 2 compacted, 3 left as is
} RtSlot;
typedef struct RnAccel { uint32_t type; uint64_t size, va; RtSlot *slot; } RnAccel;   // a VkAccelerationStructureKHR
typedef struct { uint64_t va, rid; } AsRef;                      // a table entry (the conversion kernel's)
typedef struct { void *cb; RtSlot *slot; uint64_t rid; } Pend;   // a build encoded in cb, not committed yet
typedef struct { void *cb; void *buf; uint32_t cap; } CbTab;     // cb's table buffer: {count, pad[3], AsRef[cap]}

#define NSLOT 4096
static pthread_mutex_t rt_mu = PTHREAD_MUTEX_INITIALIZER;   // the slots, the pending builds, the table buffers
static RtSlot *slot_map[NSLOT]; static uint32_t nslot, nlisted;
static Pend *pend; static uint32_t npend, cpend;
static CbTab *ctab; static uint32_t nctab, cctab;
static int64_t as_bytes, scratch_bytes;
static uint64_t builds, tlas_builds, refits, regrown;

static id<MTLDevice> dev(void) { return RN_OBJ(id<MTLDevice>, rn_gpu.mtl); }
static uint64_t rt_empty_rid;   // the empty structure instances of no structure get
static uint64_t rid_of(void *mtl) { return mtl ? RN_OBJ(id<MTLAccelerationStructure>, mtl).gpuResourceID._impl : 0; }
static uint32_t slot_hash(uint64_t va) { return (uint32_t)((va * 0x9E3779B97F4A7C15ull) >> 52) & (NSLOT - 1); }

// (rt_mu held) the slot at va, made if there is none
static RtSlot *slot_at(uint64_t va) {
    if (va) for (RtSlot *s = slot_map[slot_hash(va)]; s; s = s->next) if (s->va == va) return s;
    RtSlot *s = calloc(1, sizeof *s);
    s->va = va;
    if (va) { uint32_t h = slot_hash(va); s->next = slot_map[h]; slot_map[h] = s; }
    nslot++;
    return s;
}
// (rt_mu held) the slot's structure holds at least size bytes. A larger one replaces it: nothing built in it yet, and
// the one the table lists stays alive until the new one's build is committed. Work in flight may still use whatever
// goes (Metal 4 command buffers don't retain): out of residency and released later.
static bool slot_reserve(RtSlot *s, uint64_t size, bool fit) {
    if (!size) size = 256;
    uint64_t has = s->mtl ? RN_OBJ(id<MTLAccelerationStructure>, s->mtl).size : 0;
    // (fit: one much larger than asked for goes too. The engine builds its static meshes at a few addresses and copies
    // them out: what the largest build there left was the size of every copy, 13.5 MB for builds of 100 KB.)
    if (has >= size && !(fit && has > 2 * size && has - size > 262144)) return true;
    id<MTLAccelerationStructure> m = [dev() newAccelerationStructureWithSize:size];
    if (!m) return false;
    if (s->mtl) {
        regrown++;
        as_bytes -= (int64_t)RN_OBJ(id<MTLAccelerationStructure>, s->mtl).size;
        if (s->listed && s->listed == rid_of(s->mtl)) { if (s->prev) rn_defer_retire(s->prev); s->prev = s->mtl; }
        else rn_defer_retire(s->mtl);
    }
    s->mtl = RN_RETAIN(m); s->built = false; s->shape = 0;
    as_bytes += (int64_t)m.size;
    rn_resident(s->mtl, true);
    return true;
}
// (rt_mu held) the last handle on it is gone
static void slot_free(RtSlot *s) {
    for (uint32_t i = 0; i < npend;) if (pend[i].slot == s) pend[i] = pend[--npend]; else i++;
    if (s->va) for (RtSlot **p = &slot_map[slot_hash(s->va)]; *p; p = &(*p)->next) if (*p == s) { *p = s->next; break; }
    if (s->listed) nlisted--;
    if (s->mtl) { as_bytes -= (int64_t)RN_OBJ(id<MTLAccelerationStructure>, s->mtl).size; rn_defer_retire(s->mtl); }
    if (s->prev) rn_defer_retire(s->prev);
    if (s->scratch) { scratch_bytes -= (int64_t)s->scratch_size; rn_defer_retire(s->scratch); }
    if (s->inst) rn_defer_retire(s->inst);
    for (int i = 0; i < 8; i++) if (s->desc[i].buf) rn_defer_retire(s->desc[i].buf);
    nslot--;
    free(s);
}
// (rt_mu held) a build, refit or copy into the slot's structure was encoded in cb
static void slot_built(RtSlot *s, void *cb) {
    s->built = true;
    uint64_t rid = rid_of(s->mtl);
    if (!s->va || s->listed == rid) return;
    for (uint32_t i = 0; i < npend; i++) if (pend[i].slot == s && pend[i].cb == cb) { pend[i].rid = rid; return; }
    if (npend == cpend) { cpend = cpend ? cpend * 2 : 1024; pend = realloc(pend, cpend * sizeof *pend); }
    pend[npend++] = (Pend){cb, s, rid};
}
static int by_va(const void *a, const void *b) { uint64_t x = ((const AsRef *)a)->va, y = ((const AsRef *)b)->va; return x < y ? -1 : x > y; }
// rn_mtl.m: cb is committed (in queue order), or dropped. Its conversions' table is what was committed before it;
// then its own builds are listed.
static void rt_cb_hook(void *cb, bool committed) {
    pthread_mutex_lock(&rt_mu);
    for (uint32_t i = 0; i < nctab;) {
        if (ctab[i].cb != cb) { i++; continue; }
        if (committed) {
            uint8_t *p = rn_contents(RN_OBJ(id<MTLBuffer>, ctab[i].buf)); AsRef *r = (AsRef *)(p + 16); uint32_t n = 0;
            for (uint32_t h = 0; h < NSLOT; h++) for (RtSlot *s = slot_map[h]; s; s = s->next)
                if (s->listed && n < ctab[i].cap) r[n++] = (AsRef){s->va, s->listed};
            qsort(r, n, sizeof *r, by_va);
            *(uint32_t *)p = n;
        }
        rn_defer_retire(ctab[i].buf);
        ctab[i] = ctab[--nctab];
    }
    for (uint32_t i = 0; i < npend;) {
        if (pend[i].cb != cb) { i++; continue; }
        RtSlot *s = pend[i].slot;
        if (committed) {
            if (!s->listed) nlisted++;
            s->listed = pend[i].rid;
            if (s->prev && rid_of(s->prev) != s->listed) { rn_defer_retire(s->prev); s->prev = NULL; }
        }
        pend[i] = pend[--npend];
    }
    pthread_mutex_unlock(&rt_mu);
}
// the table buffer of cb's TLAS conversions (filled when cb is committed), and the builds encoded in cb so far
// (sorted by address; the caller frees them)
static id<MTLBuffer> cb_table(void *cb, AsRef **own, uint32_t *nown) {
    pthread_mutex_lock(&rt_mu);
    rn_cb_hook = rt_cb_hook;
    void *b = NULL;
    for (uint32_t i = 0; i < nctab; i++) if (ctab[i].cb == cb) b = ctab[i].buf;
    if (!b) {
        uint32_t cap = 2 * (nlisted + npend) + 4096;
        b = RN_RETAIN([dev() newBufferWithLength:16 + (NSUInteger)cap * sizeof(AsRef) options:MTLResourceStorageModeShared]);
        rn_resident(b, true);
        if (nctab == cctab) { cctab = cctab ? cctab * 2 : 16; ctab = realloc(ctab, cctab * sizeof *ctab); }
        ctab[nctab++] = (CbTab){cb, b, cap};
    }
    uint32_t n = 0; for (uint32_t i = 0; i < npend; i++) n += pend[i].cb == cb;
    AsRef *r = calloc(n ? n : 1, sizeof *r); uint32_t k = 0;
    for (uint32_t i = 0; i < npend; i++) if (pend[i].cb == cb) r[k++] = (AsRef){pend[i].slot->va, pend[i].rid};
    qsort(r, n, sizeof *r, by_va);
    *own = r; *nown = n;
    pthread_mutex_unlock(&rt_mu);
    return RN_OBJ(id<MTLBuffer>, b);
}

// vkCreateAccelerationStructureKHR(device, ci, alloc, *as)
RN_POOLED(I_vulkan_1_dll_vkCreateAccelerationStructureKHR) {
    const VkAccelerationStructureCreateInfoKHR *ci = PTR(A1);
    RnBuffer *b = (RnBuffer *)(uintptr_t)ci->buffer;
    RnAccel *a = calloc(1, sizeof *a);
    a->type = ci->type; a->size = ci->size;
    if (b && b->mtl) a->va = RN_OBJ(id<MTLBuffer>, b->mtl).gpuAddress + b->offset + ci->offset;
    pthread_mutex_lock(&rt_mu);
    rn_cb_hook = rt_cb_hook;
    RtSlot *s = slot_at(a->va);
    // A handle at an address gets its structure from its first build, of the size that needs: the engine's handles are
    // for its worst case (5.4 and 13.5 MB ones held builds of a few hundred KB, 600 MB of nothing in all). One on no
    // buffer is named by its structure, so it has one from the start.
    bool ok = s->mtl || a->va || slot_reserve(s, ci->size, false);
    if (ok) { s->handles++; a->slot = s; } else if (!s->handles) slot_free(s);
    pthread_mutex_unlock(&rt_mu);
    if (!ok) { free(a); RET(VK_ERROR_OUT_OF_DEVICE_MEMORY); return; }
    *(uint64_t *)PTR(A3) = RN_TOKEN(a);
    RET(VK_SUCCESS);
}
RN_POOLED(I_vulkan_1_dll_vkDestroyAccelerationStructureKHR) {
    RnAccel *a = PTR(A1); if (!a) return;
    pthread_mutex_lock(&rt_mu);
    if (a->slot && !--a->slot->handles) slot_free(a->slot);
    pthread_mutex_unlock(&rt_mu);
    free(a);
}
// The address the engine's instances name the structure by: its place in its buffer (resolved by the table, so a
// reference to a structure that is gone is hidden, not handed to Metal). A handle on no buffer: the resource id.
void I_vulkan_1_dll_vkGetAccelerationStructureDeviceAddressKHR(CPU *c) {
    const VkAccelerationStructureDeviceAddressInfoKHR *i = PTR(A1);
    RnAccel *a = (RnAccel *)(uintptr_t)i->accelerationStructure;
    RET(!a ? 0 : a->va ? a->va : rid_of(a->slot->mtl));
}
void I_vulkan_1_dll_vkGetDeviceAccelerationStructureCompatibilityKHR(CPU *c) {
    *(uint32_t *)PTR(A2) = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR;
}
// the structure a descriptor's handle shows now (rn_draw.m): its resource id for an argument buffer, *mtl for the
// encoder's uses
uint64_t rn_accel_rid(void *accel, void **mtl) {
    RnAccel *a = accel;
    if (!a || !a->slot || !a->slot->mtl) return 0;
    *mtl = a->slot->mtl;
    return rid_of(a->slot->mtl);
}

// a TLAS's custom index table (one uint per instance, in instance order): Vulkan instances carry a custom index and a
// hit group offset, Metal's one user value (the hit group offset here). Shaders whose ray queries read the custom
// index look it up by instance id through the address this returns (tools/shaders.py: field kind 'c'). 0: none yet
uint64_t rn_accel_ci(void *accel) {
    RnAccel *a = accel;
    if (!a || !a->slot) return 0;
    RtSlot *D = a->slot; void *inst = D->inst;   // (no lock, like rn_accel_rid: a replaced buffer stays alive long past this draw)
    return inst ? RN_OBJ(id<MTLBuffer>, inst).gpuAddress + (uint64_t)D->inst_cap * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) : 0;
}

// ---------------- build inputs ----------------
static MTLAttributeFormat vertex_format(VkFormat f) {
    switch ((int)f) {
    case 106: return MTLAttributeFormatFloat3;               // R32G32B32_SFLOAT
    case 109: return MTLAttributeFormatFloat3;               // R32G32B32A32_SFLOAT (stride skips w)
    case 103: return MTLAttributeFormatFloat2;
    case 97:  return MTLAttributeFormatHalf3;                // R16G16B16A16_SFLOAT (stride skips w)
    case 90:  return MTLAttributeFormatHalf3;                // R16G16B16_SFLOAT
    case 83:  return MTLAttributeFormatHalf2;
    case 91:  return MTLAttributeFormatUShort3Normalized;    // R16G16B16A16_UNORM
    case 92:  return MTLAttributeFormatShort3Normalized;     // R16G16B16A16_SNORM
    default: { static int said; if (said++ < 10) RN_LOG("rt: vertex format %d not mapped (float3 assumed)\n", (int)f); }
        return MTLAttributeFormatFloat3;
    }
}
static const VkAccelerationStructureGeometryKHR *geom(const VkAccelerationStructureBuildGeometryInfoKHR *bi, uint32_t i) {
    return bi->pGeometries ? &bi->pGeometries[i] : bi->ppGeometries[i];
}
static MTLAccelerationStructureUsage usage_of(VkBuildAccelerationStructureFlagsKHR f) {
    MTLAccelerationStructureUsage u = MTLAccelerationStructureUsageNone;
    if (f & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) u |= MTLAccelerationStructureUsageRefit;   // (updates are refits)
    if (f & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR) u |= MTLAccelerationStructureUsagePreferFastBuild;
    return u;
}
static id<MTLBuffer> empty_geometry(void) {
    static id<MTLBuffer> b; static dispatch_once_t once;
    dispatch_once(&once, ^{
        b = [dev() newBufferWithLength:256 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        rn_resident((__bridge void *)b, true);
    });
    return b;
}
// One geometry of a BLAS as Metal takes it. tris 0: an empty geometry (no triangles, another geometry type, or inputs
// at no address: Vulkan allows those for unused geometries). It stays in the list: hit shaders find their records by
// geometry index, so dropping one would shift the rest.
typedef struct {
    MTLAttributeFormat format; uint32_t stride, tris; bool opaque, once, indexed; MTLIndexType itype;
    __unsafe_unretained id<MTLBuffer> vb, ib, tb; uint64_t vo, io, to;   // (resolved for a build only)
} Geo;
static Geo geo_of(const VkAccelerationStructureGeometryKHR *g, uint32_t count, const VkAccelerationStructureBuildRangeInfoKHR *r) {
    Geo o = {MTLAttributeFormatFloat3, 12};
    if (g->geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
        static int said; if (said++ < 5) RN_LOG("rt: geometry type %d not supported (empty)\n", g->geometryType);
        return o;
    }
    const VkAccelerationStructureGeometryTrianglesDataKHR *t = &g->geometry.triangles;
    o.format = vertex_format(t->vertexFormat); o.stride = (uint32_t)t->vertexStride;
    o.opaque = (g->flags & VK_GEOMETRY_OPAQUE_BIT_KHR) != 0;
    o.once = (g->flags & VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR) != 0;
    o.indexed = t->indexType != VK_INDEX_TYPE_NONE_KHR;
    o.itype = t->indexType == VK_INDEX_TYPE_UINT16 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
    o.tris = r ? r->primitiveCount : count;
    if (!r || !o.tris) return o;
    // vertices: firstVertex is added to every index; without indices primitiveOffset is a byte offset into them
    o.vb = bda_find(t->vertexData.deviceAddress + (uint64_t)r->firstVertex * t->vertexStride + (o.indexed ? 0 : r->primitiveOffset), &o.vo);
    if (o.indexed) o.ib = bda_find(t->indexData.deviceAddress + r->primitiveOffset, &o.io);
    if (t->transformData.deviceAddress) o.tb = bda_find(t->transformData.deviceAddress + r->transformOffset, &o.to);
    if (!o.vb || (o.indexed && !o.ib)) {
        static int said; if (said++ < 10) RN_LOG("rt: a BLAS geometry of %u triangles has inputs at no address: empty\n", o.tris);
        o.tris = 0;
    }
    return o;
}
static MTL4BufferRange range4(id<MTLBuffer> b, uint64_t off) { return b ? MTL4BufferRangeMake(b.gpuAddress + off, b.length - off) : MTL4BufferRangeMake(0, 0); }
// The Metal descriptor of a build: Metal 4's when m4 (buffers by address range), else the classic one, without
// buffers, for the size query. counts: primitives per geometry (the size query), or ranges (a build: the inputs resolved from their
// device addresses; inst: a TLAS's converted instances).
static id make_desc(bool m4, const VkAccelerationStructureBuildGeometryInfoKHR *bi, const uint32_t *counts,
                    const VkAccelerationStructureBuildRangeInfoKHR *ranges, id<MTLBuffer> inst) {
    if (bi->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
        uint32_t n = bi->geometryCount ? (ranges ? ranges[0].primitiveCount : counts[0]) : 0;
        if (m4) {
            MTL4InstanceAccelerationStructureDescriptor *d = [MTL4InstanceAccelerationStructureDescriptor new];
            d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
            d.instanceCount = n;
            d.instanceDescriptorBuffer = range4(inst, 0);
            d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
            d.usage = usage_of(bi->flags);
            return d;
        }
        MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
        d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
        d.instanceCount = n;
        d.instanceDescriptorBuffer = inst;
        d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
        d.usage = usage_of(bi->flags);
        return d;
    }
    NSMutableArray *gs = [NSMutableArray arrayWithCapacity:bi->geometryCount];
    id<MTLBuffer> eg = empty_geometry();
    for (uint32_t i = 0; i < bi->geometryCount; i++) {
        Geo g = geo_of(geom(bi, i), counts ? counts[i] : 0, ranges ? &ranges[i] : NULL);
        bool resolved = ranges && g.tris;
        if (m4) {
            MTL4AccelerationStructureTriangleGeometryDescriptor *td = [MTL4AccelerationStructureTriangleGeometryDescriptor new];
            td.vertexFormat = g.format; td.vertexStride = g.stride; td.triangleCount = g.tris;
            td.opaque = g.opaque; td.allowDuplicateIntersectionFunctionInvocation = !g.once;
            td.indexType = g.itype;
            td.vertexBuffer = resolved ? range4(g.vb, g.vo) : range4(eg, 0);
            if (g.indexed) td.indexBuffer = resolved ? range4(g.ib, g.io) : range4(eg, 0);
            if (resolved && g.tb) { td.transformationMatrixBuffer = range4(g.tb, g.to); td.transformationMatrixLayout = MTLMatrixLayoutRowMajor; }
            [gs addObject:td];
        } else {
            MTLAccelerationStructureTriangleGeometryDescriptor *td = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            td.vertexFormat = g.format; td.vertexStride = g.stride; td.triangleCount = g.tris;
            td.opaque = g.opaque; td.allowDuplicateIntersectionFunctionInvocation = !g.once;
            td.indexType = g.itype;
            if (ranges) {   // (the size query takes no buffers)
                td.vertexBuffer = resolved ? g.vb : eg; td.vertexBufferOffset = resolved ? g.vo : 0;
                if (g.indexed) { td.indexBuffer = resolved ? g.ib : eg; td.indexBufferOffset = resolved ? g.io : 0; }
                if (resolved && g.tb) { td.transformationMatrixBuffer = g.tb; td.transformationMatrixBufferOffset = g.to; td.transformationMatrixLayout = MTLMatrixLayoutRowMajor; }
            }
            [gs addObject:td];
        }
    }
    if (m4) {
        MTL4PrimitiveAccelerationStructureDescriptor *d = [MTL4PrimitiveAccelerationStructureDescriptor new];
        d.geometryDescriptors = gs; d.usage = usage_of(bi->flags);
        return d;
    }
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = gs; d.usage = usage_of(bi->flags);
    return d;
}
// what a build is of, apart from its data: a Metal refit needs the structure built from the same
static uint64_t rt_shape(const VkAccelerationStructureBuildGeometryInfoKHR *bi, const VkAccelerationStructureBuildRangeInfoKHR *r) {
    uint64_t h = 1469598103934665603ull ^ bi->type;
#define MIX(v) (h = (h ^ (uint64_t)(v)) * 1099511628211ull)
    MIX(bi->geometryCount); MIX(bi->flags);
    if (bi->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) { MIX(bi->geometryCount ? r[0].primitiveCount : 0); return h; }
    for (uint32_t g = 0; g < bi->geometryCount; g++) {
        const VkAccelerationStructureGeometryKHR *ge = geom(bi, g);
        const VkAccelerationStructureGeometryTrianglesDataKHR *t = &ge->geometry.triangles;
        MIX(ge->geometryType); MIX(ge->flags); MIX(r[g].primitiveCount);
        if (ge->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) { MIX(t->vertexFormat); MIX(t->vertexStride); MIX(t->indexType); MIX(t->transformData.deviceAddress != 0);
                                                                  MIX(t->vertexData.deviceAddress != 0); MIX(t->indexData.deviceAddress != 0); }
    }
#undef MIX
    return h;
}
// vkGetAccelerationStructureBuildSizesKHR(device, buildType, buildInfo, maxPrimitiveCounts, sizeInfo): Metal's own
RN_POOLED(I_vulkan_1_dll_vkGetAccelerationStructureBuildSizesKHR) {
    const VkAccelerationStructureBuildGeometryInfoKHR *bi = PTR(A2);
    const uint32_t *counts = PTR(A3);
    VkAccelerationStructureBuildSizesInfoKHR *si = PTR(AN(4));
    MTLAccelerationStructureSizes s = [dev() accelerationStructureSizesWithDescriptor:make_desc(false, bi, counts, NULL, nil)];
    si->accelerationStructureSize = s.accelerationStructureSize ? s.accelerationStructureSize : 1024;   // (nothing in it: Metal says 0)
    si->buildScratchSize = s.buildScratchBufferSize ? s.buildScratchBufferSize : 256;
    si->updateScratchSize = s.refitScratchBufferSize ? s.refitScratchBufferSize : 256;
}

// ---------------- builds ----------------
// one build, refit or copy encoder: a compute encoder
typedef struct { __unsafe_unretained id<MTL4ComputeCommandEncoder> e4; } AsEnc;
static void enc_build(AsEnc e, id<MTLAccelerationStructure> src, id<MTLAccelerationStructure> dst, id d, id<MTLBuffer> scratch) {
    MTL4BufferRange sr = MTL4BufferRangeMake(scratch.gpuAddress, scratch.length);
    if (src) [e.e4 refitAccelerationStructure:src descriptor:d destination:dst scratchBuffer:sr];
    else [e.e4 buildAccelerationStructure:dst descriptor:d scratchBuffer:sr];
}
// An empty BLAS, built once in a command buffer of its own (so ahead of everything committed after): what a TLAS
// instance references when no structure is at the address it names. Metal reads every instance's structure when it
// builds a TLAS, hidden or not, so the reference has to be a real, built one.
static uint64_t empty_blas(void) {
    static id<MTLAccelerationStructure> as; static id<MTLBuffer> scratch; static dispatch_once_t once;
    dispatch_once(&once, ^{
        id<MTLBuffer> eg = empty_geometry();
        id d;
        {
            MTL4AccelerationStructureTriangleGeometryDescriptor *td = [MTL4AccelerationStructureTriangleGeometryDescriptor new];
            td.vertexBuffer = range4(eg, 0); td.vertexStride = 12; td.triangleCount = 0;
            MTL4PrimitiveAccelerationStructureDescriptor *pd = [MTL4PrimitiveAccelerationStructureDescriptor new];
            pd.geometryDescriptors = @[td]; d = pd;
        }
        MTLAccelerationStructureSizes sz = [dev() accelerationStructureSizesWithDescriptor:d];
        as = [dev() newAccelerationStructureWithSize:MAX(sz.accelerationStructureSize, 1024)];
        scratch = [dev() newBufferWithLength:MAX(sz.buildScratchBufferSize, 1024) options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        rn_resident((__bridge void *)as, true); rn_resident((__bridge void *)scratch, true); rn_resident_commit();
        void *cb = rn_cb_new();
        id<MTLAccelerationStructureCommandEncoder> ae = (__bridge_transfer id<MTLAccelerationStructureCommandEncoder>)rn_cb_encoder(cb, RN_ENC_ACCEL, nil, NULL);
        rn_order_begin((__bridge void *)ae, RN_ENC_ACCEL);
        enc_build((AsEnc){(id<MTL4ComputeCommandEncoder>)ae}, nil, as, d, scratch);
        rn_order_end((__bridge void *)ae, RN_ENC_ACCEL);
        [ae endEncoding];
        rn_cb_commit(cb);
    });
    return as.gpuResourceID._impl;
}

// VkAccelerationStructureInstanceKHR (row-major 3x4, the BLAS by its address) -> MTLIndirectAccelerationStructure-
// InstanceDescriptor (the BLAS by resource id). own: the builds encoded earlier in the same command buffer (the
// latest at their addresses), refs: the table. An instance of no structure gets the empty one, hidden.
void *rn_ring_buffer(void);
uint64_t rn_ring_gpu(uint32_t size, uint8_t **cpu);
static NSString *const inst_src = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct VkInst { float m[12]; uint ci_mask; uint sbt_flags; ulong ref; };\n"
"struct MtInst { packed_float3 col[4]; uint options; uint mask; uint ifto; uint user; ulong as; };\n"
"struct AsRef { ulong va, rid; };\n"
"static bool find(device const AsRef *t, uint n, ulong va, thread ulong &rid) {\n"
"    uint lo = 0, hi = n;\n"
"    while (lo < hi) { uint m = (lo + hi) / 2; if (t[m].va < va) lo = m + 1; else hi = m; }\n"
"    if (lo >= n || t[lo].va != va) return false;\n"
"    rid = t[lo].rid; return true;\n"
"}\n"
"kernel void cvt(device const VkInst *src [[buffer(0)]], device MtInst *dst [[buffer(1)]], constant uint &n [[buffer(2)]],\n"
"                device const AsRef *refs [[buffer(3)]], constant uint &nref [[buffer(4)]], device atomic_uint *stat [[buffer(5)]],\n"
"                constant ulong &empty [[buffer(6)]], device const AsRef *own [[buffer(7)]], constant uint &nown [[buffer(8)]],\n"
"                device uint *ci [[buffer(9)]],\n"
"                uint i [[thread_position_in_grid]]) {\n"
"    if (i >= n) return;\n"
"    VkInst s = src[i];\n"
"    for (int c = 0; c < 4; c++) dst[i].col[c] = packed_float3(s.m[c], s.m[4 + c], s.m[8 + c]);\n"
"    dst[i].options = (s.sbt_flags >> 24) & 15u;\n"   // cull disable, front counter-clockwise, force opaque, force non-opaque: the same bits
"    dst[i].ifto = 0u;\n"
"    dst[i].user = s.sbt_flags & 0xffffffu;\n"        // the hit group offset (rt.metal's rt_trace, and ray queries that ask for it)
"    ci[i] = s.ci_mask & 0xffffffu;\n"               // the custom index: a table after the descriptors, read by instance id (rn_accel_ci)
"    ulong rid = empty;\n"
"    bool found = s.ref != 0ul && (find(own, nown, s.ref, rid) || find(refs, nref, s.ref, rid));\n"
"    dst[i].as = rid;\n"
"    dst[i].mask = found ? s.ci_mask >> 24 : 0u;\n"
"    atomic_fetch_add_explicit(&stat[found ? 0 : 1], 1u, memory_order_relaxed);\n"
"}\n";
static id<MTLComputePipelineState> inst_pso(void) {
    static id<MTLComputePipelineState> p; static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [dev() newLibraryWithSource:inst_src options:nil error:&e];
        if (l) p = [dev() newComputePipelineStateWithFunction:[l newFunctionWithName:@"cvt"] error:&e];
        if (!p) RN_LOG("rt: instance conversion kernel: %s\n", e.localizedDescription.UTF8String);
    });
    return p;
}
static id<MTLBuffer> inst_stat(void) {   // {instances resolved, instances of no structure}, logged with the build counts
    static id<MTLBuffer> b; static dispatch_once_t once;
    dispatch_once(&once, ^{ b = [dev() newBufferWithLength:16 options:MTLResourceStorageModeShared]; rn_resident((__bridge void *)b, true); });
    return b;
}

// vkCmdBuildAccelerationStructuresKHR(cmd, infoCount, pInfos, ppBuildRangeInfos)
// ---------------- compaction ----------------
// Metal builds a structure into the worst-case size and can copy it into a smaller one once the GPU has measured it.
// The engine's own compaction cannot drive this (it copies before it knows the size, and gets the size from a query
// we answer at once), so it is done here, behind its back: a static BLAS that has stood for a second has its
// compacted size written to a buffer; once that command buffer has run, the slot gets a structure of that size and a
// compacting copy. The slot's old structure stays listed and alive until the copy's command buffer is committed,
// like one replaced by a larger build. RT_RN_RT_NOCOMPACT turns it off.
typedef struct { uint64_t va, t; uint32_t gen; } CQ;                  // a build waiting to be measured
typedef struct { uint64_t va, rid, size; uint32_t gen; } CRes;        // a measured size
static CQ *cq; static uint32_t cq_head, cq_n, cq_cap;
static CRes *cres; static uint32_t ncres, ccres;
static uint64_t compacted; static int64_t compact_saved;
// (rt_mu held) a BLAS was built or copied into s
static void compact_queue(RtSlot *s) {
    if (!s->va) return;
    if (cq_n == cq_cap) {
        uint32_t cap = cq_cap ? cq_cap * 2 : 4096; CQ *n = malloc(cap * sizeof *n);
        for (uint32_t i = 0; i < cq_n; i++) n[i] = cq[(cq_head + i) % cq_cap];
        free(cq); cq = n; cq_cap = cap; cq_head = 0;
    }
    cq[(cq_head + cq_n++) % cq_cap] = (CQ){s->va, rn_now(), s->gen};
}
static RtSlot *slot_find(uint64_t va) { for (RtSlot *s = slot_map[slot_hash(va)]; s; s = s->next) if (s->va == va) return s; return NULL; }
// in a structure encoder of cb, before anything else is encoded there: true if it encoded something
static bool compact_step(AsEnc e, void *cb) {
    static int off = -1; if (off < 0) off = getenv("RT_RN_RT_NOCOMPACT") != NULL;
    if (off) return false;
    enum { N = 64 };
    id<MTLAccelerationStructure> c_old[N], c_new[N], m_as[N]; uint32_t nc = 0, nm = 0;
    CRes *ms = NULL;
    pthread_mutex_lock(&rt_mu);
    while (ncres && nc < N) {   // measured: a smaller structure and a compacting copy, if it is still the same build
        CRes r = cres[--ncres];
        RtSlot *s = slot_find(r.va);
        if (!s || s->gen != r.gen || s->cstate != 1 || !s->mtl || rid_of(s->mtl) != r.rid || s->listed != r.rid) continue;
        id<MTLAccelerationStructure> old = RN_OBJ(id<MTLAccelerationStructure>, s->mtl);
        s->cstate = 3;
        if (!r.size || ((r.size + 16383) & ~16383ull) >= old.size) continue;
        id<MTLAccelerationStructure> m = [dev() newAccelerationStructureWithSize:r.size];
        if (!m || m.size >= old.size) continue;
        as_bytes += (int64_t)m.size - (int64_t)old.size; compact_saved += (int64_t)old.size - (int64_t)m.size; compacted++;
        if (s->prev) rn_defer_retire(s->prev);
        s->prev = s->mtl;   // (the table lists it until this command buffer is committed)
        s->mtl = RN_RETAIN(m); rn_resident(s->mtl, true);
        s->shape = 0; s->cstate = 2;   // (never a refit's source)
        slot_built(s, cb);
        c_old[nc] = old; c_new[nc++] = m;
    }
    uint64_t now = rn_now();
    while (cq_n && nm < N) {   // builds that have stood for a second: measure
        CQ q = cq[cq_head];
        if (now - q.t < 1000000000ull) break;
        cq_head = (cq_head + 1) % cq_cap; cq_n--;
        RtSlot *s = slot_find(q.va);
        if (!s || s->gen != q.gen || s->cstate || !s->mtl || !s->built || s->upd || s->listed != rid_of(s->mtl)) continue;
        id<MTLAccelerationStructure> a = RN_OBJ(id<MTLAccelerationStructure>, s->mtl);
        if (a.size <= 16384) { s->cstate = 3; continue; }   // (a page: nothing to win)
        if (!ms) ms = malloc(N * sizeof *ms);
        s->cstate = 1;
        ms[nm] = (CRes){s->va, s->listed, 0, s->gen}; m_as[nm++] = a;
    }
    pthread_mutex_unlock(&rt_mu);
    if (!nc && !nm) return false;
    void *bp = NULL;
    if (nm) { bp = RN_RETAIN([dev() newBufferWithLength:nm * 8 options:MTLResourceStorageModeShared]); rn_resident(bp, true); }
    rn_resident_commit();
    for (uint32_t i = 0; i < nc; i++) {
        [e.e4 copyAndCompactAccelerationStructure:c_old[i] toAccelerationStructure:c_new[i]];
    }
    if (nm) {
        id<MTLBuffer> b = RN_OBJ(id<MTLBuffer>, bp);
        memset(rn_contents(b), 0, nm * 8);
        for (uint32_t i = 0; i < nm; i++) {
            [e.e4 writeCompactedAccelerationStructureSize:m_as[i] toBuffer:MTL4BufferRangeMake(b.gpuAddress + 8 * i, 8)];
        }
        rn_cb_done(cb, ^(double t0, double t1, NSError *err) {
            const uint64_t *v = rn_contents(RN_OBJ(id<MTLBuffer>, bp));
            pthread_mutex_lock(&rt_mu);
            for (uint32_t i = 0; i < nm && !err; i++) {
                if (ncres == ccres) { ccres = ccres ? ccres * 2 : 1024; cres = realloc(cres, ccres * sizeof *cres); }
                cres[ncres] = ms[i]; cres[ncres++].size = v[i];
            }
            pthread_mutex_unlock(&rt_mu);
            free(ms);
            rn_defer_retire(bp);
        });
    }
    return true;
}

// debugging: the ranges of the instances' custom indices and hit group offsets (both 24 bits in Vulkan; a Metal
// instance carries one 32-bit user value), where the CPU can read the engine's instance buffer
static void peek_instances(uint32_t n, const VkAccelerationStructureBuildGeometryInfoKHR *bi, const VkAccelerationStructureBuildRangeInfoKHR *const *rr) {
    static _Atomic int logs; static _Atomic uint32_t top;
    for (uint32_t i = 0; i < n; i++) {
        if (bi[i].type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR || !bi[i].geometryCount) continue;
        const VkAccelerationStructureGeometryInstancesDataKHR *id_ = &geom(&bi[i], 0)->geometry.instances;
        uint32_t cnt = rr[i][0].primitiveCount;
        if (!cnt || id_->arrayOfPointers || (cnt <= top && logs > 4) || logs > 40) continue;
        uint64_t left = 0; const uint32_t *m = rn_bda_peek(id_->data.deviceAddress + rr[i][0].primitiveOffset, &left);
        if (!m) { if (logs++ < 3) RN_LOG("rt: instances: %u, not readable here\n", cnt); continue; }
        cnt = (uint32_t)MIN((uint64_t)cnt, left / 64);
        uint32_t maxci = 0, maxsbt = 0, same = 0, cieq = 0, masks = 0;
        for (uint32_t k = 0; k < cnt; k++) {
            uint32_t ci = m[16 * k + 12] & 0xffffff, sbt = m[16 * k + 13] & 0xffffff;
            if (ci > maxci) maxci = ci; if (sbt > maxsbt) maxsbt = sbt;
            same += ci == sbt; cieq += ci == k; masks |= m[16 * k + 12] >> 24;
        }
        if (cnt > top) top = cnt;
        logs++;
        RN_LOG("rt: instances: %u: custom index max %u, hit group offset max %u, equal in %u, custom index == position in %u, masks 0x%x; first: ci %u sbt %u, ci %u sbt %u\n",
               cnt, maxci, maxsbt, same, cieq, masks, m[12] & 0xffffff, m[13] & 0xffffff, cnt > 1 ? m[28] & 0xffffff : 0, cnt > 1 ? m[29] & 0xffffff : 0);
    }
}
// (rt_mu held) the buffer for the descriptors of D's next build. *in_use: an earlier build may still read it. A build
// recorded while n frames had ended belongs to one of the next two, so it has run once two more have (the present waits
// for builds).
static id<MTLBuffer> next_desc(RtSlot *D, bool *in_use) {
    D->desc_at = (D->desc_at + 1) % 8;
    __typeof__(D->desc[0]) *b = &D->desc[D->desc_at];
    uint64_t frame = rn_order_frame();
    *in_use = b->buf && frame < b->frame + 2;
    if (!b->buf || b->cap < D->inst_cap) {
        if (b->buf) rn_defer_retire(b->buf);
        b->cap = D->inst_cap;
        b->buf = RN_RETAIN([dev() newBufferWithLength:(uint64_t)b->cap * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor)
                                              options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked]);
        rn_resident(b->buf, true);
        *in_use = false;
    }
    b->frame = frame;
    return RN_OBJ(id<MTLBuffer>, b->buf);
}
// rn_debug.m: the buffers a bottom-level build reads, for the dispatches recorded after it in the same command buffer
static void build_reads(RnCmd *cmd, const VkAccelerationStructureBuildGeometryInfoKHR *bi, const VkAccelerationStructureBuildRangeInfoKHR *r) {
    if (!rn_beside_on()) return;
    for (uint32_t k = 0; k < bi->geometryCount; k++) {
        Geo o = geo_of(geom(bi, k), 0, &r[k]);
        rn_order_build_reads(cmd, (__bridge void *)o.vb);
        rn_order_build_reads(cmd, (__bridge void *)o.ib);
        rn_order_build_reads(cmd, (__bridge void *)o.tb);
    }
}
void I_vulkan_1_dll_vkCmdBuildAccelerationStructuresKHR(CPU *c) {
    if ((uint32_t)A1) peek_instances((uint32_t)A1, PTR(A2), PTR(A3));
    if (rn_dry()) return;   // (dry run: no ray tracing work)
    RnCmd *cmd = PTR(A0);
    uint32_t n = (uint32_t)A1;
    const VkAccelerationStructureBuildGeometryInfoKHR *bi = PTR(A2);
    const VkAccelerationStructureBuildRangeInfoKHR *const *rr = PTR(A3);
    if (!cmd || !cmd->mtl || !n) {
        static int said; if (n && said++ < 5) RN_LOG("rt: %u builds skipped: %s\n", n, !cmd ? "no command buffer" : "its command buffer has no Metal one");
        return;
    }
    rn_trail(cmd, "(acceleration structure build)");
    rn_enc_end(cmd);
    void *cb = cmd->mtl, *key = cmd->key ? cmd->key : cmd->mtl;   // encoded into; what the builds are filed under (cmd's first: rn_frame.m)
    @autoreleasepool {
    // the TLASes' instances first (a compute pass)
    id<MTLComputeCommandEncoder> ce = nil;
    for (uint32_t i = 0; i < n; i++) {
        if (bi[i].type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR || !bi[i].geometryCount) continue;
        RnAccel *dh = (RnAccel *)(uintptr_t)bi[i].dstAccelerationStructure;
        if (!dh || !dh->slot) { static int said; if (said++ < 5) RN_LOG("rt: a TLAS build with no structure (handle %p) skipped\n", (void *)dh); continue; }
        RtSlot *D = dh->slot;
        const VkAccelerationStructureGeometryInstancesDataKHR *id_ = &geom(&bi[i], 0)->geometry.instances;
        uint32_t cnt = rr[i][0].primitiveCount;
        if (id_->arrayOfPointers) { static int said; if (!said++) RN_LOG("rt: instance arrays of pointers are not supported\n"); continue; }
        uint64_t off = 0;
        id<MTLBuffer> src = cnt ? bda_find(id_->data.deviceAddress + rr[i][0].primitiveOffset, &off) : nil;
        if ((cnt && !src) || !inst_pso()) {
            static int said; if (said++ < 5) RN_LOG("rt: a TLAS build skipped: %s (instances at %llx + %u, %u of them)\n", !inst_pso() ? "no instance kernel" : "its instance buffer is not found by address",
                                                    (unsigned long long)id_->data.deviceAddress, rr[i][0].primitiveOffset, cnt);
            continue;
        }
        pthread_mutex_lock(&rt_mu);
        if (D->inst_cap < cnt || !D->inst) {
            if (D->inst) rn_defer_retire(D->inst);   // (may be in flight)
            D->inst_cap = cnt < 64 ? 64 : cnt + cnt / 2;
            D->inst = RN_RETAIN([dev() newBufferWithLength:D->inst_cap * (sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) + 4)   // (+ the custom index table)
                                                   options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked]);
            rn_resident(D->inst, true);
        }
        id<MTLBuffer> inst = RN_OBJ(id<MTLBuffer>, D->inst), descs = inst;
        bool in_use = false;
        if (rn_beside_on()) descs = next_desc(D, &in_use);
        D->build_desc = (__bridge void *)descs;
        pthread_mutex_unlock(&rt_mu);
        if (!cnt) continue;
        if (!ce) {
            ce = (__bridge_transfer id<MTLComputeCommandEncoder>)rn_cb_encoder(cb, RN_ENC_COMPUTE, nil, NULL);
            rn_order_begin_dispatches(cmd, (__bridge void *)ce);   // (it reads no structure, only their ids)
            [ce setComputePipelineState:inst_pso()];
            uint64_t empty = empty_blas(); rt_empty_rid = empty;
            rn_bind_buffer((__bridge void *)ce, NULL, RN_COMP, inst_stat(), 0, 5);
            rn_bind_bytes((__bridge void *)ce, NULL, RN_COMP, &empty, 8, 6);
        }
        AsRef *own; uint32_t nown; id<MTLBuffer> refs = cb_table(key, &own, &nown);
        uint8_t *cpu; uint64_t gpu = rn_ring_gpu((nown ? nown : 1) * (uint32_t)sizeof(AsRef), &cpu);
        memcpy(cpu, own, (nown ? nown : 1) * sizeof(AsRef)); free(own);
        id<MTLBuffer> ring = (__bridge id<MTLBuffer>)rn_ring_buffer();
        rn_resident_commit();
        rn_bind_buffer((__bridge void *)ce, NULL, RN_COMP, src, off, 0);
        if (in_use) rn_after_structures((__bridge void *)ce, RN_ENC_COMPUTE, false);
        rn_bind_buffer((__bridge void *)ce, NULL, RN_COMP, descs, 0, 1);
        rn_bind_bytes((__bridge void *)ce, NULL, RN_COMP, &cnt, 4, 2);
        rn_bind_buffer((__bridge void *)ce, NULL, RN_COMP, refs, 16, 3);
        rn_bind_buffer((__bridge void *)ce, NULL, RN_COMP, refs, 0, 4);
        rn_bind_buffer((__bridge void *)ce, NULL, RN_COMP, ring, gpu - ring.gpuAddress, 7);
        rn_bind_bytes((__bridge void *)ce, NULL, RN_COMP, &nown, 4, 8);
        rn_bind_buffer((__bridge void *)ce, NULL, RN_COMP, inst, (uint64_t)D->inst_cap * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor), 9);
        [ce dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    if (ce) { rn_order_end((__bridge void *)ce, RN_ENC_COMPUTE); [ce endEncoding]; }

    // then every build, in one encoder
    id<MTLAccelerationStructureCommandEncoder> ae = (__bridge_transfer id<MTLAccelerationStructureCommandEncoder>)rn_cb_encoder(cb, RN_ENC_ACCEL, nil, NULL);
    AsEnc e = {(id<MTL4ComputeCommandEncoder>)ae};
    cmd->built = true;
    rn_order_begin_builds((__bridge void *)ae);
    if (compact_step(e, key) && e.e4) (rn_count_site(6), rn_enc_barrier)((__bridge void *)ae, RN_ENC_ACCEL);   // (a build below may rewrite one of them)
    // Updates are Metal refits (measured: the frame's structure command buffers 4.3 -> 1.3 ms each). The first way
    // this was done showed the animated meshes as scattered shards across every reflection: a structure the engine
    // builds before its animated vertices are written holds triangles of no area, which Metal leaves out for good.
    // So a chain's first two builds are full ones, and so is one in every few dozen (below).
    // RT_RN_RT_NO_REFIT=1: every update is a full build
    static int norefit = -1; if (norefit < 0) norefit = getenv("RT_RN_RT_NO_REFIT") != NULL;
    RtSlot *wrote[64]; uint32_t nwrote = 0;
    bool bottoms = false;   // a TLAS after BLAS builds in this encoder waits for them (a barrier)
    for (uint32_t i = 0; i < n; i++) {
        RnAccel *dh = (RnAccel *)(uintptr_t)bi[i].dstAccelerationStructure, *sh = (RnAccel *)(uintptr_t)bi[i].srcAccelerationStructure;
        if (!dh || !dh->slot) continue;
        bool top = bi[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        pthread_mutex_lock(&rt_mu);
        RtSlot *D = dh->slot, *S = sh ? sh->slot : NULL;
        id d = top && !D->build_desc ? nil : make_desc(true, &bi[i], NULL, rr[i], top ? RN_OBJ(id<MTLBuffer>, D->build_desc) : nil);
        if (!d) { pthread_mutex_unlock(&rt_mu); static int said; if (said++ < 5) RN_LOG("rt: a %s build skipped: no descriptor\n", top ? "TLAS" : "BLAS"); continue; }
        MTLAccelerationStructureSizes sz = [dev() accelerationStructureSizesWithDescriptor:d];
        uint64_t shape = rt_shape(&bi[i], rr[i]);
        // An update is a Metal refit of the structure at the source's address, when that holds a build of the same
        // shape; anything else is a full build. (Read before the destination is given room: they are mostly the same.)
        id<MTLAccelerationStructure> from = nil;
        // Not the first update, though: a structure the engine builds before its animated vertices are written holds
        // triangles of no area, which Metal leaves out for good (refits of it showed the mesh as scattered shards).
        // The first update is therefore a full build too, and so is one in every few dozen (the tree keeps its quality).
        bool update = bi[i].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR && S && S->mtl && S->built;
        uint32_t chain_full = update ? S->nfull : 0, chain_since = update ? S->since_full : 0;
        if (update && !norefit && S->shape == shape && chain_full >= 2 && chain_since < 32 + (uint32_t)(((uintptr_t)D >> 6) & 15))
            from = RN_OBJ(id<MTLAccelerationStructure>, S->mtl);
        void *before = D->mtl;
        // The room is what this build needs, not what the engine made the handle for (its worst case: 5.4 MB handles
        // held builds of 0.3 MB, 430 MB of nothing in all). Ones rebuilt as they change get a quarter over, so a little
        // growth does not replace the structure every time.
        uint64_t room = sz.accelerationStructureSize;
        bool grows = top || (bi[i].flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
        if (grows && !(D->mtl && RN_OBJ(id<MTLAccelerationStructure>, D->mtl).size >= room)) room += room / 4;
        if (!slot_reserve(D, room, true)) {
            static int said; if (said++ < 10) RN_LOG("rt: no memory for a structure of %llu bytes (build skipped)\n", (unsigned long long)sz.accelerationStructureSize);
            pthread_mutex_unlock(&rt_mu); continue;
        }
        if (D->mtl != before && S == D) from = nil;   // (its structure was replaced by a larger one: built anew)
        uint64_t need = MAX(sz.buildScratchBufferSize, sz.refitScratchBufferSize);
        if (need > D->scratch_size || !D->scratch) {
            if (D->scratch) { rn_defer_retire(D->scratch); scratch_bytes -= (int64_t)D->scratch_size; }
            D->scratch_size = MAX(need, 256); scratch_bytes += (int64_t)D->scratch_size;
            D->scratch = RN_RETAIN([dev() newBufferWithLength:D->scratch_size options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked]);
            rn_resident(D->scratch, true);
        }
        id<MTLAccelerationStructure> to = RN_OBJ(id<MTLAccelerationStructure>, D->mtl);
        id<MTLBuffer> scratch = RN_OBJ(id<MTLBuffer>, D->scratch);
        D->shape = shape; D->need = sz.accelerationStructureSize;
        slot_built(D, key);
        D->gen++; D->cstate = 0; D->upd = (bi[i].flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0;
        if (!top && !D->upd) compact_queue(D);
        if (from) refits++; else { builds++; tlas_builds += top; }
        D->nfull = from ? chain_full : chain_full + 1; D->since_full = from ? chain_since + 1 : 0;
        pthread_mutex_unlock(&rt_mu);
        rn_resident_commit();
        // Metal runs an encoder's builds side by side: one that reads (a refit's source) or rewrites a structure
        // written earlier in this encoder waits for that
        bool after = top && bottoms;
        for (uint32_t k = 0; k < nwrote && !after; k++) after = wrote[k] == D || (from && wrote[k] == S);
        if (nwrote == 64) after = true;
        if (e.e4 && after) { rn_count_site(6); rn_enc_barrier((__bridge void *)ae, RN_ENC_ACCEL); bottoms = false; nwrote = 0; }
        if (e.e4) wrote[nwrote++] = D;
        enc_build(e, from, to, d, scratch);
        if (!top) build_reads(cmd, &bi[i], rr[i]);
        bottoms |= !top;
    }
    rn_order_end_builds((__bridge void *)ae);
    [ae endEncoding];
    }
    static uint64_t last;
    if (builds + refits - last >= 20000 || (!last && builds)) {
        last = builds + refits;
        uint32_t *sv = rn_contents(inst_stat());
        RN_LOG("rt: %llu builds (%llu TLAS), %llu refits; %u addresses hold a structure (%.1f MB, scratch %.1f MB, %llu regrown; %llu compacted, %.1f MB saved); instances since: %u resolved, %u of no structure\n",
               (unsigned long long)builds, (unsigned long long)tlas_builds, (unsigned long long)refits, nslot, as_bytes / 1048576.0, scratch_bytes / 1048576.0,
               (unsigned long long)regrown, (unsigned long long)compacted, compact_saved / 1048576.0, sv[0], sv[1]);
        sv[0] = sv[1] = 0;
        // where the structures' memory is: by kind, and how much of it the last build there does not need
        uint64_t n[5] = {0}, by[5] = {0}, slack = 0;   // 0 TLAS / no address, 1 updatable, 2 compacted, 3 left as is, 4 waiting
        struct { uint64_t sz, need; uint32_t gen; int k; } big[8] = {{0}};
        pthread_mutex_lock(&rt_mu);
        for (uint32_t h = 0; h < NSLOT; h++) for (RtSlot *x = slot_map[h]; x; x = x->next) {
            if (!x->mtl) continue;
            uint64_t sz = RN_OBJ(id<MTLAccelerationStructure>, x->mtl).size;
            int k = x->inst ? 0 : x->upd ? 1 : x->cstate == 2 ? 2 : x->cstate == 3 ? 3 : 4;
            n[k]++; by[k] += sz; if (k != 2 && x->need && sz > x->need) slack += sz - x->need;
            for (int j = 0; j < 8; j++) if (sz > big[j].sz) {   // the eight largest
                memmove(&big[j + 1], &big[j], (7 - j) * sizeof big[0]);
                big[j].sz = sz; big[j].need = x->need; big[j].gen = x->gen; big[j].k = k; break;
            }
        }
        pthread_mutex_unlock(&rt_mu);
        RN_LOG("rt: structures: %llu top level %.1f MB; %llu updatable %.1f MB; %llu compacted %.1f MB; %llu not worth it %.1f MB; %llu waiting %.1f MB; %.1f MB more than the builds there need\n",
               (unsigned long long)n[0], by[0] / 1048576.0, (unsigned long long)n[1], by[1] / 1048576.0, (unsigned long long)n[2], by[2] / 1048576.0,
               (unsigned long long)n[3], by[3] / 1048576.0, (unsigned long long)n[4], by[4] / 1048576.0, slack / 1048576.0);
        for (int j = 0; j < 8 && big[j].sz; j++)
            RN_LOG("rt:   %.1f MB (its build needs %.1f MB), %s, written %u times\n", big[j].sz / 1048576.0, big[j].need / 1048576.0,
                   (const char *[]){"top level", "updatable", "compacted", "not worth it", "waiting"}[big[j].k], big[j].gen);
    }
}

// vkCmdWriteAccelerationStructuresPropertiesKHR(cmd, count, pAccelerationStructures, queryType, queryPool, firstQuery):
// the compacted size is reported as the structure's size (a compacting copy is a plain copy, below)
void rn_query_set(void *pool, uint32_t i, uint64_t v);
void I_vulkan_1_dll_vkCmdWriteAccelerationStructuresPropertiesKHR(CPU *c) {
    uint32_t n = (uint32_t)A1; const uint64_t *as = PTR(A2);
    void *pool = PTR(AN(4)); uint32_t first = (uint32_t)AN(5);
    pthread_mutex_lock(&rt_mu);
    for (uint32_t i = 0; i < n; i++) {
        RnAccel *a = (RnAccel *)(uintptr_t)as[i];
        // (the size its build needed: the slot's Metal structure may be a larger one an earlier build at the address left)
        RtSlot *s = a ? a->slot : NULL;
        rn_query_set(pool, first + i, !s || !s->mtl ? 0 : s->need ? s->need : RN_OBJ(id<MTLAccelerationStructure>, s->mtl).size);
    }
    pthread_mutex_unlock(&rt_mu);
}
// vkCmdCopyAccelerationStructureKHR(cmd, VkCopyAccelerationStructureInfoKHR*): what is at the source's address, to
// the destination's
void I_vulkan_1_dll_vkCmdCopyAccelerationStructureKHR(CPU *c) {
    RnCmd *cmd = PTR(A0);
    const VkCopyAccelerationStructureInfoKHR *ci = PTR(A1);
    RnAccel *sh = (RnAccel *)(uintptr_t)ci->src, *dh = (RnAccel *)(uintptr_t)ci->dst;
    if (!cmd || !cmd->mtl || !sh || !dh || !sh->slot || !dh->slot || sh->slot == dh->slot) return;
    pthread_mutex_lock(&rt_mu);
    RtSlot *S = sh->slot, *D = dh->slot;
    id<MTLAccelerationStructure> from = S->mtl && S->built ? RN_OBJ(id<MTLAccelerationStructure>, S->mtl) : nil;
    id<MTLAccelerationStructure> to = nil;
    if (from && slot_reserve(D, from.size, true)) {
        to = RN_OBJ(id<MTLAccelerationStructure>, D->mtl);
        D->shape = S->shape; D->need = S->need;
        slot_built(D, cmd->key ? cmd->key : cmd->mtl);
        D->gen++; D->cstate = 0; D->upd = S->upd;
        if (dh->type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR && !D->upd) compact_queue(D);
    }
    pthread_mutex_unlock(&rt_mu);
    if (!to) return;   // (nothing built at the source: nothing to copy)
    rn_resident_commit();
    rn_enc_end(cmd);
    id<MTLAccelerationStructureCommandEncoder> ae = (__bridge_transfer id<MTLAccelerationStructureCommandEncoder>)rn_cb_encoder(cmd->mtl, RN_ENC_ACCEL, nil, NULL);
    cmd->built = true;
    rn_order_begin_builds((__bridge void *)ae);
    [ae copyAccelerationStructure:from toAccelerationStructure:to];
    rn_order_end_builds((__bridge void *)ae);
    [ae endEncoding];
}

// ---------------- the ray tracing bind point ----------------
// vkCmdBindPipeline(cmd, bindPoint, pipeline) / vkCmdBindDescriptorSets(cmd, bindPoint, layout, first, count, sets,
// dynamicCount, dynamicOffsets): only the ray tracing bind point is a native's business (the other bind points are
// read at the engine's draw and dispatch sites)
// Indy's MOTOR draws and dispatches through Vulkan, so its graphics and compute binds are kept too (rn_vk_indy.h).
void I_vulkan_1_dll_vkCmdBindPipeline(CPU *c) {
    RnCmd *cmd = PTR(A0);
    if (!cmd) return;
    uint32_t bp = (uint32_t)A1;
    if (bp == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) cmd->rt_pipe = PTR(A2);
    else if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) rn_vk_state(cmd)->graphics = PTR(A2);
    else if (bp == VK_PIPELINE_BIND_POINT_COMPUTE) rn_vk_state(cmd)->compute = PTR(A2);
}
void I_vulkan_1_dll_vkCmdBindDescriptorSets(CPU *c) {
    RnCmd *cmd = PTR(A0);
    if (!cmd) return;
    uint32_t first = (uint32_t)A3, n = (uint32_t)AN(4);
    const uint64_t *sets = PTR(AN(5));
    if ((uint32_t)A1 != VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        RnVkState *vk = rn_vk_state(cmd);
        uint64_t *to = (uint32_t)A1 == VK_PIPELINE_BIND_POINT_COMPUTE ? vk->compute_sets : vk->graphics_sets;
        for (uint32_t i = 0; i < n && first + i < RN_SETS; i++) to[first + i] = sets[i];
        if ((uint32_t)AN(6)) { static int said; if (said++ < 4) RN_LOG("vk: %u dynamic offsets ignored (bind point %u, first set %u)\n", (uint32_t)AN(6), (uint32_t)A1, first); }
        return;
    }
    for (uint32_t i = 0; i < n && first + i < 8; i++) cmd->rt_sets[first + i] = PTR(sets[i]);
    if ((uint32_t)AN(6)) { static int said; if (said++ < 4) RN_LOG("rt: diag: %u dynamic offsets on the ray tracing bind point (first %u)\n", (uint32_t)AN(6), *(uint32_t *)PTR(AN(7))); }
}

// ---------------- vkCmdTraceRaysKHR ----------------
// One compute dispatch of rt.metal's rt_main (tools/rt_glue.py), a thread per launch id. The kernel reads the shader
// binding table where the engine wrote it (the regions' device addresses): the raygen record's group picks the
// raygen, hits and misses find theirs the Vulkan way. What the kernel is given:
//   buffer 0   every module's argument buffers: 8 addresses a module, the bound sets encoded in that module's layout
//   buffer 1   RtCtx: the table regions, the launch size
//   buffer 2   the pipeline's groups: {closest hit, any hit, general} module indices
uint64_t rn_rt_set(void *enc, const RnShaderInfo *si, uint32_t s, RnSet *set);   // rn_draw.m
typedef struct RtCtx { uint64_t raygen, miss, miss_stride, hit, hit_stride; uint32_t size_x, size_y, size_z, ngroup; } RtCtx;   // rt.metal's

static int module_index(RnShader *s) {
    RnShaderInfo *si = s ? rn_shader_info(s->hash) : NULL;
    return si ? si->rt_index - 1 : -1;
}
// the pipeline's group table for rt.metal: per group {closest hit, any hit, general, 0} module indices, -1 none
static id<MTLBuffer> group_table(RnRtPipeline *rp) {
    static NSMapTable *tables; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!tables) tables = [NSMapTable mapTableWithKeyOptions:NSPointerFunctionsOpaqueMemory | NSPointerFunctionsOpaquePersonality
                                                valueOptions:NSPointerFunctionsStrongMemory];
    id<MTLBuffer> b = [tables objectForKey:(__bridge id)(void *)rp];
    if (!b) {
        int32_t *t = calloc(rp->ngroup ? rp->ngroup : 1, 16);
        #define MOD(i) ((i) < rp->nstage ? module_index(rp->shader[i]) : -1)
        for (uint32_t g = 0; g < rp->ngroup; g++) {
            RnRtGroup *G = &rp->group[g];
            t[4 * g] = MOD(G->closest); t[4 * g + 1] = MOD(G->any); t[4 * g + 2] = MOD(G->general); t[4 * g + 3] = 0;
        }
        #undef MOD
        b = [dev() newBufferWithBytes:t length:(rp->ngroup ? rp->ngroup : 1) * 16 options:MTLResourceStorageModeShared];
        rn_resident((__bridge void *)b, true);
        free(t);
        [tables setObject:b forKey:(__bridge id)(void *)rp];
    }
    pthread_mutex_unlock(&mu);
    return b;
}
// The ray tracing kernels (rt.metal's rt_main: a raygen, the intersection loop, one shared copy of the hit / miss
// shaders), one for each raygen module: compiled when the engine creates its pipeline (some seconds each the first time,
// macOS keeps them), nil until ready. (Visible function tables page-fault when called from a ray query kernel, so
// everything is in the kernel.) One kernel for all raygens would do, but the driver reserves a kernel's worst case of
// private memory for every thread the GPU can hold: 2.9 GB for that one on a 30-core M3 Max, 0.9 GB for one of these.
enum { RT_KERNELS = 256 };
static void *rt_pso[RT_KERNELS];   // id<MTLComputePipelineState> by module index, retained once ready (published last)
static void *rt_which_pso;         // rt.metal's rt_which
static void rt_kernels_start(const RnRtPipeline *rp) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static bool started[RT_KERNELS];
    if (!rn_rt_modules()) { RN_LOG("rt: no ray tracing modules in the shader library (make shaders)\n"); return; }
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        id<MTLFunction> f = (__bridge_transfer id<MTLFunction>)rn_library_function("rt_which");
        NSError *e = nil;
        id<MTLComputePipelineState> p = f ? [dev() newComputePipelineStateWithFunction:f error:&e] : nil;
        if (p) rt_which_pso = (void *)CFBridgingRetain(p);
        else RN_LOG("rt: no rt_which: %s\n", f ? e.localizedDescription.UTF8String : "not in the shader library (make shaders)");
    });
    for (uint32_t i = 0; i < rp->nstage; i++) {
        RnShaderInfo *si = rp->shader[i] ? rn_shader_info(rp->shader[i]->hash) : NULL;
        if (!si || !si->rt_raygen || si->rt_index < 1 || si->rt_index > RT_KERNELS) continue;
        int k = si->rt_index - 1;
        pthread_mutex_lock(&mu); bool was = started[k]; started[k] = true; pthread_mutex_unlock(&mu);
        if (was) continue;
        id<MTLFunction> main = (__bridge_transfer id<MTLFunction>)rn_library_function_int("rt_main", 65000, k);
        if (!main) continue;
        MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = main;
        uint64_t t0 = rn_now();
        [dev() newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone
                                   completionHandler:^(id<MTLComputePipelineState> p, MTLComputePipelineReflection *r, NSError *e) {
            if (!p) { RN_LOG("rt: ray tracing kernel %d failed: %s\n", k, e.localizedDescription.UTF8String); return; }
            __atomic_store_n(&rt_pso[k], (void *)CFBridgingRetain(p), __ATOMIC_RELEASE);
            RN_LOG("rt: ray tracing kernel %d ready in %.1f s\n", k, (rn_now() - t0) / 1e9);
        }];
    }
}
// Which raygen a trace runs is in the shader binding table, in GPU memory. rt_which reads it for the CPU ahead of every
// trace: into this address's word, read when the next trace of the address is recorded. The first traces of an address
// are left out (nothing is known yet), and a record that changes costs the traces until its word does (the kernel
// checks the record itself: another raygen's does nothing).
enum { RT_WORDS = 1024 };
static id<MTLBuffer> which_buf;
static int which_word(uint64_t addr) {   // the address's word, made if new
    static uint64_t key[RT_WORDS]; static uint32_t n, next; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!which_buf) {
        which_buf = [dev() newBufferWithLength:RT_WORDS * 4 options:MTLResourceStorageModeShared];
        memset(rn_contents(which_buf), 0, RT_WORDS * 4);
        rn_resident((__bridge void *)which_buf, true);
    }
    int at = -1;
    for (uint32_t i = 0; i < n && at < 0; i++) if (key[i] == addr) at = (int)i;
    if (at < 0) {
        if (n < RT_WORDS) at = (int)n++; else { at = (int)next; next = (next + 1) % RT_WORDS; }   // (full: the oldest one's)
        key[at] = addr; (((_Atomic uint32_t *)rn_contents(which_buf)))[at] = 0;
        static int said; if (said++ < 60) RN_LOG("rt: raygen record %d at 0x%llx\n", at, (unsigned long long)addr);
    }
    pthread_mutex_unlock(&mu);
    return at;
}

void I_vulkan_1_dll_vkCmdTraceRaysKHR(CPU *c) {
    RnCmd *cmd = PTR(A0);
    if (cmd) rn_trail(cmd, "(trace rays)");
    if (rn_dry()) return;
    { static int skip = -1; if (skip < 0) skip = getenv("RT_RN_NO_TRACE") != NULL; if (skip) return; }   // (debugging: what the rays cost)
    const VkStridedDeviceAddressRegionKHR *rg_ = PTR(A1), *ms_ = PTR(A2), *ht_ = PTR(A3);
    // (the table may be a sparse buffer whose address is one of ours: rn_addr_real)
    VkStridedDeviceAddressRegionKHR rgv = {0}, msv = {0}, htv = {0}, *rg = rg_ ? &rgv : NULL, *ms = ms_ ? &msv : NULL, *ht = ht_ ? &htv : NULL;
    if (rg_) { rgv = *rg_; rgv.deviceAddress = rn_addr_real(rgv.deviceAddress); }
    if (ms_) { msv = *ms_; msv.deviceAddress = rn_addr_real(msv.deviceAddress); }
    if (ht_) { htv = *ht_; htv.deviceAddress = rn_addr_real(htv.deviceAddress); }
    uint32_t w = (uint32_t)AN(5), h = (uint32_t)AN(6), d = (uint32_t)AN(7);   // AN(4): the callable region (no callables)
    RnRtPipeline *rp = cmd ? cmd->rt_pipe : NULL;
    if (!cmd || !cmd->mtl || !rp || rp->magic != RT_MAGIC || !rg || !rg->deviceAddress || !w || !h || !d) {
        static int said; if (said++ < 10) RN_LOG("rt: trace skipped: cmd %p pipeline %p, %ux%ux%u\n", (void *)cmd, (void *)rp, w, h, d);
        return;
    }
    // every acceleration structure in the bound sets has to hold a build: tracing an empty one hangs the GPU
    pthread_mutex_lock(&rt_mu);
    bool ready = true;
    for (uint32_t s = 0; s < 8 && ready; s++) {
        RnSet *set = cmd->rt_sets[s];
        for (uint32_t k = 0; set && k < set->nslot && ready; k++) {
            if (set->slot[k].type != VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) continue;
            RnAccel *a = set->slot[k].obj;
            ready = a && a->slot && a->slot->mtl && a->slot->built;
        }
    }
    pthread_mutex_unlock(&rt_mu);
    int nmod = rn_rt_modules();
    if (!ready || !rt_which_pso || !nmod) {
        static int said; if (said++ < 5) RN_LOG("rt: trace skipped: %s\n", !ready ? "a bound acceleration structure holds no build yet" : "no ray tracing kernels");
        return;
    }
    @autoreleasepool {
        // a compute pass after everything this command buffer and the queue did before (the builds, the passes that
        // wrote what the hit shaders read)
        if ((cmd->enc || cmd->pend_rp) && cmd->enc_kind != RN_ENC_COMPUTE) rn_enc_end(cmd);
        if (!cmd->enc) {
            cmd->enc = rn_cb_encoder(cmd->mtl, RN_ENC_COMPUTE, nil, cmd->at); cmd->enc_kind = RN_ENC_COMPUTE;
            rn_clamp_reset(cmd);
            cmd->beside = false;   // (rays: it waits for everything)
            rn_order_begin(cmd->enc, RN_ENC_COMPUTE);
        } else { rn_count_site(7); rn_enc_barrier(cmd->enc, RN_ENC_COMPUTE); rn_order_structures(cmd, 1u << RN_COMP); rn_enc_after_queue(cmd->enc); }
        cmd->comp_dirty = true;   // (the engine's next barrier is encoded: rn_cmd_barrier)
        id<MTLComputeCommandEncoder> e = RN_OBJ(id<MTLComputeCommandEncoder>, cmd->enc);
        RtCtx ctx = {rg->deviceAddress, ms ? ms->deviceAddress : 0, ms ? ms->stride : 0, ht ? ht->deviceAddress : 0, ht ? ht->stride : 0, w, h, d, rp->ngroup};
        int word = which_word(rg->deviceAddress);
        [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)rt_which_pso];
        rn_bind_bytes((__bridge void *)e, cmd->at, RN_COMP, &ctx, sizeof ctx, 1);
        rn_bind_buffer((__bridge void *)e, cmd->at, RN_COMP, which_buf, 4 * word, 2);
        rn_resident_commit();
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        uint32_t group = (((_Atomic uint32_t *)rn_contents(which_buf)))[word];
        int raygen = group && group <= rp->ngroup && rp->group[group - 1].general < rp->nstage ? module_index(rp->shader[rp->group[group - 1].general]) : -1;
        id<MTLComputePipelineState> pso = raygen >= 0 && raygen < RT_KERNELS ? (__bridge id<MTLComputePipelineState>)__atomic_load_n(&rt_pso[raygen], __ATOMIC_ACQUIRE) : nil;
        if (!pso) {
            static _Atomic int said; if (said++ < 40) RN_LOG("rt: trace left out: %s (%ux%ux%u, record %d)\n", raygen < 0 ? "its raygen is not known yet" : "its kernel is not ready", w, h, d, word);
            return;
        }
        { static _Atomic uint32_t seen[RT_KERNELS]; if (!seen[raygen]++) RN_LOG("rt: raygen %d traced, %ux%ux%u\n", raygen, w, h, d); }
        // each of the pipeline's modules gets the bound sets in its own layout (a module shared by stages: once)
        uint8_t *cpu; uint64_t table = rn_ring_gpu((uint32_t)nmod * 64, &cpu);
        memset(cpu, 0, (size_t)nmod * 64);
        uint64_t *slots = (uint64_t *)cpu;
        bool *done = calloc((size_t)nmod, 1);
        for (uint32_t i = 0; i < rp->nstage; i++) {
            RnShaderInfo *si = rp->shader[i] ? rn_shader_info(rp->shader[i]->hash) : NULL;
            if (!si || !si->rt_index || (int)si->rt_index > nmod || done[si->rt_index - 1]) continue;
            done[si->rt_index - 1] = true;
            for (uint32_t s = 0; s < 7; s++)   // (set 7 is the record: the kernel passes its address)
                slots[(si->rt_index - 1) * 8 + s] = rn_rt_set((__bridge void *)e, si, s, cmd->rt_sets[s]);
        }
        free(done);
        id<MTLBuffer> ring = (__bridge id<MTLBuffer>)rn_ring_buffer();
        [e setComputePipelineState:pso];
        rn_bind_buffer((__bridge void *)e, cmd->at, RN_COMP, ring, table - ring.gpuAddress, 0);
        rn_bind_bytes((__bridge void *)e, cmd->at, RN_COMP, &ctx, sizeof ctx, 1);
        rn_bind_buffer((__bridge void *)e, cmd->at, RN_COMP, group_table(rp), 0, 2);
        rn_resident_commit();
        NSUInteger tw = MIN(pso.threadExecutionWidth, 8), th = MAX(1, MIN(pso.maxTotalThreadsPerThreadgroup / tw, 8));
        [e dispatchThreads:MTLSizeMake(w, h, d) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    }
    static uint64_t traces;
    if (traces++ % 6000 == 0) RN_LOG("rt: %llu traces, this one %ux%ux%u\n", (unsigned long long)traces, w, h, d);
}
