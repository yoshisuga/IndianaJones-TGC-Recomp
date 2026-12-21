// Query pools: the engine's GPU timestamps (the performance overlay's GPU times, dynamic resolution's GPU load).
// Metal has no timestamp command inside a command buffer on Apple GPUs short of counter sample buffers at encoder
// boundaries, so a timestamp takes its command buffer's start (top-of-pipe writes, the usual "begin") or end (any
// later stage) on the GPU-busy clock (rn_frame.m: execution time summed, idle gaps left out), when it completes. The engine commits all of a
// frame's command buffers together at submit (rn_frame.m), so begin..end spans the frame's GPU work.
// Values are nanoseconds (timestampPeriod 1, rn_device.m). Other query types read 0.
#import <Metal/Metal.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"

typedef struct RnQueryPool {
    VkQueryType type;
    uint32_t n;
    _Atomic uint64_t *val;
    _Atomic uint8_t *avail;   // 0 not written since reset, 1 available, 2 written, its command buffer not done yet
} RnQueryPool;

// vkCreateQueryPool(device, VkQueryPoolCreateInfo*, alloc, *pool)
void I_vulkan_1_dll_vkCreateQueryPool(CPU *c) {
    const VkQueryPoolCreateInfo *ci = PTR(A1);
    RnQueryPool *p = calloc(1, sizeof *p);
    p->type = ci->queryType; p->n = ci->queryCount;
    RN_LOG("query pool %p: type %d, %u queries\n", (void *)p, ci->queryType, ci->queryCount);
    p->val = calloc(p->n ? p->n : 1, sizeof *p->val);
    p->avail = calloc(p->n ? p->n : 1, sizeof *p->avail);
    *(uint64_t *)PTR(A3) = RN_TOKEN(p);
    RET(VK_SUCCESS);
}
// vkDestroyQueryPool(device, pool, alloc): completion handlers may still write into it, so it is kept (pools are few)
void I_vulkan_1_dll_vkDestroyQueryPool(CPU *c) { (void)c; }

// vkCmdResetQueryPool(cmd, pool, first, count)
void I_vulkan_1_dll_vkCmdResetQueryPool(CPU *c) {
    RnQueryPool *p = PTR(A1); uint32_t first = (uint32_t)A2, count = (uint32_t)A3;
    if (!p) return;
    for (uint32_t i = first; i < first + count && i < p->n; i++) p->avail[i] = 0;
}

// vkCmdWriteTimestamp(cmd, stage, pool, query)
void I_vulkan_1_dll_vkCmdWriteTimestamp(CPU *c) {
    RnCmd *cmd = PTR(A0); RnQueryPool *p = PTR(A2); uint32_t q = (uint32_t)A3;
    bool start = (uint32_t)A1 == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    { static _Atomic int said; if (said++ < 12) RN_LOG("query: timestamp pool %p #%u stage 0x%x cmd %p (open %d)\n", (void *)p, q, (uint32_t)A1, (void *)cmd, cmd && cmd->mtl); }
    if (!p || q >= p->n) return;
    p->avail[q] = 2;
    if (!cmd || !cmd->mtl) { p->val[q] = 0; p->avail[q] = 1; return; }
    RnGpuSpan *span = cmd->span;   // freed by a handler added at close, after this one
    rn_cb_done(cmd->mtl, ^(double s0, double e0, NSError *err) {
        p->val[q] = span ? (start ? span->start : span->end) : (uint64_t)((start ? s0 : e0) * 1e9);
        p->avail[q] = 1;
    });
}

// vkGetQueryPoolResults(device, pool, first, count, dataSize, pData, stride, flags)
void I_vulkan_1_dll_vkGetQueryPoolResults(CPU *c) {
    RnQueryPool *p = PTR(A1); uint32_t first = (uint32_t)A2, count = (uint32_t)A3;
    uint64_t size = AN(4), data = AN(5), stride = AN(6); uint32_t flags = (uint32_t)AN(7);   // AN(n): argument n
    { static _Atomic int said; if (said++ < 12) RN_LOG("query: get results pool %p #%u+%u size %llu stride %llu flags 0x%x (avail %d val %llu)\n", (void *)p, first, count,
        (unsigned long long)size, (unsigned long long)stride, flags, p && first < p->n ? p->avail[first] : -1, p && first < p->n ? (unsigned long long)p->val[first] : 0ull); }
    if (!p) { RET(VK_SUCCESS); return; }
    bool b64 = flags & VK_QUERY_RESULT_64_BIT, wait = flags & VK_QUERY_RESULT_WAIT_BIT;
    bool with_avail = flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT, partial = flags & VK_QUERY_RESULT_PARTIAL_BIT;
    uint32_t w = b64 ? 8 : 4;
    VkResult r = VK_SUCCESS;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t q = first + i;
        uint64_t at = data + stride * i;
        if (stride * i + w * (with_avail ? 2 : 1) > size) break;
        bool ok = q < p->n && p->avail[q] == 1;
        if (!ok && wait && q < p->n && p->avail[q] == 2) {   // written, the GPU not done yet: at most ~100 ms
            uint64_t t0_w = rn_now();
            for (int k = 0; k < 1000 && p->avail[q] == 2; k++) { struct timespec ts = {0, 100000}; nanosleep(&ts, NULL); }
            rn_wait_add(RN_WAIT_QUERY, rn_now() - t0_w);
            ok = p->avail[q] == 1;
        }
        uint64_t v = ok && (p->type == VK_QUERY_TYPE_TIMESTAMP || (uint32_t)p->type == 1000150000u || (uint32_t)p->type == 1000150001u) ? p->val[q] : 0;   // (acceleration structure sizes: rn_query_set)
        if (ok || partial) { if (b64) wr64(at, v); else wr32(at, (uint32_t)v); }
        if (with_avail) { if (b64) wr64(at + 8, ok); else wr32(at + 4, ok); }
        if (!ok) r = VK_NOT_READY;
    }
    RET(r);
}

// vkCmdCopyQueryPoolResults(cmd, pool, first, count, dstBuffer, dstOffset, stride, flags): the engine copies the
// results into a buffer it reads back later. The timestamps are known only once their command buffers complete, so
// the copy happens when this command buffer completes (the earlier ones on the queue have by then), on the CPU.
void I_vulkan_1_dll_vkCmdCopyQueryPoolResults(CPU *c) {
    RnCmd *cmd = PTR(A0); RnQueryPool *p = PTR(A1); uint32_t first = (uint32_t)A2, count = (uint32_t)A3;
    RnBuffer *dst = PTR(AN(4)); uint64_t off = AN(5), stride = AN(6); uint32_t flags = (uint32_t)AN(7);
    { static _Atomic int said; if (said++ < 12) RN_LOG("query: copy pool %p #%u+%u to buffer %p (+0x%llx, map %p) stride %llu flags 0x%x\n", (void *)p, first, count, (void *)dst,
        (unsigned long long)off, dst && dst->mem ? dst->mem->map : NULL, (unsigned long long)stride, flags); }
    if (!p || !dst || !dst->mem || !dst->mem->map) {
        static int said; if (said++ < 4) RN_LOG("query copy: destination not CPU-visible, skipped\n");
        return;
    }
    uint8_t *base = (uint8_t *)dst->mem->map + dst->offset + off;
    void (^copy)(void) = ^{
        bool b64 = flags & VK_QUERY_RESULT_64_BIT, with_avail = flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
        for (uint32_t i = 0; i < count && first + i < p->n; i++) {
            uint32_t q = first + i; bool ok = p->avail[q] == 1;
            uint64_t v = ok && (p->type == VK_QUERY_TYPE_TIMESTAMP || (uint32_t)p->type == 1000150000u || (uint32_t)p->type == 1000150001u) ? p->val[q] : 0;   // (acceleration structure sizes: rn_query_set)
            uint8_t *at = base + stride * i;
            if (ok || (flags & VK_QUERY_RESULT_PARTIAL_BIT)) { if (b64) memcpy(at, &v, 8); else { uint32_t v32 = (uint32_t)v; memcpy(at, &v32, 4); } }
            if (with_avail) { if (b64) { uint64_t a = ok; memcpy(at + 8, &a, 8); } else { uint32_t a = ok; memcpy(at + 4, &a, 4); } }
        }
    };
    if (cmd && cmd->mtl) rn_cb_done(cmd->mtl, ^(double s0, double e0, NSError *err) { copy(); });
    else copy();
}

// rn_rt.m: a value known on the CPU at record time (acceleration structure sizes), available at once
void rn_query_set(void *pool, uint32_t i, uint64_t v) {
    RnQueryPool *p = pool;
    if (!p || i >= p->n) return;
    p->val[i] = v; p->avail[i] = 1;
}
