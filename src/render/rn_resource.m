#include <pthread.h>
#include <stdatomic.h>
// Memory, buffers, command pools / buffers (as objects), fences and semaphores.
//
// Memory (Apple GPUs: unified memory):
//   RN_MEM_SHARED / RN_MEM_CACHED   one shared MTLBuffer; vkMapMemory hands the engine its contents (guest pointers are
//                                   host pointers), so uploads are the engine's own memcpys, with nothing to flush
//   RN_MEM_PRIVATE                  a placement MTLHeap: buffers and images the engine binds at offsets in one allocation
//                                   are placed at those offsets, so the aliasing its transient targets rely on is real
// A VkBuffer is an MTLBuffer and an offset: the shared allocation's buffer (offset = bind offset), or a buffer placed in
// the heap (offset 0).
//
// Fences and semaphores are MTLSharedEvents. A submission signals value v on its command buffer; a fence is signaled
// when the event reaches the value of its last submission.
#import <Metal/Metal.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"

int rn_sparse_index(void *mtl);
// ---------------- memory ----------------
// Sparse buffers (the engine's geometry, staging and shader binding table pools, 1.8 GB of address space in a level):
// Metal 4 placement sparse buffers, whose pages are the engine's own memory where it binds some (vkQueueBindSparse)
// and a page of zeros of its own everywhere else. So every address in them is real memory: an unmapped page faults the
// GPU, which Vulkan's don't. Its own: the engine writes to pages of its shader binding table pool it hasn't bound (copies
// of hit group records, as characters stream in), and that write lands in the page; shared, every other buffer's unbound
// addresses read it back, the culling pass's geometry among them, and the draws it makes are garbage (the flashing). RT_RN_SPARSE_WHOLE=1: backed whole by memory of ours instead, next to the engine's, which
// then goes unused.
typedef struct { void *mtl; uint64_t pages; RnMemory **mem; uint64_t *at; } SparseMap;   // mem: the memory bound at each page, or NULL; at: its page there
static SparseMap sparse_maps[16];
int rn_nsparse;
static void *sparse_zero;   // id<MTLHeap>: the pages of zeros, one for each sparse buffer (sparse_maps[i] has page i)
static _Atomic int64_t sparse_bound;   // pages of the engine's memory mapped now
static pthread_mutex_t sparse_mu = PTHREAD_MUTEX_INITIALIZER;
static SparseMap *sparse_map(void *mtl) {
    for (int i = 0; i < 16; i++) if (sparse_maps[i].mtl == mtl) return &sparse_maps[i];
    return NULL;
}
// logs a use of pages the engine hasn't bound: what is written there lands in the shared page or is lost
__thread struct RnCmd *rn_sparse_cmd;
// (debugging) copies recorded into pages not bound yet: whether the bind comes before their command buffer is submitted
static struct { int bi; uint64_t page; RnCmd *cmd; uint64_t submits; double t; bool on; } watch[256]; static uint32_t nwatch;
static void watch_bound(SparseMap *s, uint64_t first, uint64_t count) {   // under sparse_mu
    static int said; int bi = (int)(s - sparse_maps);
    for (uint32_t i = 0; i < 256; i++) {
        if (!watch[i].on || watch[i].bi != bi || watch[i].page < first || watch[i].page >= first + count) continue;
        watch[i].on = false;
        bool late = watch[i].cmd->submits != watch[i].submits;
        if (said++ < 40) RN_LOG("sparse: page %llu of buffer %d bound %.1f ms after a copy into it was recorded: %s\n", (unsigned long long)watch[i].page, bi,
                                (rn_now() / 1e9 - watch[i].t) * 1e3, late ? "TOO LATE, its command buffer was already submitted" : "in time (not submitted yet)");
    }
}
void rn_sparse_check_(void *mtl, uint64_t off, uint64_t size, const char *what) {
    static _Atomic int said;
    static _Atomic uint64_t misses[16], bytes[16]; static _Atomic uint64_t last_log;
    if (!mtl || !size || !sparse_map(mtl)) return;
    {   // totals per buffer, every 5 seconds when they changed (debugging)
        pthread_mutex_lock(&sparse_mu);
        SparseMap *m = sparse_map(mtl);
        if (m && !(off == 0 && size >= m->pages * RN_SPARSE_PAGE)) {
            uint64_t p0 = off / RN_SPARSE_PAGE, p1 = MIN((off + size - 1) / RN_SPARSE_PAGE, m->pages - 1); bool miss = false;
            for (uint64_t p = p0; p <= p1 && !miss; p++) miss = !m->mem[p];
            int bi = (int)(m - sparse_maps);
            if (miss && bi != 0 && rn_sparse_cmd) { uint64_t p = p0; while (p <= p1 && m->mem[p]) p++;
                uint32_t w = nwatch++ % 256; watch[w].bi = bi; watch[w].page = p; watch[w].cmd = rn_sparse_cmd; watch[w].submits = rn_sparse_cmd->submits; watch[w].t = rn_now() / 1e9; watch[w].on = true; }
            if (miss && bi != 0 && misses[bi] == 2) {   // (debugging) the buffer, and its bound pages around there
                uint64_t p = off / RN_SPARSE_PAGE, lo = p > 64 ? p - 64 : 0, hi = MIN(p + 64, m->pages); char runs[512]; int at = 0; uint64_t nb = 0;
                for (uint64_t q = 0; q < m->pages; q++) nb += m->mem[q] != NULL;
                for (uint64_t q = lo; q < hi && at < 480; q++) if (m->mem[q] && (q == lo || !m->mem[q - 1])) { uint64_t e = q; while (e + 1 < hi && m->mem[e + 1]) e++; at += snprintf(runs + at, sizeof runs - at, " %llu-%llu", (unsigned long long)q, (unsigned long long)e); }
                runs[at] = 0;
                RN_LOG("sparse: buffer %d is %llu pages (%llu bound); %s writes page %llu (0x%llx + 0x%llx); bound pages within 64 of it:%s\n", bi, (unsigned long long)m->pages,
                       (unsigned long long)nb, what, (unsigned long long)p, (unsigned long long)off, (unsigned long long)size, at ? runs : " none");
            }
            if (miss && bi != 0) { misses[bi]++; bytes[bi] += size;
                uint64_t now = rn_now(), was = last_log;
                if (now - was > 5000000000ull && atomic_compare_exchange_strong(&last_log, &was, now))
                    RN_LOG("sparse: t=%.1f uses of unbound pages so far (not buffer 0): %s at 0x%llx + 0x%llx in buffer %d; buffer 1 %llu (%llu KB), 2 %llu (%llu KB), 3 %llu, 4 %llu, 5 %llu\n",
                           now / 1e9, what, (unsigned long long)off, (unsigned long long)size, bi, (unsigned long long)misses[1], (unsigned long long)(bytes[1] >> 10),
                           (unsigned long long)misses[2], (unsigned long long)(bytes[2] >> 10), (unsigned long long)misses[3], (unsigned long long)misses[4], (unsigned long long)misses[5]); }
        }
        pthread_mutex_unlock(&sparse_mu);
    }
    if (said >= 100) return;
    pthread_mutex_lock(&sparse_mu);
    SparseMap *m = sparse_map(mtl);
    if (m && !(off == 0 && size >= m->pages * RN_SPARSE_PAGE)) {   // the whole buffer: the engine indexes into bound pages
        uint64_t p0 = off / RN_SPARSE_PAGE, p1 = MIN((off + size - 1) / RN_SPARSE_PAGE, m->pages - 1), miss = 0, first = 0;
        for (uint64_t p = p0; p <= p1; p++) if (!m->mem[p]) { if (!miss++) first = p; }
        if (miss && said++ < 100)
            RN_LOG("sparse: %s uses unbound pages of buffer %d: 0x%llx + 0x%llx (%llu of %llu pages unbound, first at 0x%llx)\n", what,
                   (int)(m - sparse_maps), (unsigned long long)off, (unsigned long long)size, (unsigned long long)miss,
                   (unsigned long long)(p1 - p0 + 1), (unsigned long long)(first * RN_SPARSE_PAGE));
    }
    pthread_mutex_unlock(&sparse_mu);
}
// (debugging, RT_RN_JUNK_SCAN=1) CPU-visible bytes copied into a sparse geometry buffer: words that look like the
// garbage of the bad draw records (0xAAAA....). Found there, the bad geometry comes from the CPU side.
// (debugging, RT_RN_TABLE_WATCH=1) the copies into the first 256 KB of sparse buffer 0 (the mesh table), kept in a ring
// for rn_table_copies to list where an entry went bad
typedef struct { double t; uint64_t off, size; uint32_t m7; bool gpu_src; const char *what; } TableCopy;
static TableCopy tcopy[4096]; static _Atomic uint64_t ntcopy;
void rn_table_copies(uint64_t entry_off, uint64_t entry_size, double since) {
    uint64_t n = ntcopy; int shown = 0;
    for (uint64_t i = n > 4096 ? n - 4096 : 0; i < n && shown < 8; i++) { TableCopy *c = &tcopy[i % 4096];
        if (c->t < since || c->off >= entry_off + entry_size || c->off + c->size <= entry_off) continue;
        shown++; RN_LOG("table watch:   t=%.2f %s 0x%llx + 0x%llx%s, its index count word 0x%08x\n", c->t, c->what, (unsigned long long)c->off, (unsigned long long)c->size,
                        c->gpu_src ? " (from GPU memory: not readable here)" : "", c->m7); }
    if (!shown) RN_LOG("table watch:   no copy wrote it since t=%.2f\n", since);
}
void rn_junk_scan(const void *src, uint64_t size, void *dst_mtl, uint64_t dst_off, const char *what) {
    static int on = -1, table = 0; static uint64_t watch = UINT64_MAX;
    if (on < 0) { on = getenv("RT_RN_JUNK_SCAN") != NULL; const char *w = getenv("RT_RN_WORD_WATCH"); if (w) { watch = strtoull(w, NULL, 16) & ~3ull; on = 1; }
                  table = getenv("RT_RN_TABLE_WATCH") != NULL; if (table) on = 1; }
    if (table && dst_mtl && dst_off < (256u << 10) && rn_sparse_index(dst_mtl) == 0) {
        uint64_t i = ntcopy++; TableCopy *c = &tcopy[i % 4096];
        uint64_t e0 = dst_off / 80 * 80 + 28;   // (the index count of the first entry it touches, if the copy holds it)
        c->t = rn_now() / 1e9; c->off = dst_off; c->size = size; c->gpu_src = !src; c->what = what;
        c->m7 = src && e0 >= dst_off && e0 + 4 <= dst_off + size ? ((const uint32_t *)src)[(e0 - dst_off) / 4] : 0;
    }
    if (watch != UINT64_MAX && dst_mtl && dst_off <= watch && watch + 4 <= dst_off + size) {
        static _Atomic int said; int bi = rn_sparse_index(dst_mtl);
        if (bi == 0 && said++ < 40) RN_LOG("word watch: t=%.1f %s writes the word: 0x%08x (copy at 0x%llx + 0x%llx)\n", rn_now() / 1e9, what,
                                          src ? ((const uint32_t *)src)[(watch - dst_off) / 4] : 0, (unsigned long long)dst_off, (unsigned long long)size);
    }
    if (!on || !src || !size || !dst_mtl || !getenv("RT_RN_JUNK_SCAN")) return;
    pthread_mutex_lock(&sparse_mu); SparseMap *m = sparse_map(dst_mtl); int bi = m ? (int)(m - sparse_maps) : -1; pthread_mutex_unlock(&sparse_mu);
    if (bi < 0 || bi > 2) return;
    const uint32_t *w = src; uint64_t n = size / 4, junk = 0, first = 0;
    for (uint64_t i = 0; i < n; i++) if ((w[i] >> 16) == 0xAAAA && !junk++) first = i;
    static _Atomic uint64_t copies, bytes, hits; static _Atomic int said;
    copies++; bytes += size;
    if (junk) { hits++; if (said++ < 60) { const uint32_t *q = w + (first & ~3ull);
        RN_LOG("junk scan: t=%.1f %s into geometry buffer %d at 0x%llx + 0x%llx: %llu words like 0xAAAA....; at 0x%llx: %08x %08x %08x %08x (so far %llu of %llu copies, %llu MB)\n",
               rn_now() / 1e9, what, bi, (unsigned long long)dst_off, (unsigned long long)size, (unsigned long long)junk, (unsigned long long)(first * 4), q[0], q[1], q[2], q[3],
               (unsigned long long)hits, (unsigned long long)copies, (unsigned long long)(bytes >> 20)); } }
    else if (copies % 20000 == 0) RN_LOG("junk scan: %llu copies into geometry buffers (%llu MB), %llu with such words\n", (unsigned long long)copies, (unsigned long long)(bytes >> 20), (unsigned long long)hits);
}
// (debugging) a buffer or image placed in memory whose pages a sparse buffer maps: both write the same bytes
void rn_sparse_overlap(RnMemory *mem, uint64_t off, uint64_t size, const char *what) {
    static _Atomic int said; static _Atomic uint64_t hits;
    if (!mem || !size || said >= 40 || !rn_nsparse) return;
    uint64_t p0 = off / RN_SPARSE_PAGE, p1 = (off + size - 1) / RN_SPARSE_PAGE;
    pthread_mutex_lock(&sparse_mu);
    for (int i = 0; i < 16; i++) { SparseMap *o = &sparse_maps[i]; if (!o->mtl || !o->at) continue;
        for (uint64_t p = 0; p < o->pages; p++) if (o->mem[p] == mem && o->at[p] >= p0 && o->at[p] <= p1) {
            hits++; if (said++ < 40) RN_LOG("sparse: ALIAS: %s placed at memory %p + 0x%llx (0x%llx bytes), whose page %llu buffer %d maps at page %llu (%llu so far)\n",
                what, (void *)mem, (unsigned long long)off, (unsigned long long)size, (unsigned long long)o->at[p], i, (unsigned long long)p, (unsigned long long)hits);
            i = 16; break; } }
    pthread_mutex_unlock(&sparse_mu);
}
void *rn_sparse_mtl(int i) { return i >= 0 && i < 16 ? sparse_maps[i].mtl : NULL; }   // (debugging) id<MTLBuffer> of sparse buffer i
int rn_sparse_index(void *mtl) {   // (debugging) which sparse buffer, -1 none
    if (!mtl) return -1;
    pthread_mutex_lock(&sparse_mu); SparseMap *m = sparse_map(mtl); int i = m ? (int)(m - sparse_maps) : -1; pthread_mutex_unlock(&sparse_mu);
    return i;
}
static bool rn_sparse(void) {
    static int on = -1;
    if (on < 0) {
        rn_mtl_init();   // (the queue the pages are mapped on)
        on = rn_mtl_queue4() && !getenv("RT_RN_SPARSE_WHOLE");
    }
    return on;
}
// The queue's mapping updates don't wait for the command buffers committed before them: a page taken away could still
// be written by one, and the write would land in the page of zeros. So an update that replaces the engine's memory
// comes after everything committed so far (the engine's own semaphores say no more than that on one queue).
static void sparse_after_queue(id<MTL4CommandQueue> q) {
    static id<MTLSharedEvent> event;
    static uint64_t value;
    if (!event) event = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newSharedEvent];
    value++;
    [q signalEvent:event value:value];
    [q waitForEvent:event value:value];
}
// pages [first, first + count) of a sparse buffer -> the engine's memory from 'at' (a page number in its heap), or the
// page of zeros (mem NULL). ordered: the caller's updates already come after the work committed before them.
// Under sparse_mu.
static void sparse_pages(SparseMap *s, uint64_t first, uint64_t count, RnMemory *mem, uint64_t at, bool *ordered) {
    id<MTL4CommandQueue> q = RN_OBJ(id<MTL4CommandQueue>, rn_mtl_queue4());
    id<MTLBuffer> b = RN_OBJ(id<MTLBuffer>, s->mtl);
    if (first >= s->pages) return;
    count = MIN(count, s->pages - first);
    bool replaces = false;
    if (mem && nwatch) watch_bound(s, first, count);
    {   // (debugging: when the engine takes pages back or moves them)
        uint64_t had = 0; for (uint64_t p = first; p < first + count; p++) had += s->mem[p] != NULL;
        static _Atomic uint64_t binds, unbinds, remaps; static _Atomic int said;
        if (!had) binds += count; else if (!mem) unbinds += had; else remaps += had;
        if (had && said++ < 60) RN_LOG("sparse: t=%.1f %s %llu of %llu pages of buffer %d at page %llu (so far %llu bound, %llu unbound, %llu moved)\n",
                                       rn_now() / 1e9, mem ? "remaps" : "unbinds", (unsigned long long)had, (unsigned long long)count, (int)(s - sparse_maps),
                                       (unsigned long long)first, (unsigned long long)binds, (unsigned long long)unbinds, (unsigned long long)remaps);
    }
    if (mem) {   // (debugging) that memory mapped at another page already: two addresses write the same bytes
        static _Atomic int said; static _Atomic uint64_t dups;
        for (int i = 0; i < 16 && said < 40; i++) { SparseMap *o = &sparse_maps[i]; if (!o->mtl || !o->at) continue;
            for (uint64_t p = 0; p < o->pages; p++) if (o->mem[p] == mem && o->at[p] >= at && o->at[p] < at + count && !(o == s && p - first == o->at[p] - at)) {
                dups++; if (said++ < 40) RN_LOG("sparse: ALIAS: buffer %d page %llu <- memory %p page %llu, which buffer %d page %llu already maps (%llu so far)\n",
                    (int)(s - sparse_maps), (unsigned long long)(first + (o->at[p] - at)), (void *)mem, (unsigned long long)o->at[p], i, (unsigned long long)p, (unsigned long long)dups);
                break; } }
    }
    for (uint64_t p = first; p < first + count; p++) {
        if (s->at) s->at[p] = mem ? at + (p - first) : 0;
        replaces |= s->mem[p] != NULL;
        sparse_bound += (mem != NULL) - (s->mem[p] != NULL);
        s->mem[p] = mem;
    }
    if (replaces && !*ordered) {
        sparse_after_queue(q);
        *ordered = true;
    }
    if (mem) {
        MTL4UpdateSparseBufferMappingOperation op = {
            .mode = MTLSparseTextureMappingModeMap, .bufferRange = NSMakeRange(first, count), .heapOffset = at };
        [q updateBufferMappings:b heap:RN_OBJ(id<MTLHeap>, rn_mem_heap_of(mem)) operations:&op count:1];
        return;
    }
    MTL4UpdateSparseBufferMappingOperation *ops = calloc(count, sizeof *ops);   // (the same page again and again: one each)
    for (uint64_t k = 0; k < count; k++) {
        ops[k] = (MTL4UpdateSparseBufferMappingOperation){
            .mode = MTLSparseTextureMappingModeMap, .bufferRange = NSMakeRange(first + k, 1), .heapOffset = 0 };
    }
    for (uint64_t k = 0; k < count; k++) ops[k].heapOffset = (NSUInteger)(s - sparse_maps);
    [q updateBufferMappings:b heap:RN_OBJ(id<MTLHeap>, sparse_zero) operations:ops count:count];
    free(ops);
}
// the page of zeros, cleared before anything can read it. Under sparse_mu.
static bool sparse_zero_page(id<MTLDevice> dev) {
    if (sparse_zero) return true;
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.storageMode = MTLStorageModePrivate;
    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    hd.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize64;
    hd.size = 16 * RN_SPARSE_PAGE;
    id<MTLHeap> h = [dev newHeapWithDescriptor:hd];
    id<MTLBuffer> all = [h newBufferWithLength:16 * RN_SPARSE_PAGE options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked offset:0];
    if (!all) return false;
    sparse_zero = RN_RETAIN(h);
    rn_resident(sparse_zero, true);
    rn_resident_commit();
    void *cb = rn_cb_new();
    id<MTL4ComputeCommandEncoder> e = (__bridge_transfer id<MTL4ComputeCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
    [e fillBuffer:all range:NSMakeRange(0, 16 * RN_SPARSE_PAGE) value:0];
    [e endEncoding];
    rn_cb_done(cb, ^(double start, double end, NSError *error) { (void)all; });   // (kept until the clear has run)
    rn_cb_commit(cb);
    return true;
}
// Reads the page of zeros back (every 60 frames, rn_frame.m) and logs it if something wrote there: a shader that writes
// to pages the engine hasn't bound, which no check on the CPU can see, and which every other unbound address then reads.
void rn_sparse_zero_check(void) {
    static id<MTLBuffer> zeros, back;
    static _Atomic int busy, said;
    if (!sparse_zero || said >= 10 || atomic_exchange(&busy, 1)) return;
    if (!back) {
        id<MTLDevice> dev = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        zeros = [RN_OBJ(id<MTLHeap>, sparse_zero) newBufferWithLength:16 * RN_SPARSE_PAGE options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked offset:0];
        back = [dev newBufferWithLength:16 * RN_SPARSE_PAGE options:MTLResourceStorageModeShared];
        rn_resident((__bridge void *)back, true);
        rn_resident_commit();
    }
    void *cb = rn_cb_new();
    id<MTL4ComputeCommandEncoder> e = (__bridge_transfer id<MTL4ComputeCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
    // (the writes came through other addresses of the same page: the caches have to be flushed for them to show here)
    [e barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
    [e copyFromBuffer:zeros sourceOffset:0 toBuffer:back destinationOffset:0 size:16 * RN_SPARSE_PAGE];
    [e endEncoding];
    rn_cb_done(cb, ^(double start, double end, NSError *error) {
        static uint32_t was[16];
        for (int pg = 0; pg < 16; pg++) {
            const uint32_t *w = ((const uint32_t *)rn_contents(back)) + pg * (RN_SPARSE_PAGE / 4);
            uint32_t first = 0, n = 0;
            for (uint32_t i = 0; i < RN_SPARSE_PAGE / 4; i++) if (w[i] && !n++) first = i;
            if (n != was[pg] && said++ < 10) RN_LOG("sparse: the page of zeros of buffer %d has %u words written, the first at 0x%x: %08x %08x %08x %08x\n", pg, n, first * 4,
                                                    w[first], w[MIN(first + 1, 16383u)], w[MIN(first + 2, 16383u)], w[MIN(first + 3, 16383u)]);
            was[pg] = n;
        }
        atomic_store(&busy, 0);
    });
    rn_cb_commit(cb);
}
// a sparse buffer with every page on the page of zeros; nil: no room for one
static id<MTLBuffer> sparse_buffer(id<MTLDevice> dev, uint64_t size, MTLResourceOptions options) {
    uint64_t length = (size + RN_SPARSE_PAGE - 1) & ~(uint64_t)(RN_SPARSE_PAGE - 1);
    id<MTLBuffer> b = nil;
    pthread_mutex_lock(&sparse_mu);
    SparseMap *s = sparse_map(NULL);
    if (s && sparse_zero_page(dev)) b = [dev newBufferWithLength:length options:options placementSparsePageSize:MTLSparsePageSize64];
    if (b) {
        rn_resident((__bridge void *)b, true);
        rn_resident_commit();
        s->pages = length / RN_SPARSE_PAGE;
        s->mem = calloc(s->pages, sizeof *s->mem); s->at = calloc(s->pages, sizeof *s->at);
        bool ordered = true;   // (nothing uses it yet)
        s->mtl = (__bridge void *)b;
        RN_LOG("sparse: buffer %d (%llu MB) at GPU 0x%llx\n", (int)(s - sparse_maps), (unsigned long long)(length >> 20), (unsigned long long)b.gpuAddress);
        rn_nsparse++;
        sparse_pages(s, 0, s->pages, NULL, 0, &ordered);
    }
    pthread_mutex_unlock(&sparse_mu);
    return b;
}
// memory the engine frees while its pages are still mapped somewhere: back to the page of zeros
static void sparse_forget(RnMemory *mem) {
    if (!rn_nsparse || !mem->heap) return;
    pthread_mutex_lock(&sparse_mu);
    bool ordered = false;
    for (int i = 0; i < 16; i++) {
        SparseMap *s = &sparse_maps[i];
        for (uint64_t p = 0; s->mtl && p < s->pages; p++) if (s->mem[p] == mem) sparse_pages(s, p, 1, NULL, 0, &ordered);
    }
    pthread_mutex_unlock(&sparse_mu);
}
// The address the engine gets for a sparse buffer whose Metal buffer is put off (rn_buffer_back): in a range no Metal
// address is in, turned into the real one where it is used (the shader binding table's, at vkCmdTraceRaysKHR).
#define RN_FAKE_BASE (1ull << 62)
static RnBuffer *fakes[16];
uint64_t rn_addr_real(uint64_t a) {
    if (a < RN_FAKE_BASE || a >= RN_FAKE_BASE + (16ull << 40)) return a;
    RnBuffer *b = fakes[(a - RN_FAKE_BASE) >> 40];
    return b && b->mtl ? RN_OBJ(id<MTLBuffer>, b->mtl).gpuAddress + (a & ((1ull << 40) - 1)) : 0;
}
static _Atomic uint64_t mem_total;
// memory, for the log (rn_mem_report): the engine's allocations by kind, what is placed in its heaps, our own textures
_Atomic int64_t rn_mem_heap, rn_mem_shared, rn_mem_placed_img, rn_mem_placed_buf, rn_mem_own_tex, rn_mem_own_buf;
void rn_mem_report(void) {
    RN_LOG("memory: engine heaps %.0f MB (images placed in them %.0f MB, buffers %.0f MB), engine shared %.0f MB, "
           "textures of our own %.0f MB, buffers of our own %.0f MB; %.0f MB of the heaps mapped in sparse buffers\n", rn_mem_heap / 1048576.0, rn_mem_placed_img / 1048576.0,
           rn_mem_placed_buf / 1048576.0, rn_mem_shared / 1048576.0, rn_mem_own_tex / 1048576.0, rn_mem_own_buf / 1048576.0,
           sparse_bound * (double)RN_SPARSE_PAGE / 1048576.0);
}

// Private memory gets its Metal heap when the first image, buffer or sparse page goes into it: the engine allocates some
// that nothing on Metal is ever placed in (its pool for acceleration structures: vkBindBufferMemory).
void *rn_mem_heap_of(RnMemory *m) {
    if (!m || m->type != RN_MEM_PRIVATE) return NULL;
    void *h = __atomic_load_n(&m->heap, __ATOMIC_ACQUIRE);
    if (h) return h;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!m->heap) {
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = m->size;
        if (rn_sparse()) hd.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize64;   // its pages may back a sparse buffer
        uint64_t t0 = rn_now();
        id<MTLHeap> made = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newHeapWithDescriptor:hd];
        rn_cost(RN_COST_HEAP, t0);
        if (made) {
            void *k = RN_RETAIN(made);
            rn_resident(k, true);
            rn_mem_heap += m->size;
            __atomic_store_n(&m->heap, k, __ATOMIC_RELEASE);
        } else RN_LOG("memory: no heap of %llu bytes\n", (unsigned long long)m->size);
    }
    h = m->heap;
    pthread_mutex_unlock(&mu);
    return h;
}
// vkAllocateMemory(device, VkMemoryAllocateInfo*, alloc, *memory)
RN_POOLED(I_vulkan_1_dll_vkAllocateMemory) {
    const VkMemoryAllocateInfo *ai = PTR(A1);
    id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    RnMemory *m = calloc(1, sizeof *m);
    m->size = ai->allocationSize; m->type = ai->memoryTypeIndex;
    if (m->type == RN_MEM_PRIVATE) {
        // (its heap is made when something is placed in it: rn_mem_heap_of)
    } else {
        id<MTLBuffer> b = [d newBufferWithLength:ai->allocationSize
                                         options:MTLResourceStorageModeShared |
                                                 (m->type == RN_MEM_SHARED ? MTLResourceCPUCacheModeWriteCombined : 0) |
                                                 MTLResourceHazardTrackingModeUntracked];
        if (!b) { free(m); RN_LOG("vkAllocateMemory: no buffer of %llu bytes\n", (unsigned long long)ai->allocationSize); RET(VK_ERROR_OUT_OF_DEVICE_MEMORY); return; }
        m->buffer = RN_RETAIN(b); m->map = rn_contents(b);
        { extern void rn_hunt_mem(RnMemory *, bool); rn_hunt_mem(m, true); }
        rn_resident(m->buffer, true);
    }
    uint64_t t = mem_total += ai->allocationSize;
    if (m->type != RN_MEM_PRIVATE) rn_mem_shared += ai->allocationSize;
    if (ai->allocationSize >= (32u << 20)) RN_LOG("memory: the engine allocates %llu MB, type %u\n", (unsigned long long)(ai->allocationSize >> 20), m->type);
    RN_TRACE("vkAllocateMemory: type %u, %llu bytes (total %.1f MiB)\n", m->type, (unsigned long long)ai->allocationSize, t / 1048576.0);
    *(uint64_t *)PTR(A3) = RN_TOKEN(m);
    RET(VK_SUCCESS);
}
// vkFreeMemory(device, memory, alloc)
RN_POOLED(I_vulkan_1_dll_vkFreeMemory) {
    RnMemory *m = PTR(A1);
    if (!m) return;
    rn_bind_log("-mem", m, m, 0, m->size);
    if (m->map) { extern void rn_hunt_mem(RnMemory *, bool); rn_hunt_mem(m, false); }
    mem_total -= m->size;
    sparse_forget(m);
    if (m->heap) rn_mem_heap -= m->size; else if (m->type != RN_MEM_PRIVATE) rn_mem_shared -= m->size;
    { extern void rn_bda_forget(void *); rn_bda_forget(m->buffer); }   // (its device addresses name nothing from here)
    rn_defer_retire(m->buffer); rn_defer_retire(m->heap);   // command buffers don't keep them alive
    free(m);
}
// vkMapMemory(device, memory, offset, size, flags, **data)
void I_vulkan_1_dll_vkMapMemory(CPU *c) {
    RnMemory *m = PTR(A1);
    if (!m || !m->map) { RET(VK_ERROR_MEMORY_MAP_FAILED); return; }
    *(uint64_t *)PTR(AN(5)) = (uint64_t)(uintptr_t)m->map + A2;
    RET(VK_SUCCESS);
}
void I_vulkan_1_dll_vkUnmapMemory(CPU *c) { }

// ---------------- buffers ----------------
// vkCreateBuffer(device, VkBufferCreateInfo*, alloc, *buffer)
RN_POOLED(I_vulkan_1_dll_vkCreateBuffer) {
    const VkBufferCreateInfo *ci = PTR(A1);
    RnBuffer *b = rn_pool_get(RN_POOL_BUFFER, sizeof *b);
    b->size = ci->size; b->usage = ci->usage;
    b->sparse_binding = (ci->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) != 0;
    if ((ci->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) && !getenv("RT_RN_NO_SPARSE")) {
        id<MTLDevice> dev = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        MTLResourceOptions o = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> mb = nil;
        if (rn_sparse()) mb = sparse_buffer(dev, ci->size, o);
        b->sparse = mb != nil;
        // Backed whole, a buffer costs its whole size once it is resident, bound or not: it becomes resident with
        // the engine's first bind into it (rn_buffer_back). The shader binding table (512 MB, made with ray tracing
        // off too and then never bound into) is only read through its address and written after a bind: its Metal
        // buffer is not even made before one of those.
        // Opt-in only (RT_RN_SPARSE_LATER=1): until that buffer exists the engine holds an address of our own for
        // it, which only the ray tracing code translates (rn_addr_real). id Tech 8 hands this buffer's address
        // (768 MB, storage + device address + binding table usage) to ordinary draw shaders in their push constants
        // (prezdraw reads its view constants through it): the made-up address faults the GPU. Made at once, the
        // address the engine gets is real.
        bool later = !mb && (ci->usage & VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR) && getenv("RT_RN_SPARSE_LATER");
        if (!mb && !later) mb = [dev newBufferWithLength:ci->size options:o];
        if (mb) { b->mtl = RN_RETAIN(mb); b->unres = !b->sparse; }
        // resident from the start (not at the engine's first bind): a shader that reads it before then would fault
        if (mb && b->unres && !later) { extern void rn_buffer_back(RnBuffer *); rn_buffer_back(b); }
        if (later) {   // (the engine asks for its address at once: one of our own until there is a buffer)
            b->unres = true;
            pthread_mutex_lock(&sparse_mu);
            for (int i = 0; i < 16; i++) if (!fakes[i]) { fakes[i] = b; b->fake = RN_FAKE_BASE + ((uint64_t)i << 40); break; }
            pthread_mutex_unlock(&sparse_mu);
            if (!b->fake) { later = false; mb = [dev newBufferWithLength:ci->size options:o]; if (mb) b->mtl = RN_RETAIN(mb); }
        }
        RN_LOG("vkCreateBuffer: sparse buffer of %llu MB %s (usage 0x%x)\n", (unsigned long long)(ci->size >> 20),
               later ? "made when the engine first uses it" : !mb ? "- FAILED" : b->sparse ? "on the engine's own memory, where it binds some" : "backed whole", ci->usage);
    }
    *(uint64_t *)PTR(A3) = RN_TOKEN(b);
    RET(VK_SUCCESS);
}
void rn_bda_forget(void *mtl);
// rn_objects.h: the pools of destroyed objects (each a stack of pointers, kept apart from the objects, which wait
// emptied: all zero)
static struct { void **obj; size_t n, cap; pthread_mutex_t mu; } pools[RN_POOLS] = {
    {.mu = PTHREAD_MUTEX_INITIALIZER}, {.mu = PTHREAD_MUTEX_INITIALIZER}, {.mu = PTHREAD_MUTEX_INITIALIZER}};
void *rn_pool_get(int kind, size_t size) {
    pthread_mutex_lock(&pools[kind].mu);
    void *o = pools[kind].n ? pools[kind].obj[--pools[kind].n] : NULL;
    pthread_mutex_unlock(&pools[kind].mu);
    return o ? o : calloc(1, size);
}
void rn_pool_put(int kind, void *obj, size_t size) {
    memset(obj, 0, size);
    pthread_mutex_lock(&pools[kind].mu);
    if (pools[kind].n == pools[kind].cap) {
        pools[kind].cap = pools[kind].cap ? pools[kind].cap * 2 : 4096;
        pools[kind].obj = realloc(pools[kind].obj, pools[kind].cap * sizeof *pools[kind].obj);
    }
    pools[kind].obj[pools[kind].n++] = obj;
    pthread_mutex_unlock(&pools[kind].mu);
}
RN_POOLED(I_vulkan_1_dll_vkDestroyBuffer) { RnBuffer *b = PTR(A1);
    if (b && b->placed) rn_bind_log("-buf", b, b->mem, b->heap_off, b->size);
    if (b) { extern void rn_ind_forget(RnBuffer *); rn_ind_forget(b); }
    if (b && b->fake) { pthread_mutex_lock(&sparse_mu); fakes[(b->fake - RN_FAKE_BASE) >> 40] = NULL; pthread_mutex_unlock(&sparse_mu); }
    if (b && b->placed && b->mtl) rn_mem_placed_buf -= b->size;
    if (b && !b->mem && b->mtl && !b->sparse && !b->unres && !b->as_only) rn_mem_own_buf -= RN_OBJ(id<MTLBuffer>, b->mtl).length;
    if (b && !b->mem && b->mtl && b->unres) { rn_bda_forget(b->mtl); rn_defer_release(b->mtl); b->mtl = NULL; }   // (never resident)
    if (b && b->sparse) { pthread_mutex_lock(&sparse_mu); SparseMap *m = sparse_map(b->mtl); if (m) { for (uint64_t p = 0; p < m->pages; p++) sparse_bound -= m->mem[p] != NULL; free(m->mem); *m = (SparseMap){0}; rn_nsparse--; } pthread_mutex_unlock(&sparse_mu); }
    if (b) { if (!b->mem && b->mtl) { rn_bda_forget(b->mtl); rn_defer_retire(b->mtl); b->mtl = NULL; } if (b->placed) rn_bda_forget(b->mtl); if (b->placed) { rn_defer_release(b->mtl); b->mtl = NULL; } else b->mtl = NULL; rn_pool_put(RN_POOL_BUFFER, b, sizeof *b); } }

// (debugging) RT_RN_BIND_LOG=path: every bind into an engine heap and every destroy, one line each
void rn_bind_log(const char *kind, void *obj, void *mem, uint64_t off, uint64_t size) {
    static FILE *f; static int on = -1; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    if (on < 0) { const char *e = getenv("RT_RN_BIND_LOG"); on = e != NULL; if (e) f = fopen(e, "w"); }
    if (!on || !f) return;
    pthread_mutex_lock(&mu);
    fprintf(f, "%.3f %s %p %p %llx %llx\n", rn_now() / 1e9, kind, obj, mem, (unsigned long long)off, (unsigned long long)size);
    fflush(f);
    pthread_mutex_unlock(&mu);
}
// vkGetBufferMemoryRequirements(device, buffer, VkMemoryRequirements*): any memory type; 256-byte alignment covers
// constant, storage and texel buffer offsets on Apple GPUs
void I_vulkan_1_dll_vkGetBufferMemoryRequirements(CPU *c) {
    RnBuffer *b = PTR(A1);
    VkMemoryRequirements *r = PTR(A2);
    r->size = (b->size + 255) & ~255ull;
    r->alignment = 256;
    r->memoryTypeBits = (1u << RN_MEM_TYPES) - 1;
    if (b->sparse_binding) {   // bound in whole pages: a sparse buffer's alignment is its page size, which id Tech 8
        // binds in (256-byte pages would take millions of binds), even where the buffer is backed whole
        r->size = (b->size + RN_SPARSE_PAGE - 1) & ~(uint64_t)(RN_SPARSE_PAGE - 1);
        r->alignment = RN_SPARSE_PAGE;
        if (b->sparse) r->memoryTypeBits = 1u << RN_MEM_PRIVATE;
    }
}
// vkBindBufferMemory(device, buffer, memory, offset)
RN_POOLED(I_vulkan_1_dll_vkBindBufferMemory) {
    RnBuffer *b = PTR(A1); RnMemory *m = PTR(A2); VkDeviceSize off = A3;
    // A buffer for acceleration structures and nothing else: ours are Metal's own objects (rn_rt.m), and all the engine
    // uses of the buffer is its address. So it gets addresses with no memory behind them (a sparse buffer nothing is
    // mapped into), and its memory no heap unless something else goes there too. RT_RN_AS_MEMORY=1: placed as any other
    enum { AS_ONLY = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT };
    static int as_memory = -1; if (as_memory < 0) as_memory = getenv("RT_RN_AS_MEMORY") != NULL;
    if (m->type == RN_MEM_PRIVATE && !as_memory && (b->usage & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR) && !(b->usage & ~(VkBufferUsageFlags)AS_ONLY)) {
        id<MTLBuffer> mb = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:(b->size + RN_SPARSE_PAGE - 1) & ~(uint64_t)(RN_SPARSE_PAGE - 1)
                                options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked placementSparsePageSize:MTLSparsePageSize64];
        if (mb) {
            b->mtl = RN_RETAIN(mb); b->offset = 0; b->heap_off = off; b->as_only = true;
            RN_LOG("buffer: %llu MB for acceleration structures at GPU 0x%llx: addresses only, no memory\n", (unsigned long long)(b->size >> 20), (unsigned long long)mb.gpuAddress);
            RET(VK_SUCCESS); return;
        }
    }
    b->mem = m;
    if (rn_mem_heap_of(m)) {
        id<MTLBuffer> mb = [RN_OBJ(id<MTLHeap>, m->heap) newBufferWithLength:b->size options:MTLResourceStorageModePrivate offset:off];
        if (!mb) { RN_LOG("vkBindBufferMemory: placing %llu bytes at %llu failed\n", (unsigned long long)b->size, (unsigned long long)off); RET(VK_ERROR_OUT_OF_DEVICE_MEMORY); return; }
        b->placed = true; b->mtl = RN_RETAIN(mb); b->offset = 0; b->heap_off = off; rn_mem_placed_buf += b->size;
        rn_bind_log("buf", b, m, off, b->size);
        rn_sparse_overlap(m, off, b->size, "a buffer");
        if (b->size >= (8u << 20)) { static _Atomic int said; if (said++ < 60) RN_LOG("buffer: %llu MB (usage 0x%x) at GPU 0x%llx (heap memory %p + 0x%llx)\n",
            (unsigned long long)(b->size >> 20), b->usage, (unsigned long long)mb.gpuAddress, (void *)m, (unsigned long long)off); }
    } else if (m->type == RN_MEM_PRIVATE) {   // (no memory left for its heap)
        RET(VK_ERROR_OUT_OF_DEVICE_MEMORY); return;
    } else {
        b->mtl = m->buffer; b->offset = off;   // borrowed: the memory owns it
    }
    RET(VK_SUCCESS);
}

// a sparse buffer backed whole is in use (the engine's first bind into it, or its address asked for): made if it was
// put off, and resident from here on
void rn_buffer_back(RnBuffer *b) {
    if (!b || !b->unres) return;
    pthread_mutex_lock(&sparse_mu);
    if (b->unres) {
        if (!b->mtl) {
            id<MTLBuffer> mb = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:b->size options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
            if (mb) b->mtl = RN_RETAIN(mb);
        }
        if (b->mtl) {
            b->unres = false; rn_resident(b->mtl, true); rn_resident_commit(); rn_mem_own_buf += RN_OBJ(id<MTLBuffer>, b->mtl).length;
            RN_LOG("sparse(whole): the %llu MB buffer is in use: resident now\n", (unsigned long long)(b->size >> 20));
        } else RN_LOG("sparse(whole): no memory for the %llu MB buffer\n", (unsigned long long)(b->size >> 20));
    }
    pthread_mutex_unlock(&sparse_mu);
}

// Buffer page binds become mapping updates on the Metal 4 queue, in order with the command buffers committed so far.
// The engine lists its binds in the transfer function and passes the same array to vkQueueBindSparse once that returns;
// rn_transfer_run makes them itself, ahead of its copies, and the call is left with nothing to do (bound_already).
static __thread const void *bound_already[4];
static void sparse_bind(const VkSparseBufferMemoryBindInfo *bb, uint32_t n) {
    id<MTL4CommandQueue> q = RN_OBJ(id<MTL4CommandQueue>, rn_mtl_queue4());
    static int said;
    bool ordered = false;   // (sparse_pages)
    for (uint32_t j = 0; j < n; j++) {
        RnBuffer *b = PTR((uint64_t)bb[j].buffer);
        const VkSparseMemoryBind *mb = PTR((uint64_t)(uintptr_t)bb[j].pBinds);
        for (uint32_t k = 0; k < bb[j].bindCount; k++) {
            RnMemory *m = PTR((uint64_t)mb[k].memory);
            if (b && !b->sparse && m) rn_buffer_back(b);
            if (b && !b->sparse) {   // debugging: what the engine binds into a sparse buffer we back whole
                static struct { void *b, *m; uint64_t r, mo, sz; } live[4096]; static uint32_t nl; static uint64_t nb, nun, nmoved, nrebound, nshared, bytes; static int lg;
                uint64_t r = mb[k].resourceOffset, sz = mb[k].size, mo = mb[k].memoryOffset;
                pthread_mutex_lock(&sparse_mu);
                bool moved = false, rebound = false;
                for (uint32_t t = 0; t < nl;) {
                    bool same_range = live[t].b == b && live[t].r < r + sz && r < live[t].r + live[t].sz;
                    bool same_mem = m && live[t].m == m && live[t].mo < mo + sz && mo < live[t].mo + live[t].sz;
                    if (same_mem && !(live[t].b == b && live[t].r - live[t].mo == r - mo)) moved = true;   // that memory was mapped elsewhere
                    if (same_range) { if (m && live[t].m && (live[t].m != m || live[t].r - live[t].mo != r - mo)) rebound = true; live[t] = live[--nl]; } else t++;
                }
                if (m) { if (nl < 4096) live[nl++] = (typeof(live[0])){b, m, r, mo, sz}; nb++; bytes += sz; nshared += m->type != RN_MEM_PRIVATE; } else nun++;
                nmoved += moved; nrebound += rebound;
                if (lg < 24 && (moved || rebound || !m || (m && m->type != RN_MEM_PRIVATE) || lg < 6)) { lg++;
                    RN_LOG("sparse(whole): buffer %p (%llu MB) %s 0x%llx + 0x%llx <- memory %p (%s, %llu MB) at 0x%llx%s%s\n", (void *)b, (unsigned long long)(b->size >> 20), m ? "bind" : "unbind",
                           (unsigned long long)r, (unsigned long long)sz, (void *)m, !m ? "-" : m->type == RN_MEM_PRIVATE ? "heap" : "shared/mapped", m ? (unsigned long long)(m->size >> 20) : 0, (unsigned long long)mo,
                           moved ? " MOVED (memory was mapped elsewhere)" : "", rebound ? " REBOUND (range had other memory)" : ""); }
                if ((nb + nun) % 500 == 0) RN_LOG("sparse(whole): %llu binds (%.1f MB, %llu of shared/mapped memory), %llu unbinds, %llu moved, %llu rebound; %u ranges live\n",
                    (unsigned long long)nb, bytes / 1048576.0, (unsigned long long)nshared, (unsigned long long)nun, (unsigned long long)nmoved, (unsigned long long)nrebound, nl);
                pthread_mutex_unlock(&sparse_mu);
            }
            if (!b || !b->sparse || !q) continue;   // backed whole: nothing to do
            uint64_t r = mb[k].resourceOffset, sz = mb[k].size, mo = mb[k].memoryOffset;
            if (r % RN_SPARSE_PAGE || mo % RN_SPARSE_PAGE || (m && m->type != RN_MEM_PRIVATE)) {
                if (said++ < 20) RN_LOG("vkQueueBindSparse: bind at 0x%llx (memory 0x%llx, type %u) not page aligned or not a heap: skipped\n",
                                        (unsigned long long)r, (unsigned long long)mo, m ? m->type : 99);
                continue;
            }
            pthread_mutex_lock(&sparse_mu);
            SparseMap *s = sparse_map(b->mtl);
            if (s && s->pages == 8192) { static int lg; if (lg++ < 120) RN_LOG("sparse: bind into buffer %d (8192 pages): page %llu + %llu <- %s %p at page %llu\n",
                (int)(s - sparse_maps), (unsigned long long)(r / RN_SPARSE_PAGE), (unsigned long long)((sz + RN_SPARSE_PAGE - 1) / RN_SPARSE_PAGE), m ? "memory" : "nothing", (void *)m, (unsigned long long)(mo / RN_SPARSE_PAGE)); }
            if (!s) { static int said; if (said++ < 10) RN_LOG("sparse: a bind into buffer %p, which has no page map: dropped\n", (void *)b); }
            if (s) sparse_pages(s, r / RN_SPARSE_PAGE, (sz + RN_SPARSE_PAGE - 1) / RN_SPARSE_PAGE, m, mo / RN_SPARSE_PAGE, &ordered);
            pthread_mutex_unlock(&sparse_mu);
        }
    }
}
static __thread uint32_t bound_n[4], bound_pages[4];   // (debugging) what was bound early, to compare with the engine's call
static uint32_t binds_pages(const VkSparseBufferMemoryBindInfo *bb, uint32_t n) {
    uint32_t t = 0; for (uint32_t j = 0; j < n; j++) t += bb[j].bindCount; return t;
}
void rn_sparse_bind(const void *binds, uint32_t n) {
    sparse_bind(binds, n);
    static __thread uint32_t next;
    bound_n[next % 4] = n; bound_pages[next % 4] = binds_pages(binds, n);
    bound_already[next++ % 4] = binds;
}

// vkQueueBindSparse(queue, count, VkBindSparseInfo*, fence). One queue: the semaphores need nothing.
RN_POOLED(I_vulkan_1_dll_vkQueueBindSparse) {
    uint32_t n = (uint32_t)A1; const VkBindSparseInfo *bi = PTR(A2); RnSync *f = PTR(A3);
    for (uint32_t i = 0; i < n; i++) {
        bool done = false;
        for (int k = 0; k < 4; k++) {
            if (!bi[i].pBufferBinds || bound_already[k] != (const void *)bi[i].pBufferBinds) continue;
            bound_already[k] = NULL;   // (the engine frees the array after the call)
            done = true;
            uint32_t pg = binds_pages(bi[i].pBufferBinds, bi[i].bufferBindCount);
            if (bi[i].bufferBindCount != bound_n[k] || pg != bound_pages[k]) { static _Atomic int said; if (said++ < 20)
                RN_LOG("vkQueueBindSparse: the engine's call has %u buffers / %u binds, the transfer bound %u / %u early: the rest would be skipped\n",
                       bi[i].bufferBindCount, pg, bound_n[k], bound_pages[k]); }
        }
        if (!done && bi[i].bufferBindCount) { static _Atomic int said; if (said++ < 10) RN_LOG("vkQueueBindSparse: %u buffers / %u binds the transfer didn't bind (applied now)\n",
                bi[i].bufferBindCount, binds_pages(bi[i].pBufferBinds, bi[i].bufferBindCount)); }
        if (!done) sparse_bind(bi[i].pBufferBinds, bi[i].bufferBindCount);
        if (bi[i].imageOpaqueBindCount || bi[i].imageBindCount) { static int si; if (!si++) RN_LOG("vkQueueBindSparse: image binds ignored\n"); }
    }
    if (f) { uint64_t v = ++f->next; rn_queue_signal(f->event, v); f->target = v; }
    RET(VK_SUCCESS);
}

// ---------------- command pools and buffers ----------------
// The engine allocates its command buffers once and re-records them (no free, no pool reset). Recording into Metal
// is the next milestone; for now they are objects the engine can hold.
void I_vulkan_1_dll_vkCreateCommandPool(CPU *c) {
    const VkCommandPoolCreateInfo *ci = PTR(A1);
    RnCmdPool *p = calloc(1, sizeof *p); p->family = ci->queueFamilyIndex;
    *(uint64_t *)PTR(A3) = RN_TOKEN(p);
    RET(VK_SUCCESS);
}
void I_vulkan_1_dll_vkDestroyCommandPool(CPU *c) { free(PTR(A1)); }
// vkAllocateCommandBuffers(device, VkCommandBufferAllocateInfo*, VkCommandBuffer*)
RN_POOLED(I_vulkan_1_dll_vkAllocateCommandBuffers) {
    const VkCommandBufferAllocateInfo *ai = PTR(A1);
    uint64_t *out = PTR(A2);
    for (uint32_t i = 0; i < ai->commandBufferCount; i++) {
        RnCmd *cb = calloc(1, sizeof *cb);
        cb->pool = (RnCmdPool *)(uintptr_t)ai->commandPool; cb->level = ai->level;
        out[i] = RN_TOKEN(cb);
    }
    RET(VK_SUCCESS);
}

// ---------------- fences and semaphores ----------------
static RnSync *sync_new(bool fence, bool signaled) {
    RnSync *s = calloc(1, sizeof *s);
    s->event = RN_RETAIN([RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newSharedEvent]);
    s->fence = fence;
    s->target = signaled ? 0 : UINT64_MAX;
    s->magic = 0x434e5953u;
    return s;
}
RN_POOLED(I_vulkan_1_dll_vkCreateFence) {
    const VkFenceCreateInfo *ci = PTR(A1);
    *(uint64_t *)PTR(A3) = RN_TOKEN(sync_new(true, ci->flags & VK_FENCE_CREATE_SIGNALED_BIT));
    RET(VK_SUCCESS);
}
// A semaphore is a shared event. id Tech 8 paces its frames with timeline semaphores (VkSemaphoreTypeCreateInfo):
// the event's value is the timeline's, starting at the initial value; submits signal it (rn_engine_submit, rn_frame.m)
// and the engine reads or waits for it on the CPU.
RN_POOLED(I_vulkan_1_dll_vkCreateSemaphore) {
    const VkSemaphoreCreateInfo *ci = PTR(A1);
    RnSync *s = sync_new(false, false);
    for (const VkBaseInStructure *n = ci->pNext; n; n = n->pNext)
        if (n->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
            const VkSemaphoreTypeCreateInfo *t = (const void *)n;
            if (t->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) {
                s->timeline = true;
                s->next = t->initialValue;
                RN_OBJ(id<MTLSharedEvent>, s->event).signaledValue = t->initialValue;
            }
        }
    *(uint64_t *)PTR(A3) = RN_TOKEN(s);
    RET(VK_SUCCESS);
}
// vkGetSemaphoreCounterValue(device, semaphore, *value)
void I_vulkan_1_dll_vkGetSemaphoreCounterValue(CPU *c) {
    RnSync *s = PTR(A1);
    *(uint64_t *)PTR(A2) = s ? RN_OBJ(id<MTLSharedEvent>, s->event).signaledValue : 0;
    RET(VK_SUCCESS);
}
// What the engine's blocking semaphore waits are for (logged every 5 seconds): the value waited for against the
// value signaled so far and the newest one a submit will signal, and who waits (the guest code on its stack).
static void wait_note(CPU *c, RnSync *s, uint64_t value) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static struct { uint64_t pc[4]; RnSync *s; uint32_t n; uint64_t behind, age; } e[32]; static uint32_t ne; static uint64_t last;
    uint64_t pc[4] = {0}; uint32_t k = 0;
    const uint64_t *sp = PTR(c->rsp);
    for (uint32_t i = 1; i < 96 && k < 4; i++) if (sp[i] > 0x140001000ull && sp[i] < 0x144000000ull) pc[k++] = sp[i];
    uint64_t sig = RN_OBJ(id<MTLSharedEvent>, s->event).signaledValue, next = s->next;
    pthread_mutex_lock(&mu);
    uint32_t i = 0; while (i < ne && (e[i].s != s || memcmp(e[i].pc, pc, sizeof pc))) i++;
    if (i == ne && ne < 32) { memset(&e[ne], 0, sizeof e[0]); memcpy(e[ne].pc, pc, sizeof pc); e[ne].s = s; ne++; }
    if (i < ne) { e[i].n++; e[i].behind += value - sig; e[i].age += next >= value ? next - value : 0; }
    uint64_t now = rn_now();
    if (!last) last = now;
    if (now - last > 5000000000ull) {
        for (uint32_t j = 0; j < ne; j++) if (e[j].n)
            RN_LOG("semaphore waits: %u in 5 s on %p: on average %.2f values ahead of what was signaled, %.2f behind the newest submitted; guest stack %llx %llx %llx %llx\n",
                   e[j].n, (void *)e[j].s, (double)e[j].behind / e[j].n, (double)e[j].age / e[j].n, (unsigned long long)e[j].pc[0], (unsigned long long)e[j].pc[1],
                   (unsigned long long)e[j].pc[2], (unsigned long long)e[j].pc[3]);
        ne = 0; last = now;
    }
    pthread_mutex_unlock(&mu);
}
// vkWaitSemaphores(device, VkSemaphoreWaitInfo*, timeout ns): all of them, or any (VK_SEMAPHORE_WAIT_ANY_BIT)
RN_POOLED(I_vulkan_1_dll_vkWaitSemaphores) {
    const VkSemaphoreWaitInfo *wi = PTR(A1);
    uint64_t timeout = A2, start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    bool any = wi->flags & VK_SEMAPHORE_WAIT_ANY_BIT;
    bool noted = false;
    for (;;) {
        uint32_t done = 0, first_open = UINT32_MAX;
        for (uint32_t i = 0; i < wi->semaphoreCount; i++) {
            RnSync *s = (RnSync *)(uintptr_t)wi->pSemaphores[i];
            if (!s || RN_OBJ(id<MTLSharedEvent>, s->event).signaledValue >= wi->pValues[i]) done++;
            else if (first_open == UINT32_MAX) first_open = i;
        }
        if (any ? done > 0 || !wi->semaphoreCount : done == wi->semaphoreCount) { RET(VK_SUCCESS); return; }
        uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (now - start >= timeout) { RET(VK_TIMEOUT); return; }
        uint64_t left_ms = (timeout - (now - start)) / 1000000;
        RnSync *s = (RnSync *)(uintptr_t)wi->pSemaphores[first_open];
        if (!noted) { noted = true; wait_note(c, s, wi->pValues[first_open]); }
        uint64_t t0_w = rn_now();
        [RN_OBJ(id<MTLSharedEvent>, s->event) waitUntilSignaledValue:wi->pValues[first_open] timeoutMS:left_ms < 2 ? left_ms : 2];
        rn_wait_add(RN_WAIT_SEMAPHORE, rn_now() - t0_w);
    }
}
// A handle that is not a live fence or semaphore is not freed. At shutdown the engine walks a per-image array of
// its swap chain (+0xb0) that this renderer's swap chain never fills with semaphores, and hands what it finds there
// to vkDestroySemaphore: releasing that as an event crashed the game as it quit.
#define SYNC_MAGIC 0x434e5953u   // 'SYNC'
static void sync_free(RnSync *s, const char *what, CPU *c) {
    if (!s) return;
    if (s->magic != SYNC_MAGIC) {
        static int said; if (said++ < 8) RN_LOG("%s: %p is not a live handle, called from %llx: ignored\n", what, (void *)s, (unsigned long long)rd64(c->rsp));
        return;
    }
    s->magic = 0;
    RN_RELEASE(s->event); free(s);
}
RN_POOLED(I_vulkan_1_dll_vkDestroyFence) { sync_free(PTR(A1), "vkDestroyFence", c); }
RN_POOLED(I_vulkan_1_dll_vkDestroySemaphore) { sync_free(PTR(A1), "vkDestroySemaphore", c); }

static bool fence_done(RnSync *f) {
    uint64_t t = f->target;
    if (t == UINT64_MAX) {
        // reset and never submitted: only possible while vkQueueSubmit is still a trap. Treated as signaled so the
        // engine's frame loop can run on; logged once.
        static int said;
        if (!said++) RN_LOG("fence waited on with no submission behind it (vkQueueSubmit not rewritten yet): treated as signaled\n");
        return true;
    }
    return RN_OBJ(id<MTLSharedEvent>, f->event).signaledValue >= t;
}
// vkGetFenceStatus(device, fence)
void I_vulkan_1_dll_vkGetFenceStatus(CPU *c) { RET(fence_done(PTR(A1)) ? VK_SUCCESS : VK_NOT_READY); }
// vkResetFences(device, count, fences)
void I_vulkan_1_dll_vkResetFences(CPU *c) {
    const uint64_t *fs = PTR(A2);
    for (uint32_t i = 0; i < (uint32_t)A1; i++) ((RnSync *)(uintptr_t)fs[i])->target = UINT64_MAX;
    RET(VK_SUCCESS);
}
// vkWaitForFences(device, count, fences, waitAll, timeout ns)
RN_POOLED(I_vulkan_1_dll_vkWaitForFences) {
    uint32_t n = (uint32_t)A1; const uint64_t *fs = PTR(A2); bool all = (uint32_t)A3; uint64_t timeout = AN(4);
    uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (;;) {
        uint32_t done = 0;
        for (uint32_t i = 0; i < n; i++) done += fence_done((RnSync *)(uintptr_t)fs[i]);
        if (all ? done == n : done > 0) {
            // debugging: how long the engine blocks on the GPU (per wait, logged every 600 waits)
            static _Atomic uint64_t w_ns, w_max, w_n, w_blocked;
            uint64_t d = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
            w_ns += d; if (d > 100000) w_blocked++;
            uint64_t m = w_max; while (d > m && !atomic_compare_exchange_weak(&w_max, &m, d)) {}
            if (++w_n % 600 == 0) {
                RN_LOG("vkWaitForFences: %.2f ms avg, %.1f max, %llu of 600 blocked\n", w_ns / 600 / 1e6, w_max / 1e6,
                       (unsigned long long)w_blocked);
                w_ns = 0; w_max = 0; w_blocked = 0;
            }
            RET(VK_SUCCESS); return;
        }
        uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (now - start >= timeout) { RET(VK_TIMEOUT); return; }
        // block on the first unsignaled fence's event, in short slices so waitAll / timeouts stay exact
        for (uint32_t i = 0; i < n; i++) {
            RnSync *f = (RnSync *)(uintptr_t)fs[i];
            if (!fence_done(f)) {
                uint64_t left_ms = (timeout - (now - start)) / 1000000;
                uint64_t t0_w = rn_now();
                [RN_OBJ(id<MTLSharedEvent>, f->event) waitUntilSignaledValue:f->target timeoutMS:left_ms < 2 ? left_ms : 2];
                rn_wait_add(RN_WAIT_FENCE, rn_now() - t0_w);
                break;
            }
        }
    }
}
