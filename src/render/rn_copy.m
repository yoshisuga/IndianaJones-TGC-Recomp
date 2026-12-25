#include <string.h>
// Image copies the engine records into a context's command buffer (RE1 style: at the engine's call sites, from the
// region description the engine built). A blit encoder on the context's Metal command buffer; the next pass ends it.
#import <Metal/Metal.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"
#include <stdatomic.h>
void rn_stage_note(RnCmd *cmd, void *buf, uint64_t off, uint64_t size, uint64_t dst);
void *rn_stage_snap(RnCmd *cmd, void *buf, uint64_t off, uint64_t size, uint64_t *snap_off);

static id<MTLBlitCommandEncoder> blit_on(RnCmd *cmd) {
    if (cmd->enc && cmd->enc_kind == RN_ENC_BLIT) return RN_OBJ(id<MTLBlitCommandEncoder>, cmd->enc);
    rn_enc_end(cmd);
    cmd->enc = rn_cb_encoder(cmd->mtl, RN_ENC_BLIT, nil, cmd->at); cmd->enc_kind = RN_ENC_BLIT;   // Metal 4: a compute encoder
    id<MTLBlitCommandEncoder> b = RN_OBJ(id<MTLBlitCommandEncoder>, cmd->enc);
    rn_order_begin_beside(cmd, cmd->enc, RN_ENC_BLIT);
    return b;
}

// Metal 4 runs one encoder's copies side by side. Vulkan runs them in order, and the engine counts on it (a range
// written twice in a frame, a copy out of what an earlier copy wrote, a copy over what an earlier one read). A copy
// that joins an open encoder waits for the ones before it when it reads what they wrote, or writes what they read
// or wrote; copies between unrelated resources need no barrier. RT_RN_ALL_BARRIERS=1: a barrier before every copy
// that joins an encoder, and at every barrier the engine asks for.
// RT_RN_ALL_BARRIERS=1: a barrier between every two copies, and at every engine barrier; =copy / =engine: only one
static int all_barriers(void) { static int v = -1; if (v < 0) { const char *e = getenv("RT_RN_ALL_BARRIERS"); v = !e ? 0 : !strcmp(e, "copy") ? 1 : !strcmp(e, "engine") ? 2 : 3; } return v; }
bool rn_all_barriers(void) { return all_barriers() & 2; }
static id<MTLBlitCommandEncoder> blit_for(RnCmd *cmd, void *src, void *dst) {
    bool joined = cmd->enc && cmd->enc_kind == RN_ENC_BLIT;
    id<MTLBlitCommandEncoder> b = blit_on(cmd);
    if (!joined) cmd->nblit_read = cmd->nblit_wrote = 0;
    else {
        bool after = (all_barriers() & 1) || cmd->nblit_read == 16 || cmd->nblit_wrote == 16;
        for (uint32_t k = 0; k < cmd->nblit_wrote && !after; k++) after = cmd->blit_wrote[k] == dst || (src && cmd->blit_wrote[k] == src);
        for (uint32_t k = 0; k < cmd->nblit_read && !after; k++) after = cmd->blit_read[k] == dst;
        if (after) { rn_count_site(0); rn_enc_barrier(cmd->enc, RN_ENC_BLIT); cmd->nblit_read = cmd->nblit_wrote = 0; }
    }
    bool have = false;
    for (uint32_t k = 0; k < cmd->nblit_wrote && !have; k++) have = cmd->blit_wrote[k] == dst;
    if (!have) cmd->blit_wrote[cmd->nblit_wrote++] = dst;
    have = !src;
    for (uint32_t k = 0; k < cmd->nblit_read && !have; k++) have = cmd->blit_read[k] == src;
    if (!have) cmd->blit_read[cmd->nblit_read++] = src;
    return b;
}

// cmd: the engine's command buffer handle; src / dst: image handles; regions: count image copy regions
void rn_copy_image(uint64_t cmdh, uint64_t src, uint64_t dst, uint32_t count, uint64_t regions) {
    RnCmd *cmd = PTR(cmdh);
    RnImage *si = PTR(src), *di = PTR(dst);
    if (!cmd || !cmd->mtl || !si || !di || !si->tex || !di->tex) return;
    @autoreleasepool {
        id<MTLTexture> s = RN_OBJ(id<MTLTexture>, si->tex), d = RN_OBJ(id<MTLTexture>, di->tex);
        id<MTLBlitCommandEncoder> b = blit_for(cmd, si->tex, di->tex);
        const VkImageCopy *r = PTR(regions);
        for (uint32_t i = 0; i < count; i++, r++) {
            uint32_t sm = r->srcSubresource.mipLevel, dm = r->dstSubresource.mipLevel;
            if (sm >= s.mipmapLevelCount || dm >= d.mipmapLevelCount) continue;
            uint32_t w = MIN(r->extent.width, (uint32_t)MAX(s.width >> sm, 1u) - MIN((uint32_t)r->srcOffset.x, (uint32_t)MAX(s.width >> sm, 1u)));
            uint32_t h = MIN(r->extent.height, (uint32_t)MAX(s.height >> sm, 1u) - MIN((uint32_t)r->srcOffset.y, (uint32_t)MAX(s.height >> sm, 1u)));
            uint32_t depth = MAX(r->extent.depth, 1u);
            if (!w || !h) continue;
            for (uint32_t l = 0; l < MAX(r->srcSubresource.layerCount, 1u); l++)
                [b copyFromTexture:s sourceSlice:r->srcSubresource.baseArrayLayer + l sourceLevel:sm
                      sourceOrigin:MTLOriginMake(r->srcOffset.x, r->srcOffset.y, s.textureType == MTLTextureType3D ? r->srcOffset.z : 0)
                        sourceSize:MTLSizeMake(w, h, s.textureType == MTLTextureType3D ? depth : 1)
                         toTexture:d destinationSlice:r->dstSubresource.baseArrayLayer + l destinationLevel:dm
                 destinationOrigin:MTLOriginMake(r->dstOffset.x, r->dstOffset.y, d.textureType == MTLTextureType3D ? r->dstOffset.z : 0)];
        }
    }
}

// buffer -> buffer copies the engine records in a command buffer (its image streamer's staging, frame contexts):
// cmd, src / dst buffer handles, count VkBufferCopy regions
// (debugging) RT_RN_LIST_HUNT=1: the copies the GPU makes into CPU-visible memory, and, when the engine reads a garbage
// count (rn_vk_indy.m), a search of that memory for the ascending index lists that ruin it: where each run lies, how
// far it goes, and which copy brought it (its source: which buffer, where in which memory; see RT_RN_BIND_LOG)
typedef struct { double t; RnMemory *mem; uint64_t off, size, src_off; RnBuffer *src, *dst; } HuntCopy;
static HuntCopy hunt[65536]; static _Atomic uint64_t nhunt;
static RnMemory *hunt_mems[4096]; static int nhunt_mems; static pthread_mutex_t hunt_mu = PTHREAD_MUTEX_INITIALIZER;
static bool hunt_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_LIST_HUNT") != NULL; return v; }
void rn_hunt_mem(RnMemory *m, bool add) {
    if (!hunt_on()) return;
    pthread_mutex_lock(&hunt_mu);
    if (add) { if (nhunt_mems < 4096) hunt_mems[nhunt_mems++] = m; }
    else for (int i = 0; i < nhunt_mems; i++) if (hunt_mems[i] == m) { hunt_mems[i] = hunt_mems[--nhunt_mems]; break; }
    pthread_mutex_unlock(&hunt_mu);
}
static void hunt_copy(RnBuffer *sb, RnBuffer *db, uint64_t src_off, uint64_t dst_off, uint64_t size) {
    if (!db->mem || !db->mem->map) return;
    HuntCopy *h = &hunt[nhunt++ % 65536]; *h = (HuntCopy){rn_now() / 1e9, db->mem, dst_off, size, src_off, sb, db};
}
void rn_list_hunt(uint32_t want, uint32_t next) {   // want: the garbage count; next: the word 1..16 after it (0: any)
    static _Atomic int times; if (!hunt_on() || times++ >= 6) return;
    pthread_mutex_lock(&hunt_mu);
    int said = 0; double now = rn_now() / 1e9;
    for (int i = 0; i < nhunt_mems; i++) { RnMemory *m = hunt_mems[i]; const uint32_t *w = m->map; uint64_t n = m->size / 4;
        for (uint64_t k = 0; k + 24 < n && said < 12; k++) {
            if (w[k] != want) continue;
            bool near = false; for (int q = 1; q <= 16; q++) near = near || (w[k + q] == next);
            if (!near) continue;
            uint64_t a = k, e = k;   // the whole stretch of words like it (0x4000..0x40000) about it
            while (a > 0 && w[a - 1] > 0x4000 && w[a - 1] < 0x40000) a--;
            while (e + 1 < n && w[e + 1] > 0x4000 && w[e + 1] < 0x40000) e++;
            said++;
            RN_LOG("list hunt: t=%.2f %x at memory %p (%llu KB, type %u) + 0x%llx, in %llu such words from 0x%llx: %x %x %x %x .. %x %x %x; before %x %x %x %x, after %x %x %x %x\n", now, want, (void *)m, (unsigned long long)(m->size >> 10), m->type,
                   (unsigned long long)(k * 4), (unsigned long long)(e - a + 1), (unsigned long long)(a * 4), w[a], w[a + 1], w[a + 2], w[a + 3], w[e - 2], w[e - 1], w[e],
                   a > 3 ? w[a - 4] : 0, a > 3 ? w[a - 3] : 0, a > 3 ? w[a - 2] : 0, a > 3 ? w[a - 1] : 0, w[e + 1], w[e + 2], w[e + 3], w[e + 4]);
            uint64_t c = nhunt; int found = 0;
            for (uint64_t j = c; j-- > (c > 65536 ? c - 65536 : 0) && found < 3; ) { HuntCopy *h = &hunt[j % 65536];
                if (h->mem != m || h->off > k * 4 || h->off + h->size <= k * 4) continue;
                found++; RN_LOG("list hunt:   copied t=%.3f to 0x%llx + 0x%llx (buffer %llu bytes at 0x%llx) from buffer %p (%llu bytes, usage 0x%x) + 0x%llx in memory %p + 0x%llx\n", h->t, (unsigned long long)h->off, (unsigned long long)h->size,
                                (unsigned long long)h->dst->size, (unsigned long long)h->dst->offset, (void *)h->src, (unsigned long long)h->src->size, h->src->usage, (unsigned long long)(h->src_off - h->src->offset), (void *)h->src->mem, (unsigned long long)h->src->heap_off); }
            if (!found) RN_LOG("list hunt:   no copy into it seen\n");
        } }
    RN_LOG("list hunt: %d found in %d shared memories, %.2f s\n", said, nhunt_mems, rn_now() / 1e9 - now);
    pthread_mutex_unlock(&hunt_mu);
}
void rn_copy_buffer(uint64_t cmdh, uint64_t src, uint64_t dst, uint32_t count, uint64_t regions) {
    RnCmd *cmd = PTR(cmdh);
    RnBuffer *sb = PTR(src), *db = PTR(dst);
    if (!cmd || !cmd->mtl || !sb || !db || !sb->mtl || !db->mtl) {
        static int said; if (said++ < 20) RN_LOG("copy buffer dropped: cmd %p mtl %p src %p/%p dst %p/%p\n", (void *)cmd, cmd ? cmd->mtl : NULL,
            (void *)sb, sb ? sb->mtl : NULL, (void *)db, db ? db->mtl : NULL);
        return;
    }
    @autoreleasepool {
        id<MTLBuffer> s = RN_OBJ(id<MTLBuffer>, sb->mtl), d = RN_OBJ(id<MTLBuffer>, db->mtl);
        id<MTLBlitCommandEncoder> b = nil;
        const VkBufferCopy *r = PTR(regions);
        for (uint32_t i = 0; i < count; i++, r++) {
            uint64_t so = sb->offset + r->srcOffset, dof = db->offset + r->dstOffset;
            if (!r->size || so + r->size > s.length || dof + r->size > d.length) {
                static int said; if (r->size && said++ < 20) RN_LOG("copy buffer dropped: out of range (src 0x%llx of 0x%lx, dst 0x%llx of 0x%lx, 0x%llx bytes)\n",
                    (unsigned long long)so, (unsigned long)s.length, (unsigned long long)dof, (unsigned long)d.length, (unsigned long long)r->size);
                continue;
            }
            if (hunt_on()) hunt_copy(sb, db, so, dof, r->size);
            if (!b) b = blit_for(cmd, sb->mtl, db->mtl);
            rn_sparse_cmd = cmd; rn_sparse_check(sb->mtl, so, r->size, "a copy (source)"); rn_sparse_check(db->mtl, dof, r->size, "a copy (destination)"); rn_sparse_cmd = NULL;
            { uint64_t snap_off; void *snap_buf = rn_stage_snap(cmd, (__bridge void *)s, so, r->size, &snap_off);
              if (snap_buf) [b copyFromBuffer:(__bridge id<MTLBuffer>)snap_buf sourceOffset:snap_off toBuffer:d destinationOffset:dof size:r->size];
              else [b copyFromBuffer:s sourceOffset:so toBuffer:d destinationOffset:dof size:r->size]; }
            rn_stage_note(cmd, (__bridge void *)s, so, r->size, d.gpuAddress + dof);
            { extern void rn_junk_scan(const void *, uint64_t, void *, uint64_t, const char *); rn_junk_scan(s.storageMode == MTLStorageModeShared ? ((const uint8_t *)rn_contents(s)) + so : NULL, r->size, db->mtl, dof, s.storageMode == MTLStorageModeShared ? "an engine copy" : "an engine copy (GPU source)"); }
        }
    }
}

// (debugging, RT_RN_STAGE_CHECK=1) copies from CPU-visible buffers: their source bytes hashed when the command buffer is
// submitted and again once the GPU has run it. A difference: the engine wrote them again before the copy ran (a fence
// that said done too early, or one it didn't wait for), and the copy took whatever was there by then.
typedef struct { const uint8_t *p; uint64_t size, dst; } StageRec;
// RT_RN_STAGE_SNAP=1: a small copy from a CPU-visible buffer reads a copy of its bytes taken at the submit instead,
// in memory of ours: what the engine writes there after the submit can't reach the GPU's copy any more
typedef struct { const uint8_t *from; uint8_t *to; uint64_t size; } SnapRec;
#define SNAP_SIZE (128u << 20)
#define SNAP_BLOCK (1u << 20)
static bool snap_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_STAGE_SNAP") != NULL; return v; }
void *rn_stage_snap(RnCmd *cmd, void *buf, uint64_t off, uint64_t size, uint64_t *snap_off) {
    static id<MTLBuffer> snap; static uint64_t head, block_t[SNAP_SIZE / SNAP_BLOCK]; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static _Atomic uint64_t n_snap, n_direct, n_busy; static _Atomic int said;
    if (!snap_on()) return NULL;
    id<MTLBuffer> s = (__bridge id<MTLBuffer>)buf;
    if (s.storageMode != MTLStorageModeShared || size > (256u << 10)) { n_direct++; return NULL; }
    pthread_mutex_lock(&mu);
    if (!snap) {
        snap = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:SNAP_SIZE options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked];
        snap.label = @"upload snapshots"; rn_resident((__bridge void *)snap, true); rn_resident_commit();
        RN_LOG("upload snapshots: on\n");
    }
    uint64_t sz = (size + 255) & ~255ull, at = head, now = rn_now();   // head: an offset in the pool
    if (at / SNAP_BLOCK != (at + sz - 1) / SNAP_BLOCK) at = (at / SNAP_BLOCK + 1) * SNAP_BLOCK;   // (within one block)
    if (at + sz > SNAP_SIZE) at = 0;
    uint64_t blk = at / SNAP_BLOCK;
    bool fresh_block = at % SNAP_BLOCK == 0 || head / SNAP_BLOCK != blk;
    if (fresh_block && block_t[blk] && now - block_t[blk] < 300000000ull) { pthread_mutex_unlock(&mu); n_busy++; return NULL; }
    block_t[blk] = now;
    head = at + sz;
    pthread_mutex_unlock(&mu);
    if (cmd->nsnap == cmd->csnap) { cmd->csnap = cmd->csnap ? cmd->csnap * 2 : 64; cmd->snap = realloc(cmd->snap, cmd->csnap * sizeof(SnapRec)); }
    ((SnapRec *)cmd->snap)[cmd->nsnap++] = (SnapRec){((const uint8_t *)rn_contents(s)) + off, ((uint8_t *)rn_contents(snap)) + at, size};
    if (++n_snap % 200000 == 0 && said++ < 20) RN_LOG("upload snapshots: %llu copies read snapshots, %llu direct (large or not CPU-visible), %llu direct with the pool busy\n",
                                                     (unsigned long long)n_snap, (unsigned long long)n_direct, (unsigned long long)n_busy);
    *snap_off = at;
    return (__bridge void *)snap;
}
void rn_stage_submit(RnCmd *cmd) {   // (at the submit, before its command buffers are committed)
    for (uint32_t i = 0; i < cmd->nsnap; i++) { SnapRec *r = &((SnapRec *)cmd->snap)[i]; memcpy(r->to, r->from, r->size); }
}
static bool stage_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_STAGE_CHECK") != NULL; return v; }
static uint64_t fnv(const uint8_t *p, uint64_t n) { uint64_t h = 1469598103934665603ull; for (uint64_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull; return h; }
void rn_stage_note(RnCmd *cmd, void *buf, uint64_t off, uint64_t size, uint64_t dst) {
    if (!stage_on()) return;
    id<MTLBuffer> s = (__bridge id<MTLBuffer>)buf;
    if (s.storageMode != MTLStorageModeShared || size > (4u << 20)) return;
    if (cmd->nstage == cmd->cstage) { cmd->cstage = cmd->cstage ? cmd->cstage * 2 : 64; cmd->stage = realloc(cmd->stage, cmd->cstage * sizeof(StageRec)); }
    ((StageRec *)cmd->stage)[cmd->nstage++] = (StageRec){((const uint8_t *)rn_contents(s)) + off, size, dst};
}
void rn_stage_reset(RnCmd *cmd) { cmd->nstage = 0; cmd->nsnap = 0; }
void rn_stage_watch(RnCmd *cmd, void *cb) {
    if (!cmd->nstage || !cb) return;
    uint32_t n = cmd->nstage; StageRec *list = malloc(n * sizeof *list); uint64_t *h = malloc(n * 8);
    memcpy(list, cmd->stage, n * sizeof *list);
    for (uint32_t i = 0; i < n; i++) h[i] = fnv(list[i].p, list[i].size);
    double t0 = rn_now() / 1e9;
    rn_cb_done(cb, ^(double start, double end, NSError *error) {
        static _Atomic uint64_t checked, changed, bytes, last; static _Atomic int said;
        uint32_t bad = 0, fi = 0;
        for (uint32_t i = 0; i < n; i++) { bytes += list[i].size; if (fnv(list[i].p, list[i].size) != h[i] && !bad++) fi = i; }
        checked += n; changed += bad;
        if (bad && said++ < 40) RN_LOG("staging check: %u of %u copies' sources changed between submit and the GPU finishing (%.1f ms; first 0x%llx bytes to GPU 0x%llx); so far %llu of %llu\n",
                                       bad, n, (rn_now() / 1e9 - t0) * 1e3, (unsigned long long)list[fi].size, (unsigned long long)list[fi].dst, (unsigned long long)changed, (unsigned long long)checked);
        uint64_t c = checked, l = last;
        if (c - l >= 50000 && atomic_compare_exchange_strong(&last, &l, c))
            RN_LOG("staging check: %llu copies (%llu MB) checked, %llu changed\n", (unsigned long long)c, (unsigned long long)(bytes >> 20), (unsigned long long)changed);
        free(list); free(h);
    });
}

// buffer -> image copies (the image streamer's texture uploads): cmd, buffer, image, count VkBufferImageCopy regions
void rn_copy_buffer_to_image(uint64_t cmdh, uint64_t buf, uint64_t img, uint32_t count, uint64_t regions) {
    RnCmd *cmd = PTR(cmdh);
    RnBuffer *bb = PTR(buf); RnImage *im = PTR(img);
    if (!cmd || !cmd->mtl || !bb || !bb->mtl || !im || !im->tex) return;
    @autoreleasepool {
        id<MTLBuffer> s = RN_OBJ(id<MTLBuffer>, bb->mtl);
        id<MTLTexture> t = RN_OBJ(id<MTLTexture>, im->tex);
        uint32_t bw, bh, bytes; rn_block_of(t.pixelFormat, &bw, &bh, &bytes);
        bool is3d = t.textureType == MTLTextureType3D;
        NSUInteger slices = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? t.arrayLength * 6 : t.arrayLength;
        id<MTLBlitCommandEncoder> b = nil;
        const VkBufferImageCopy *r = PTR(regions);
        for (uint32_t i = 0; i < count; i++, r++) {
            uint32_t mip = r->imageSubresource.mipLevel;
            if (mip >= t.mipmapLevelCount) continue;
            uint32_t mw = MAX((uint32_t)t.width >> mip, 1u), mh = MAX((uint32_t)t.height >> mip, 1u);
            uint32_t md = is3d ? MAX((uint32_t)t.depth >> mip, 1u) : 1;
            uint32_t x = r->imageOffset.x, y = r->imageOffset.y, z = is3d ? r->imageOffset.z : 0;
            uint32_t w = MIN(r->imageExtent.width, mw - MIN(x, mw)), h = MIN(r->imageExtent.height, mh - MIN(y, mh));
            uint32_t d = MIN(MAX(r->imageExtent.depth, 1u), md - MIN(z, md));
            if (!w || !h || !d) continue;
            uint32_t row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
            uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
            NSUInteger bpr = (NSUInteger)((row + bw - 1) / bw) * bytes, bpi = (NSUInteger)((rows + bh - 1) / bh) * bpr;
            uint32_t layers = is3d ? 1 : MAX(r->imageSubresource.layerCount, 1u);
            for (uint32_t l = 0; l < layers; l++) {
                uint32_t layer = r->imageSubresource.baseArrayLayer + l;
                if (!is3d && layer >= slices) break;
                NSUInteger off = bb->offset + r->bufferOffset + (is3d ? 0 : bpi * l);
                NSUInteger end = off + bpi * (d - 1) + bpr * ((h + bh - 1) / bh - 1) + (NSUInteger)((w + bw - 1) / bw) * bytes;
                if (end > s.length) { static int said; if (said++ < 8) RN_LOG("copy to image: past the end of its buffer (%ux%u mip %u)\n", w, h, mip); break; }
                if (!b) b = blit_for(cmd, bb->mtl, im->tex);
                if (is3d) { static int said; if (said++ < 40) RN_LOG("copy to 3D: fmt %lu mip %u at %u,%u,%u size %ux%ux%u bpr %lu bpi %lu row %u rows %u\n",
                    (unsigned long)t.pixelFormat, mip, x, y, z, w, h, d, (unsigned long)bpr, (unsigned long)bpi, row, rows); }
                [b copyFromBuffer:s sourceOffset:off sourceBytesPerRow:bpr sourceBytesPerImage:is3d ? bpi : 0
                       sourceSize:MTLSizeMake(w, h, d) toTexture:t destinationSlice:is3d ? 0 : layer destinationLevel:mip
                destinationOrigin:MTLOriginMake(x, y, z)];
            }
        }
    }
}

// The same commands reached through the import instead of a patched call site (the engine has more callers than the
// ones patches.txt rewrites: geometry it moves within its pools while a level streams in, among others).
// vkCmdCopyBuffer(cmd, src, dst, regionCount, pRegions) / vkCmdCopyImage(cmd, src, srcLayout, dst, dstLayout, regionCount, pRegions)
// The engine's buffer clears (140ba6440: five buffers, offset 0, the whole size, at its five vkCmdFillBuffer call
// sites): cmd, buffer handle, offset, size (~0: to the end), the 32-bit value. Metal fills with one byte: a value
// whose bytes differ is not filled, and says so.
void rn_fill_buffer(uint64_t cmdh, uint64_t buffer, uint64_t off, uint64_t size, uint32_t v) {
    RnCmd *cmd = PTR(cmdh); RnBuffer *db = PTR(buffer);
    if (!cmd || !cmd->mtl || !db || !db->mtl) { static int said; if (said++ < 20) RN_LOG("fill buffer dropped: cmd %p mtl %p buffer %p\n", (void *)cmd, cmd ? cmd->mtl : NULL, (void *)db); return; }
    @autoreleasepool {
        id<MTLBuffer> d = RN_OBJ(id<MTLBuffer>, db->mtl);
        uint64_t at = db->offset + off;
        if (size == ~0ull) size = db->size > off ? db->size - off : 0;
        if (at + size > d.length) size = d.length > at ? d.length - at : 0;
        if ((v & 0xff) * 0x01010101u != v) { static int said; if (said++ < 20) RN_LOG("fill buffer dropped: value %08x is not one byte repeated\n", v); return; }
        if (size && v) { static _Atomic int said; if (said++ < 40) RN_LOG("fill buffer: %p (%llu bytes) at 0x%llx + 0x%llx with %08x\n", (void *)db, (unsigned long long)db->size, (unsigned long long)off, (unsigned long long)size, v); }
        if (size) {
            id<MTLBlitCommandEncoder> b = blit_for(cmd, NULL, db->mtl);
            rn_sparse_check(db->mtl, at, size, "a fill");
            [b fillBuffer:d range:NSMakeRange(at, size) value:(uint8_t)v];
        }
    }
}
// vkCmdFillBuffer(cmd, buffer, offset, size, data): Dark Ages' call sites are patched to rn_fill_buffer; Indy's six come here
void I_vulkan_1_dll_vkCmdFillBuffer(CPU *c) { rn_fill_buffer(A0, A1, A2, A3, (uint32_t)AN(4)); RET(0); }
void I_vulkan_1_dll_vkCmdCopyBuffer(CPU *c) { rn_copy_buffer(A0, A1, A2, (uint32_t)A3, AN(4)); RET(0); }
void I_vulkan_1_dll_vkCmdCopyImage(CPU *c) { rn_copy_image(A0, A1, A3, (uint32_t)AN(5), AN(6)); RET(0); }
