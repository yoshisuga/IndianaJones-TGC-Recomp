#include <stdatomic.h>
#include <pthread.h>
// id Tech 8's transfer queue on Metal (Engine -> Metal: the engine's own function, as in DOOM Eternal).
//
// 140cb1270 (rn_transfer_run) executes a range of the engine's transfer ring: 0x88-byte copy ops at `ring`, one
// state byte each at ring+0x88000 (0 empty, 1 waiting, 2..8 the op), indices [first, last) of 12 bits. Texture
// streaming, Bink video planes and buffer updates all come through here. The ops become one Metal blit encoder in a
// command buffer committed at once (ahead of the frame's own command buffers), and the engine's transfer fence is
// signaled behind it. id Tech 8 kept id Tech 7's ring and op layouts; it adds op 8 (page table bookkeeping, no GPU
// work: the engine's own 140cb1cc0 runs it) and an argument (the page table, `table` below).
//
// op +0x00 id (the engine's completion counter takes the last one done)
//   2 buffer -> texture: +0x08 image, +0x48 buffer, +0x50 buffer offset, +0x18/+0x1c block size,
//     +0x20/+0x24 row length / image height in blocks, +0x28..+0x30 offset, +0x34..+0x3c extent, +0x40 mip,
//     +0x44 layer
//   3 clear to zero: +0x08 image, +0x28 mip (the engine's 141d20080)   4 barrier (ends the blit encoder: hazard tracking is off)
//   5 buffer -> buffer, regions: +0x08 src, +0x10 dst, +0x18 src offset (packed), +0x1c count, +0x20[8*k] dst
//     offset, +0x24[8*k] size
//   6 buffer -> buffer, one region: +0x08 src, +0x10 dst, +0x18 src offset, +0x20 dst offset, +0x28 size (64-bit)
//   7 texture -> buffer (read back): +0x10 image, +0x08 buffer, +0x18/+0x1c extent (mip 0, layer 0)
//   8 sparse buffer pages to bind (140cb1cc0(self, table, op + 8) lists them in the table). The engine binds them
//     after this function and before it submits; the copies write to them and are committed here, so they are bound
//     here too, first (rn_sparse_bind)
#import <Metal/Metal.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_ranges.h"
#include "rn_mtl.h"

enum { G_TRANSFER_PAGES = 0x140cb1cc0 };   // op 8

// texel block of a pixel format: width, height, bytes
void rn_block_of(MTLPixelFormat f, uint32_t *bw, uint32_t *bh, uint32_t *bytes) {
    *bw = *bh = 1;
    switch (f) {
    case MTLPixelFormatBC1_RGBA: case MTLPixelFormatBC1_RGBA_sRGB: case MTLPixelFormatBC4_RUnorm: case MTLPixelFormatBC4_RSnorm:
        *bw = *bh = 4; *bytes = 8; return;
    case MTLPixelFormatBC2_RGBA: case MTLPixelFormatBC2_RGBA_sRGB: case MTLPixelFormatBC3_RGBA: case MTLPixelFormatBC3_RGBA_sRGB:
    case MTLPixelFormatBC5_RGUnorm: case MTLPixelFormatBC5_RGSnorm: case MTLPixelFormatBC6H_RGBFloat:
    case MTLPixelFormatBC6H_RGBUfloat: case MTLPixelFormatBC7_RGBAUnorm: case MTLPixelFormatBC7_RGBAUnorm_sRGB:
        *bw = *bh = 4; *bytes = 16; return;
    case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Uint: case MTLPixelFormatA8Unorm: case MTLPixelFormatR8Snorm:
    case MTLPixelFormatR8Sint: case MTLPixelFormatR8Unorm_sRGB: case MTLPixelFormatStencil8: *bytes = 1; return;
    case MTLPixelFormatRG8Unorm: case MTLPixelFormatR16Float: case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Uint:
    case MTLPixelFormatRG8Snorm: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRG8Unorm_sRGB:
    case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Sint: case MTLPixelFormatA1BGR5Unorm: case MTLPixelFormatABGR4Unorm:
    case MTLPixelFormatBGR5A1Unorm:
    case MTLPixelFormatB5G6R5Unorm: case MTLPixelFormatDepth16Unorm: *bytes = 2; return;
    case MTLPixelFormatRGBA16Float: case MTLPixelFormatRG32Float: case MTLPixelFormatRGBA16Unorm:
    case MTLPixelFormatRGBA16Snorm: case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRGBA16Sint:
    case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint: *bytes = 8; return;
    case MTLPixelFormatRGBA32Float: case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint: *bytes = 16; return;
    case MTLPixelFormatDepth32Float_Stencil8: *bytes = 4; return;   // depth plane
    default: *bytes = 4; return;   // RGBA8 family, RG16, R32, RG11B10, Depth32Float
    }
}

static id<MTLBuffer> buffer_of(uint64_t token, NSUInteger *base) {
    RnBuffer *b = PTR(token);
    if (!b || !b->mtl) return nil;
    *base = (NSUInteger)b->offset;
    return RN_OBJ(id<MTLBuffer>, b->mtl);
}

static void copy_to_texture(id<MTLBlitCommandEncoder> blit, uint64_t op) {
    RnImage *im = PTR(rd64(op + 0x08));
    id<MTLTexture> t = RN_OBJ(id<MTLTexture>, im ? im->tex : NULL);
    NSUInteger base; id<MTLBuffer> buf = buffer_of(rd64(op + 0x48), &base);
    if (!t || !buf) return;
    uint32_t bw, bh, bytes; rn_block_of(t.pixelFormat, &bw, &bh, &bytes);
    uint32_t mip = rd32(op + 0x40), layer = rd32(op + 0x44);
    uint32_t x = rd32(op + 0x28), y = rd32(op + 0x2c), z = rd32(op + 0x30);
    uint32_t w = rd32(op + 0x34), h = rd32(op + 0x38), d = rd32(op + 0x3c);
    if (mip >= t.mipmapLevelCount) return;
    uint32_t mw = MAX((uint32_t)t.width >> mip, 1u), mh = MAX((uint32_t)t.height >> mip, 1u);
    uint32_t md = t.textureType == MTLTextureType3D ? MAX((uint32_t)t.depth >> mip, 1u) : 1;
    w = MIN(w, mw - MIN(x, mw)); h = MIN(h, mh - MIN(y, mh)); d = MIN(MAX(d, 1u), md - MIN(z, md));
    if (!w || !h || !d) return;
    uint32_t row = rd32(op + 0x20) * rd32(op + 0x18), rows = rd32(op + 0x24) * rd32(op + 0x1c);   // texels
    if (!row) row = w;
    if (!rows) rows = h;
    NSUInteger bpr = (NSUInteger)((row + bw - 1) / bw) * bytes, bpi = (NSUInteger)((rows + bh - 1) / bh) * bpr;
    NSUInteger off = base + (NSUInteger)rd32(op + 0x50);   // 32-bit: the dword above is unrelated (nonzero once ray tracing is on)
    NSUInteger slices = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? t.arrayLength * 6 : t.arrayLength;
    if (t.textureType != MTLTextureType3D && layer >= slices) return;
    if (off + bpi * (d - 1) + bpr * ((h + bh - 1) / bh - 1) + (NSUInteger)((w + bw - 1) / bw) * bytes > buf.length) {
        static int said; if (said++ < 8) { RnBuffer *rb = PTR(rd64(op + 0x48));
            RN_LOG("transfer: copy past the end of its buffer (%ux%u mip %u) off %lu base %lu buflen %lu bsize %llu mem %p type %u memsize %llu storage %lu bpr %lu bpi %lu raw %u %u %u %u\n", w, h, mip,
                (unsigned long)off, (unsigned long)base, (unsigned long)buf.length, (unsigned long long)rb->size, (void *)rb->mem, rb->mem ? rb->mem->type : 99,
                rb->mem ? (unsigned long long)rb->mem->size : 0ull, (unsigned long)buf.storageMode, (unsigned long)bpr, (unsigned long)bpi, rd32(op + 0x18), rd32(op + 0x1c), rd32(op + 0x20), rd32(op + 0x24)); }
        return;
    }
    if (t.textureType == MTLTextureType3D) { static int said; if (said++ < 40) RN_LOG("transfer to 3D: fmt %lu (%lux%lux%lu) mip %u at %u,%u,%u size %ux%ux%u bpr %lu bpi %lu raw %u %u %u %u\n",
        (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.depth, mip, x, y, z, w, h, d, (unsigned long)bpr, (unsigned long)bpi,
        rd32(op + 0x18), rd32(op + 0x1c), rd32(op + 0x20), rd32(op + 0x24)); }
    [blit copyFromBuffer:buf sourceOffset:off sourceBytesPerRow:bpr sourceBytesPerImage:t.textureType == MTLTextureType3D ? bpi : 0
              sourceSize:MTLSizeMake(w, h, d) toTexture:t destinationSlice:t.textureType == MTLTextureType3D ? 0 : layer
        destinationLevel:mip destinationOrigin:MTLOriginMake(x, y, t.textureType == MTLTextureType3D ? z : 0)];
}

// op 3 (the engine's 141d20080, given op+8): clear mip +0x28 of image +0x08 to zero, all its layers. The engine clears through a
// render pass or vkCmdClearColorImage (+0x34 == 1), always to zero; here a copy from a zeroed buffer does it.
static void clear_texture(id<MTLBlitCommandEncoder> blit, uint64_t op) {
    static id<MTLBuffer> zero; static NSUInteger zero_len;
    RnImage *im = PTR(rd64(op + 0x08));
    id<MTLTexture> t = RN_OBJ(id<MTLTexture>, im ? im->tex : NULL);
    uint32_t mip = rd32(op + 0x28);
    if (!t || mip >= t.mipmapLevelCount || t.sampleCount > 1) return;
    MTLPixelFormat f = t.pixelFormat;
    if (f == MTLPixelFormatDepth32Float_Stencil8 || f == MTLPixelFormatStencil8 || f == MTLPixelFormatX32_Stencil8) return;
    uint32_t bw, bh, bytes; rn_block_of(f, &bw, &bh, &bytes);
    uint32_t w = MAX((uint32_t)t.width >> mip, 1u), h = MAX((uint32_t)t.height >> mip, 1u);
    bool is3d = t.textureType == MTLTextureType3D;
    uint32_t d = is3d ? MAX((uint32_t)t.depth >> mip, 1u) : 1;
    NSUInteger bpr = (NSUInteger)((w + bw - 1) / bw) * bytes, bpi = (NSUInteger)((h + bh - 1) / bh) * bpr, need = bpi * d;
    if (need > zero_len) {   // grows to the largest clear seen (the transfer ring runs on one thread at a time)
        zero_len = MAX(need, (NSUInteger)(4u << 20));
        if (zero) rn_defer_retire((void *)CFBridgingRetain(zero));
        zero = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:zero_len options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        rn_resident((__bridge void *)zero, true); rn_resident_commit();
        void *cb = rn_cb_new();
        id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
        rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
        [b fillBuffer:zero range:NSMakeRange(0, zero_len) value:0];
        rn_order_end((__bridge void *)b, RN_ENC_BLIT);
        [b endEncoding]; { extern __thread int rn_commit_tag; rn_commit_tag = 4; rn_cb_commit(cb); rn_commit_tag = 0; }   // committed ahead of the transfer's own command buffer, ordered before it
    }
    NSUInteger slices = is3d ? 1 : t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? t.arrayLength * 6 : t.arrayLength;
    for (NSUInteger s = 0; s < slices; s++)
        [blit copyFromBuffer:zero sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:is3d ? bpi : 0
                  sourceSize:MTLSizeMake(w, h, d) toTexture:t destinationSlice:s destinationLevel:mip destinationOrigin:MTLOriginMake(0, 0, 0)];
}

// where a batch writes in sparse buffers: checked once its pages are bound (rn_sparse_check)
typedef struct { void *mtl; uint64_t at, size; } SparseWrite;
static __thread SparseWrite *writes;
static __thread uint32_t nwrites, writes_cap;
static void sparse_write(void *mtl, uint64_t at, uint64_t size) {
    if (nwrites == writes_cap) {
        writes_cap = writes_cap ? writes_cap * 2 : 256;
        writes = realloc(writes, writes_cap * sizeof *writes);
    }
    writes[nwrites++] = (SparseWrite){mtl, at, size};
}

// the next copy of a batch waits for the ones before it if it touches bytes they do (rn_ranges.h)
static void wait_for_ranges(id<MTLBlitCommandEncoder> blit, RnRanges *ranges, RnRange src, RnRange dst) {
    if (!rn_ranges_copy(ranges, src, dst)) return;
    rn_count_site(5);
    rn_enc_barrier((__bridge void *)blit, RN_ENC_BLIT);
}
// (debugging, RT_RN_STAGE_CHECK=1) the staging bytes a batch copies from, hashed when the copy is recorded and again once
// the GPU has run it: a difference is the engine writing the staging memory again before the copy ran
typedef struct { const uint8_t *p; uint64_t size, hash, dst_gpu; } StageCk;
static __thread StageCk *stage_ck; static __thread uint32_t nstage_ck, stage_ck_cap; static __thread uint64_t stage_ck_bytes;
static uint64_t fnv(const uint8_t *p, uint64_t n) { uint64_t h = 1469598103934665603ull; for (uint64_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull; return h; }
static bool stage_check_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_STAGE_CHECK") != NULL; return v; }
static void stage_note(id<MTLBuffer> s, uint64_t off, uint64_t size, uint64_t dst_gpu) {
    if (!stage_check_on()) return;
    { static _Atomic uint64_t by_mode[4], skipped_big; static _Atomic int said; if (s.storageMode < 4) by_mode[s.storageMode]++; if (size > (1u << 20)) skipped_big++;
      uint64_t t = by_mode[0] + by_mode[1] + by_mode[2] + by_mode[3]; if (t % 50000 == 0 && said++ < 10) RN_LOG("staging check: sources by storage mode shared %llu managed %llu private %llu memoryless %llu; over 1 MB %llu\n",
          (unsigned long long)by_mode[0], (unsigned long long)by_mode[1], (unsigned long long)by_mode[2], (unsigned long long)by_mode[3], (unsigned long long)skipped_big); }
    if (s.storageMode != MTLStorageModeShared || size > (1u << 20) || stage_ck_bytes > (16u << 20)) return;
    if (nstage_ck == stage_ck_cap) { stage_ck_cap = stage_ck_cap ? stage_ck_cap * 2 : 256; stage_ck = realloc(stage_ck, stage_ck_cap * sizeof *stage_ck); }
    const uint8_t *p = ((const uint8_t *)rn_contents(s)) + off;
    stage_ck[nstage_ck++] = (StageCk){p, size, fnv(p, size), dst_gpu}; stage_ck_bytes += size;
}
static void stage_watch(void *cb) {
    if (!nstage_ck) return;
    StageCk *list = stage_ck; uint32_t n = nstage_ck; double t0 = rn_now() / 1e9;
    stage_ck = NULL; nstage_ck = stage_ck_cap = 0; stage_ck_bytes = 0;
    rn_cb_done(cb, ^(double start, double end, NSError *error) {
        static _Atomic uint64_t checked, changed; static _Atomic int said;
        uint32_t bad = 0; uint64_t first_dst = 0, first_size = 0;
        for (uint32_t i = 0; i < n; i++) if (fnv(list[i].p, list[i].size) != list[i].hash) { if (!bad++) { first_dst = list[i].dst_gpu; first_size = list[i].size; } }
        checked += n; changed += bad;
        if (bad && said++ < 40) RN_LOG("staging check: %u of %u copies' sources changed before the GPU finished them (%.1f ms after recording; first: 0x%llx bytes to GPU 0x%llx); so far %llu of %llu\n",
                                       bad, n, (rn_now() / 1e9 - t0) * 1e3, (unsigned long long)first_size, (unsigned long long)first_dst, (unsigned long long)changed, (unsigned long long)checked);
        { static _Atomic uint64_t last; uint64_t c = checked, l = last; if (c - l >= 20000 && atomic_compare_exchange_strong(&last, &l, c))
            RN_LOG("staging check: %llu copies checked, %llu changed\n", (unsigned long long)c, (unsigned long long)changed); }
        free(list);
    });
}
static void copy_buffer(id<MTLBlitCommandEncoder> blit, RnRanges *ranges, uint64_t src, uint64_t dst, uint64_t so, uint64_t dof, uint64_t size) {
    NSUInteger sb, db; id<MTLBuffer> s = buffer_of(src, &sb), d = buffer_of(dst, &db);
    if (!s || !d || !size) { static int said; if (size && said++ < 20) RN_LOG("transfer copy dropped: no buffer (src %p dst %p)\n", (__bridge void *)s, (__bridge void *)d); return; }
    if (sb + so + size > s.length || db + dof + size > d.length) {
        static int said; if (said++ < 20) RN_LOG("transfer copy dropped: out of range (src 0x%lx+0x%llx of 0x%lx, dst 0x%lx+0x%llx of 0x%lx, 0x%llx bytes)\n",
            (unsigned long)sb, (unsigned long long)so, (unsigned long)s.length, (unsigned long)db, (unsigned long long)dof, (unsigned long)d.length, (unsigned long long)size);
        return;
    }
    uint64_t from = s.gpuAddress + sb + so, to = d.gpuAddress + db + dof;
    wait_for_ranges(blit, ranges, (RnRange){from, from + size}, (RnRange){to, to + size});
    [blit copyFromBuffer:s sourceOffset:sb + so toBuffer:d destinationOffset:db + dof size:size];
    stage_note(s, sb + so, size, to);
    { extern void rn_junk_scan(const void *, uint64_t, void *, uint64_t, const char *); rn_junk_scan(s.storageMode == MTLStorageModeShared ? ((const uint8_t *)rn_contents(s)) + sb + so : NULL, size, (__bridge void *)d, db + dof, s.storageMode == MTLStorageModeShared ? "a transfer copy" : "a transfer copy (GPU source)"); }
    if (((RnBuffer *)PTR(dst))->sparse) sparse_write((__bridge void *)d, db + dof, size);
}

static void copy_to_buffer(id<MTLBlitCommandEncoder> blit, RnRanges *ranges, uint64_t op) {
    RnImage *im = PTR(rd64(op + 0x10));
    id<MTLTexture> t = RN_OBJ(id<MTLTexture>, im ? im->tex : NULL);
    NSUInteger base; id<MTLBuffer> buf = buffer_of(rd64(op + 0x08), &base);
    if (!t || !buf) return;
    uint32_t bw, bh, bytes; rn_block_of(t.pixelFormat, &bw, &bh, &bytes);
    uint32_t w = MIN(rd32(op + 0x18), (uint32_t)t.width), h = MIN(rd32(op + 0x1c), (uint32_t)t.height);
    NSUInteger bpr = (NSUInteger)((w + bw - 1) / bw) * bytes, bpi = (NSUInteger)((h + bh - 1) / bh) * bpr;
    if (!w || !h || base + bpi > buf.length) return;
    uint64_t to = buf.gpuAddress + base;
    wait_for_ranges(blit, ranges, (RnRange){0, 0}, (RnRange){to, to + bpi});
    [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                 toBuffer:buf destinationOffset:base destinationBytesPerRow:bpr destinationBytesPerImage:bpi];
}

// 140cb1270(transfer, holder, ?, table, ring, first, last) -> ops done. holder: +0 -> {command buffer, fence},
// +8 id of the last op done. table: the page table op 8 updates; its +0xa018 list (+0xa020 count) of 0x18-byte
// entries holds an index at +0x10 that the engine turns into a pointer at the end ([table] + index * 40).
void rn_transfer_run(CPU *c) {
    uint64_t self = A0, holder = A1, arg2 = A2, table = A3, ring = AN(4);
    uint16_t first = (uint16_t)AN(5), last = (uint16_t)AN(6);
    RnSync *fence = PTR(rd64(rd64(holder) + 8));
    uint32_t done = 0;
    bool run = true;
    @autoreleasepool {
        void *cb = rn_cb_new();
        id<MTLBlitCommandEncoder> blit = nil;
        // Metal 4 runs one encoder's copies side by side; Vulkan runs them in order, and the engine counts on it (the
        // same range of a buffer updated twice in one batch: the later copy has to land last). ranges: the bytes
        // copied since the encoder's last barrier; a copy that touches them waits for those.
        static __thread RnRanges ranges;
        rn_ranges_clear(&ranges);
        for (uint16_t i = first; i != last; i++) {
            uint64_t op = ring + 0x88ull * (i & 0xfff), state = ring + 0x88000 + (i & 0xfff);
            uint8_t st = rd8(state);
            static _Atomic uint64_t by_type[8], total;
            if (st < 8) by_type[st]++;
            if (rn_trace && ++total % 2000 == 0)
                RN_LOG("transfer: %llu ops (to texture %llu, clear %llu, barrier %llu, buffer %llu+%llu, read back %llu)\n", total,
                       by_type[2], by_type[3], by_type[4], by_type[5], by_type[6], by_type[7]);
            if (st == 0) {
                // RT_RN_STAGING=1: a command that is not ready, with ready ones behind it (those run now and wait as state 1)
                static int on = -1; static _Atomic int said;
                if (on < 0) on = getenv("RT_RN_STAGING") != NULL;
                if (on && run && said < 200) {
                    uint32_t by[9] = {0};
                    for (uint16_t j = i; j != last; j++) { uint8_t t = rd8(ring + 0x88000 + (j & 0xfff)); by[t > 8 ? 8 : t]++; }
                    if (by[0] != (uint16_t)(last - i) && said++ < 200)
                        RN_LOG("transfer: run %04x..%04x: %04x is not ready (id %08x); behind it, by state: 0:%u 1:%u 2:%u 3:%u 4:%u 5:%u 6:%u 7:%u 8:%u\n",
                               first, last, i, rd32(op), by[0], by[1], by[2], by[3], by[4], by[5], by[6], by[7], by[8]);
                }
                run = false; continue;
            }
            if (st == 4 && blit) {   // the engine's barrier: the copies before it finish first (a barrier)
                (rn_count_site(5), rn_enc_barrier)((__bridge void *)blit, RN_ENC_BLIT);
                rn_ranges_clear(&ranges);
            }
            if (st == 8) { uint64_t a[3] = {self, table, op + 8}; guest_call(c, G_TRANSFER_PAGES, 3, a); }
            if (st >= 2 && st <= 7 && st != 4) {
                {
                    if (!blit) { blit = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL); rn_order_begin((__bridge void *)blit, RN_ENC_BLIT); }
                    { extern void rn_cb_note(void *, char); static __thread void *noted; static __thread uint32_t mask; if (noted != cb) { noted = cb; mask = 0; }
                      if (!(mask >> st & 1)) { mask |= 1u << st; rn_cb_note(cb, (char)('0' + st)); } }   // (timeline: the kinds of transfer in this batch)
                    switch (st) {
                    case 2: copy_to_texture(blit, op); break;
                    case 3: clear_texture(blit, op); break;
                    case 5: {
                        uint32_t n = rd32(op + 0x1c); uint64_t so = rd32(op + 0x18);
                        for (uint32_t k = 0; k < n; k++) {
                            uint64_t size = rd32(op + 0x24 + 8ull * k);
                            copy_buffer(blit, &ranges, rd64(op + 0x08), rd64(op + 0x10), so, rd32(op + 0x20 + 8ull * k), size);
                            so += size;
                        }
                        break;
                    }
                    case 6: copy_buffer(blit, &ranges, rd64(op + 0x08), rd64(op + 0x10), rd64(op + 0x18), rd64(op + 0x20), rd64(op + 0x28)); break;
                    case 7: copy_to_buffer(blit, &ranges, op); break;
                    }
                }
            }
            if (run) { done++; wr32(holder + 8, rd32(op)); wr8(state, 0); }
            else wr8(state, 1);
        }
        if (blit) { rn_order_end((__bridge void *)blit, RN_ENC_BLIT); [blit endEncoding]; };
        // the engine's own end of the batch (140cb1620): the page table entries' indices become pointers, and the list
        // is the VkSparseBufferMemoryBindInfo array of its vkQueueBindSparse
        uint32_t n = rd32(table + 0xa020);
        for (int32_t i = 0; i < (int32_t)n; i++) {
            uint64_t slot = rd64(table + 0xa018) + 0x18ull * (uint32_t)i + 0x10;
            wr64(slot, rd64(table) + 40ull * (uint64_t)(int64_t)(int32_t)rd32(slot));
        }
        if ((int32_t)n > 0) rn_sparse_bind(PTR(rd64(table + 0xa018)), n);
        for (uint32_t i = 0; i < nwrites; i++) rn_sparse_check(writes[i].mtl, writes[i].at, writes[i].size, "a transfer");
        nwrites = 0;
        uint64_t v = 0;
        if (fence) {
            v = ++fence->next;
            fence->target = v;
        }
        stage_watch(cb);
        extern bool rn_transfer_hold(void *cb, void *event, uint64_t v);
        if (!rn_transfer_hold(cb, fence ? fence->event : NULL, v)) {
            { extern __thread int rn_commit_tag; rn_commit_tag = 5; rn_cb_commit(cb); rn_commit_tag = 0; }
            if (fence) rn_queue_signal(fence->event, v);
        }
    }
    (void)arg2;
    RET(done);
}

// A new texture the GPU writes (storage images, render targets) starts as zeros, as fresh Vulkan memory does in
// practice: Metal hands out recycled heap memory, and the engine's temporal passes (the volumetric light history)
// blend into whatever is there. Encoded on its own command buffer, committed before any engine work that uses it.
// RT_RN_NO_ZERO=1 leaves them as Metal hands them out (debugging).
void rn_zero_texture(void *tex) {
    static int off = -1; if (off < 0) off = getenv("RT_RN_NO_ZERO") != NULL;
    if (off) return;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static id<MTLBuffer> zero; static NSUInteger zero_len;
    id<MTLTexture> t = RN_OBJ(id<MTLTexture>, tex);
    if (!t || t.sampleCount > 1 || !(t.usage & (MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget))) return;
    MTLPixelFormat f = t.pixelFormat;
    if (f == MTLPixelFormatDepth32Float_Stencil8 || f == MTLPixelFormatStencil8 || f == MTLPixelFormatX32_Stencil8 ||
        f == MTLPixelFormatDepth32Float || f == MTLPixelFormatDepth16Unorm) return;
    uint32_t bw, bh, bytes; rn_block_of(f, &bw, &bh, &bytes);
    if (!bytes) return;
    bool is3d = t.textureType == MTLTextureType3D;
    NSUInteger slices = is3d ? 1 : t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? t.arrayLength * 6 : t.arrayLength;
    @autoreleasepool {
        pthread_mutex_lock(&mu);
        uint32_t w = (uint32_t)t.width, h = (uint32_t)t.height, d = is3d ? (uint32_t)t.depth : 1;
        NSUInteger bpr = (NSUInteger)((w + bw - 1) / bw) * bytes, bpi = (NSUInteger)((h + bh - 1) / bh) * bpr, need = bpi * d;
        if (need > zero_len) {
            zero_len = MAX(need, (NSUInteger)(4u << 20));
            if (zero) rn_defer_retire((void *)CFBridgingRetain(zero));
            zero = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:zero_len options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
            rn_resident((__bridge void *)zero, true); rn_resident_commit();
        }
        void *cb = rn_cb_new();
        id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
        rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
        static __unsafe_unretained id<MTLBuffer> filled;   // a new zero buffer is filled first (a barrier before the copies)
        if (filled != zero) {
            [b fillBuffer:zero range:NSMakeRange(0, zero_len) value:0];
            (rn_count_site(5), rn_enc_barrier)((__bridge void *)b, RN_ENC_BLIT);
            filled = zero;
        }
        for (NSUInteger mip = 0; mip < t.mipmapLevelCount; mip++) {
            uint32_t mw = MAX(w >> mip, 1u), mh = MAX(h >> mip, 1u), md = is3d ? MAX(d >> mip, 1u) : 1;
            NSUInteger mbpr = (NSUInteger)((mw + bw - 1) / bw) * bytes, mbpi = (NSUInteger)((mh + bh - 1) / bh) * mbpr;
            for (NSUInteger s = 0; s < slices; s++)
                [b copyFromBuffer:zero sourceOffset:0 sourceBytesPerRow:mbpr sourceBytesPerImage:is3d ? mbpi : 0
                       sourceSize:MTLSizeMake(mw, mh, md) toTexture:t destinationSlice:s destinationLevel:mip destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        rn_order_end((__bridge void *)b, RN_ENC_BLIT);
        [b endEncoding]; { extern __thread int rn_commit_tag; rn_commit_tag = 6; rn_cb_commit(cb); rn_commit_tag = 0; }
        pthread_mutex_unlock(&mu);
    }
}
