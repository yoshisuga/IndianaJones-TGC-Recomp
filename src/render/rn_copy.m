// Image copies the engine records into a context's command buffer (RE1 style: at the engine's call sites, from the
// region description the engine built). A blit encoder on the context's Metal command buffer; the next pass ends it.
#import <Metal/Metal.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"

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
bool rn_all_barriers(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_ALL_BARRIERS") != NULL; return v; }
static id<MTLBlitCommandEncoder> blit_for(RnCmd *cmd, void *src, void *dst) {
    bool joined = cmd->enc && cmd->enc_kind == RN_ENC_BLIT;
    id<MTLBlitCommandEncoder> b = blit_on(cmd);
    if (!joined) cmd->nblit_read = cmd->nblit_wrote = 0;
    else {
        bool after = rn_all_barriers() || cmd->nblit_read == 16 || cmd->nblit_wrote == 16;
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
            if (!b) b = blit_for(cmd, sb->mtl, db->mtl);
            rn_sparse_check(sb->mtl, so, r->size, "a copy (source)"); rn_sparse_check(db->mtl, dof, r->size, "a copy (destination)");
            [b copyFromBuffer:s sourceOffset:so toBuffer:d destinationOffset:dof size:r->size];
        }
    }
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
        if (size) {
            id<MTLBlitCommandEncoder> b = blit_for(cmd, NULL, db->mtl);
            rn_sparse_check(db->mtl, at, size, "a fill");
            [b fillBuffer:d range:NSMakeRange(at, size) value:(uint8_t)v];
        }
    }
}
void I_vulkan_1_dll_vkCmdCopyBuffer(CPU *c) { rn_copy_buffer(A0, A1, A2, (uint32_t)A3, AN(4)); RET(0); }
void I_vulkan_1_dll_vkCmdCopyImage(CPU *c) { rn_copy_image(A0, A1, A3, (uint32_t)AN(5), AN(6)); RET(0); }
