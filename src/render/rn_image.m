// Images, image views and samplers: MTLTextures placed in the engine's memory heaps, texture views, MTLSamplerStates.
#import <Metal/Metal.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"

// ---------------- images ----------------
// Views in another pixel format need MTLTextureUsagePixelFormatView on the texture, and that usage alone turns the
// GPU's lossless render target compression off (measured: 10 passes over a 1280x832 colour + depth target 0.25 ms
// compressed, 0.78 ms with this usage). Metal allows these views without it: the same format (any mips, slices,
// swizzle) and RGBA8/BGRA8 <-> their sRGB forms. It is needed for a view of the stencil aspect of a depth-stencil
// image (X32_Stencil8; not MUTABLE_FORMAT on Vulkan) and for a MUTABLE_FORMAT image whose format list (or its
// absence) allows any other format.
static bool srgb_pair(MTLPixelFormat a, MTLPixelFormat b) {
    if (a > b) { MTLPixelFormat t = a; a = b; b = t; }
    return (a == MTLPixelFormatRGBA8Unorm && b == MTLPixelFormatRGBA8Unorm_sRGB) || (a == MTLPixelFormatBGRA8Unorm && b == MTLPixelFormatBGRA8Unorm_sRGB);
}
static bool rn_needs_format_view(VkImageCreateFlags f, MTLPixelFormat pf, const VkImageFormatListCreateInfo *list) {
    if (pf == MTLPixelFormatDepth32Float_Stencil8) return true;
    if (!(f & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)) return false;
    if (!list || !list->viewFormatCount) return true;
    for (uint32_t i = 0; i < list->viewFormatCount; i++) {
        MTLPixelFormat v = (MTLPixelFormat)rn_mtl_format(list->pViewFormats[i]);
        if (v != pf && !srgb_pair(v, pf)) return true;
    }
    return false;
}
static const VkImageFormatListCreateInfo *format_list(const VkImageCreateInfo *ci) {
    for (const VkBaseInStructure *n = ci->pNext; n; n = n->pNext)
        if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) return (const void *)n;
    return NULL;
}
static MTLTextureUsage usage_of(VkImageUsageFlags u, VkImageCreateFlags f, MTLPixelFormat pf, const VkImageFormatListCreateInfo *list) {
    MTLTextureUsage m = MTLTextureUsageShaderRead;   // sampled, copied from, or read in a shader: always readable
    if (u & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
        m |= MTLTextureUsageRenderTarget;
    if (u & VK_IMAGE_USAGE_STORAGE_BIT) {
        m |= MTLTextureUsageShaderWrite;
        // texture atomics: Metal allows them on single-channel 32-bit integer formats only (Vulkan's atomic storage images)
        if (pf == MTLPixelFormatR32Uint || pf == MTLPixelFormatR32Sint) m |= MTLTextureUsageShaderAtomic;
    }
    if (rn_needs_format_view(f, pf, list)) m |= MTLTextureUsagePixelFormatView;
    return m;
}
static MTLTextureDescriptor *desc_of(const VkImageCreateInfo *ci, MTLPixelFormat pf, bool *compressed) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.pixelFormat = pf;
    d.width = ci->extent.width; d.height = ci->extent.height; d.depth = ci->extent.depth;
    d.mipmapLevelCount = ci->mipLevels;
    d.sampleCount = ci->samples;
    d.storageMode = MTLStorageModePrivate;
    d.usage = usage_of(ci->usage, ci->flags, pf, format_list(ci));
    uint32_t layers = ci->arrayLayers;
    bool cube = (ci->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) && layers % 6 == 0;
    switch (ci->imageType) {
    case VK_IMAGE_TYPE_3D: d.textureType = MTLTextureType3D; break;
    case VK_IMAGE_TYPE_1D:   // as 2D (Apple GPUs: 1D textures can't have mips or be render targets)
    default:
        if (ci->samples > 1) d.textureType = layers > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample;
        else if (cube) { d.textureType = layers > 6 ? MTLTextureTypeCubeArray : MTLTextureTypeCube; layers /= 6; }
        else d.textureType = layers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
        break;
    }
    d.arrayLength = layers;
    // the engine's depth buffers it never reads back stay on chip: decided per render pass later, not here
    // Render targets and storage images live in heap memory the engine reuses for other images within a frame (41 GB
    // of images in ~5.5 GB of heaps). Vulkan resets an image that takes such memory over (UNDEFINED layout); Metal's
    // lossless compression keeps metadata in that memory, and an image read before it is written again decodes
    // another image's. So: render targets stay compressed and are cleared where the engine's barrier takes them
    // from UNDEFINED (rn_cmd_barrier; a clear pass rewrites the metadata, checked standalone with two formats over
    // one heap range). Storage images have no such reset (a kernel may write part of one) and stay uncompressed.
    // RT_RN_NO_RT_COMPRESSION=1: render targets uncompressed too. RT_RN_GPU_COMPRESSION=1: everything compressed
    static int mode = -1;
    if (mode < 0) mode = getenv("RT_RN_GPU_COMPRESSION") ? 2 : getenv("RT_RN_NO_RT_COMPRESSION") ? 0 : 1;
    bool target = ci->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    bool storage = ci->usage & VK_IMAGE_USAGE_STORAGE_BIT;
    bool keep = mode == 2 || (mode == 1 && target && !storage && ci->samples == 1 && !(d.usage & MTLTextureUsagePixelFormatView));
    if ((target || storage) && !keep) d.allowGPUOptimizedContents = NO;
    if (compressed) *compressed = mode == 1 && target && keep;
    return d;
}
// vkCreateImage(device, VkImageCreateInfo*, alloc, *image)
RN_POOLED(I_vulkan_1_dll_vkCreateImage) {
    const VkImageCreateInfo *ci = PTR(A1);
    MTLPixelFormat pf = (MTLPixelFormat)rn_mtl_format(ci->format);
    if (!pf) { RN_LOG("vkCreateImage: format %d has no Metal equivalent\n", ci->format); RET(VK_ERROR_FORMAT_NOT_SUPPORTED); return; }
    if (ci->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) RN_LOG("vkCreateImage: sparse image %ux%u (sparse residency not implemented)\n", ci->extent.width, ci->extent.height);
    RnImage *im = calloc(1, sizeof *im);
    im->ci = *ci; im->ci.pNext = NULL; im->ci.pQueueFamilyIndices = NULL;
    im->format = (uint32_t)pf;
    MTLTextureDescriptor *d = desc_of(ci, pf, &im->compressed);
    MTLSizeAndAlign sa = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) heapTextureSizeAndAlignWithDescriptor:d];
    im->size = sa.size; im->align = sa.align;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    im->desc = RN_RETAIN(d);
    *(uint64_t *)PTR(A3) = RN_TOKEN(im);
    RET(VK_SUCCESS);
}
// vkDestroyImage(device, image, alloc)
RN_POOLED(I_vulkan_1_dll_vkDestroyImage) {
    RnImage *im = PTR(A1);
    if (!im) return;
    { extern void rn_bind_log(const char *, void *, void *, uint64_t, uint64_t); if (im->mem) rn_bind_log("-img", im, im->mem, im->offset, im->size); }
    extern _Atomic int64_t rn_mem_placed_img, rn_mem_own_tex;
    if (im->tex) { if (im->mem) rn_mem_placed_img -= im->size; else if (!im->uncounted) rn_mem_own_tex -= im->size; }
    rn_defer_retire(im->tex); im->tex = NULL;   // command buffers don't keep it alive
    if (im->blocks) {   // its texture of blocks (block_texture): on the image's own memory, it kept the whole heap alive
        rn_defer_retire(im->blocks); im->blocks = NULL;
        if (im->staging) { rn_defer_retire(im->staging); im->staging = NULL; }
        pthread_mutex_destroy(&im->block_mu);
    }
    RN_RELEASE(im->desc);
    free(im);
}
// vkGetImageMemoryRequirements(device, image, VkMemoryRequirements*): device-local only (textures live in heaps)
RN_POOLED(I_vulkan_1_dll_vkGetImageMemoryRequirements) {
    RnImage *im = PTR(A1);
    VkMemoryRequirements *r = PTR(A2);
    r->size = im->size; r->alignment = im->align; r->memoryTypeBits = 1u << RN_MEM_PRIVATE;
}
// vkBindImageMemory(device, image, memory, offset)
RN_POOLED(I_vulkan_1_dll_vkBindImageMemory) {
    RnImage *im = PTR(A1); RnMemory *m = PTR(A2); VkDeviceSize off = A3;
    if (!m || !rn_mem_heap_of(m)) { RN_LOG("vkBindImageMemory: memory type %u is not a heap\n", m ? m->type : 99); RET(VK_ERROR_OUT_OF_DEVICE_MEMORY); return; }
    uint64_t t0_rn_cost_tex = rn_now();
    id<MTLTexture> t = [RN_OBJ(id<MTLHeap>, m->heap) newTextureWithDescriptor:RN_OBJ(MTLTextureDescriptor *, im->desc) offset:off];
    rn_cost(RN_COST_TEX, t0_rn_cost_tex);
    if (!t) { RN_LOG("vkBindImageMemory: placing a %ux%u image at %llu failed\n", im->ci.extent.width, im->ci.extent.height, (unsigned long long)off); RET(VK_ERROR_OUT_OF_DEVICE_MEMORY); return; }
    if (im->tex) rn_defer_release(im->tex);
    { extern _Atomic int64_t rn_mem_placed_img, rn_mem_own_tex; if (!im->tex || !im->mem) rn_mem_placed_img += im->size;
      if (im->tex && !im->mem && !im->uncounted) rn_mem_own_tex -= im->size; im->uncounted = false; }
    im->tex = RN_RETAIN(t); im->mem = m; im->offset = off;
    { extern void rn_bind_log(const char *, void *, void *, uint64_t, uint64_t); rn_bind_log("img", im, m, off, im->size); }
    { extern void rn_sparse_overlap(RnMemory *, uint64_t, uint64_t, const char *); rn_sparse_overlap(m, off, im->size, "an image"); }
    rn_zero_texture(im->tex);
    RET(VK_SUCCESS);
}

// ---------------- image views ----------------
static MTLTextureSwizzle swz(VkComponentSwizzle s, MTLTextureSwizzle identity) {
    switch (s) {
    case VK_COMPONENT_SWIZZLE_ZERO: return MTLTextureSwizzleZero;
    case VK_COMPONENT_SWIZZLE_ONE: return MTLTextureSwizzleOne;
    case VK_COMPONENT_SWIZZLE_R: return MTLTextureSwizzleRed;
    case VK_COMPONENT_SWIZZLE_G: return MTLTextureSwizzleGreen;
    case VK_COMPONENT_SWIZZLE_B: return MTLTextureSwizzleBlue;
    case VK_COMPONENT_SWIZZLE_A: return MTLTextureSwizzleAlpha;
    default: return identity;
    }
}
static MTLTextureType view_type(VkImageViewType t, uint32_t samples) {
    switch (t) {
    case VK_IMAGE_VIEW_TYPE_3D: return MTLTextureType3D;
    case VK_IMAGE_VIEW_TYPE_CUBE: return MTLTextureTypeCube;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return MTLTextureTypeCubeArray;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        return samples > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray;
    default: return samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    }
}
// BC1..BC7 (MTLPixelFormatBC1_RGBA .. MTLPixelFormatBC7_RGBAUnorm_sRGB)
static bool block_compressed(MTLPixelFormat f) { return f >= MTLPixelFormatBC1_RGBA && f <= MTLPixelFormatBC7_RGBAUnorm_sRGB; }
// ---------------- block views ----------------
_Atomic int rn_block_views;
// Whether a block-compressed texture and an uncompressed one of a texel per block, placed at the same offset of a
// heap, lay their bytes out alike on this GPU (measured on an M3 Max for BC3 / RGBA32Uint and BC4 / RG32Uint: they
// do): then the engine's writes through block views go straight into the image. Checked once, both texel sizes.
static bool block_alias_ok(id<MTLDevice> dev) {
    static int ok = -1;
    if (ok >= 0) return ok;
    if (getenv("RT_RN_BLOCK_COPY")) return (ok = 0);   // the copies instead (rn_block_flush)
    ok = 1;
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const MTLPixelFormat bc[2] = {MTLPixelFormatBC3_RGBA, MTLPixelFormatBC4_RUnorm}, u[2] = {MTLPixelFormatRGBA32Uint, MTLPixelFormatRG32Uint};
        for (int k = 0; k < 2 && ok; k++) {
            NSUInteger W = 1024, bytes = k ? 8 : 16, n = (W / 4) * (W / 4) * bytes;
            MTLTextureDescriptor *tb = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:bc[k] width:W height:W mipmapped:NO];
            tb.storageMode = MTLStorageModePrivate; tb.usage = MTLTextureUsageShaderRead;
            MTLTextureDescriptor *tu = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:u[k] width:W / 4 height:W / 4 mipmapped:NO];
            tu.storageMode = MTLStorageModePrivate; tu.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new]; hd.type = MTLHeapTypePlacement; hd.storageMode = MTLStorageModePrivate;
            hd.size = MAX([dev heapTextureSizeAndAlignWithDescriptor:tb].size, [dev heapTextureSizeAndAlignWithDescriptor:tu].size);
            id<MTLHeap> h = [dev newHeapWithDescriptor:hd];
            id<MTLTexture> T = [h newTextureWithDescriptor:tb offset:0], U = [h newTextureWithDescriptor:tu offset:0];
            id<MTLBuffer> src = [dev newBufferWithLength:n options:MTLResourceStorageModeShared], dst = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            if (!T || !U || !src || !dst || U.compressionType != 0) { ok = 0; break; }   // (0: lossless; Metal's enum has lossy as 1)
            uint32_t *p = src.contents; for (NSUInteger i = 0; i < n / 4; i++) p[i] = arc4random();
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
            [e copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:(W / 4) * bytes sourceBytesPerImage:n sourceSize:MTLSizeMake(W / 4, W / 4, 1)
                    toTexture:U destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [e copyFromTexture:T sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, W, 1)
                      toBuffer:dst destinationOffset:0 destinationBytesPerRow:(W / 4) * bytes destinationBytesPerImage:n];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            ok = memcmp(src.contents, dst.contents, n) == 0;
        }
    }
    RN_LOG("views: block-compressed images and their texel-per-block views %s\n",
           ok ? "share memory on this GPU (no copies)" : "are laid out differently on this GPU: copied after each pass that writes them");
    return ok;
}
// the image's texture of blocks (made at its first block view): fmt, the view's format, gives the texel size
static id<MTLTexture> block_texture(RnImage *im, MTLPixelFormat fmt, id<MTLTexture> t) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!im->blocks && t.heap && (!im->mem || (__bridge void *)t.heap != im->mem->heap || t.heapOffset != im->offset)) {
        static _Atomic int said; if (said++ < 12) RN_LOG("views: a %ux%u block-compressed image is on heap %p at %lu, its memory record says %p at %llu\n",
            (unsigned)t.width, (unsigned)t.height, (__bridge void *)t.heap, (unsigned long)t.heapOffset, im->mem ? im->mem->heap : NULL, (unsigned long long)im->offset);
    }
    if (!im->blocks && t.mipmapLevelCount == 1 && t.arrayLength == 1 && t.textureType == MTLTextureType2D && t.heap &&
        block_alias_ok(RN_OBJ(id<MTLDevice>, rn_gpu.mtl))) {   // the same memory, nothing to copy
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:MAX(1u, ((uint32_t)t.width + 3) / 4)
                                                                                   height:MAX(1u, ((uint32_t)t.height + 3) / 4) mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
        // only inside the image's own memory: a texture of blocks that needs more (a writable texture can be laid out
        // larger) would write over whatever the engine placed after the image (its draw records, among others)
        MTLSizeAndAlign need = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) heapTextureSizeAndAlignWithDescriptor:d];
        bool fits = need.size <= im->size && need.align && t.heapOffset % need.align == 0;
        { static _Atomic int said; if (said++ < 12) RN_LOG("views: %ux%u block-compressed image (format %d): its memory %llu bytes at %llu of a %lu-byte heap, a texture of blocks needs %lu (alignment %lu): %s\n",
              (unsigned)t.width, (unsigned)t.height, im->ci.format, (unsigned long long)im->size, (unsigned long long)t.heapOffset, (unsigned long)t.heap.size,
              (unsigned long)need.size, (unsigned long)need.align, fits ? "shared" : "too big, copied instead"); }
        id<MTLTexture> b = fits ? [t.heap newTextureWithDescriptor:d offset:t.heapOffset] : nil;   // the image's own heap and place
        if (b && b.compressionType == 0) {
            rn_resident((__bridge void *)b, true); rn_resident_commit();
            im->block_bytes = fmt == MTLPixelFormatRGBA32Uint || fmt == MTLPixelFormatRGBA32Sint || fmt == MTLPixelFormatRGBA32Float ? 16 : 8;
            im->block_levels = 1; im->block_alias = true;
            pthread_mutex_init(&im->block_mu, NULL);
            im->blocks = RN_RETAIN(b);
            static _Atomic int said;
            if (said++ < 8) RN_LOG("views: a block-compressed %ux%u image (format %d) is written through %u-byte texels: a texture of blocks on its own memory\n",
                                   (unsigned)t.width, (unsigned)t.height, im->ci.format, im->block_bytes);
        }
    }
    if (!im->blocks) {
        uint32_t bw = MAX(1u, ((uint32_t)t.width + 3) / 4), bh = MAX(1u, ((uint32_t)t.height + 3) / 4);
        uint32_t levels = 0;   // mips whose block count halves with the image's (down to one block each way)
        while (levels < t.mipmapLevelCount && MAX(1u, bw >> levels) == MAX(1u, (MAX(1u, (uint32_t)t.width >> levels) + 3) / 4) &&
               MAX(1u, bh >> levels) == MAX(1u, (MAX(1u, (uint32_t)t.height >> levels) + 3) / 4)) levels++;
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = t.arrayLength > 1 || t.textureType == MTLTextureType2DArray ? MTLTextureType2DArray : MTLTextureType2D;
        d.pixelFormat = fmt; d.width = bw; d.height = bh; d.mipmapLevelCount = MAX(levels, 1u);
        d.arrayLength = t.arrayLength;
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
        id<MTLDevice> dev = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLTexture> b = [dev newTextureWithDescriptor:d];
        uint32_t bytes = fmt == MTLPixelFormatRGBA32Uint || fmt == MTLPixelFormatRGBA32Sint || fmt == MTLPixelFormatRGBA32Float ? 16 : 8;
        id<MTLBuffer> st = b ? [dev newBufferWithLength:(NSUInteger)bw * bh * bytes options:MTLResourceStorageModePrivate] : nil;
        if (b && st) {
            rn_resident((__bridge void *)b, true); rn_resident((__bridge void *)st, true); rn_resident_commit();
            im->staging = RN_RETAIN(st); im->block_bytes = bytes; im->block_levels = levels;
            pthread_mutex_init(&im->block_mu, NULL);
            im->blocks = RN_RETAIN(b);
            static _Atomic int said;
            if (said++ < 8) RN_LOG("views: a block-compressed %ux%u image (format %d, %u mips) is written through %u-byte texels: a %ux%u texture of blocks, copied in after each pass that writes it\n",
                                   (unsigned)t.width, (unsigned)t.height, im->ci.format, (unsigned)t.mipmapLevelCount, bytes, bw, bh);
        }
    }
    pthread_mutex_unlock(&mu);
    return RN_OBJ(id<MTLTexture>, im->blocks);
}
// a dispatch stored to (may have) block views bound as storage images: their mips are copied in at the next flush.
// Only the small sets: the bindless tables hold sampled images.
void rn_block_mark(struct RnCmd *cmd, struct RnSet **sets, uint32_t nsets) {
    for (uint32_t s = 0; s < nsets; s++) {
        RnSet *set = sets[s];
        if (!set || set->nslot > 256) continue;
        for (uint32_t k = 0; k < set->nslot; k++) {
            const RnSlot *sl = &set->slot[k];
            RnImageView *v = sl->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? sl->obj : NULL;
            if (!v || v->magic != RN_VIEW_MAGIC || !v->block_mips || v->image->block_alias) continue;
            uint32_t i = 0;
            while (i < cmd->nblk && cmd->blk[i].im != v->image) i++;
            if (i == cmd->nblk) {
                if (cmd->nblk == 8) { static _Atomic int said; if (!said++) RN_LOG("views: more than 8 block-compressed images written between barriers\n"); continue; }
                cmd->blk[cmd->nblk++].im = v->image; cmd->blk[i].mips = 0;
            }
            cmd->blk[i].mips |= v->block_mips;
        }
    }
}
// copies each written mip into its image (texture of blocks -> buffer -> image: Metal copies no texture to one of
// another format), after the dispatches that wrote it and before what comes next. enc: a compute encoder.
void rn_block_flush(struct RnCmd *cmd, void *enc) {
    if (!cmd->nblk || !enc) return;
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)enc;
    rn_enc_barrier(enc, RN_ENC_COMPUTE);
    for (uint32_t i = 0; i < cmd->nblk; i++) {
        RnImage *im = cmd->blk[i].im;
        id<MTLTexture> b = RN_OBJ(id<MTLTexture>, im->blocks), t = RN_OBJ(id<MTLTexture>, im->tex);
        id<MTLBuffer> st = RN_OBJ(id<MTLBuffer>, im->staging);
        if (!b || !t || !st) continue;
        pthread_mutex_lock(&im->block_mu);   // (one staging buffer an image: copies of it go one at a time on the CPU side too)
        for (uint32_t mip = 0; mip < im->block_levels; mip++) {
            if (!(cmd->blk[i].mips >> mip & 1)) continue;
            uint32_t bw = MAX(1u, (uint32_t)b.width >> mip), bh = MAX(1u, (uint32_t)b.height >> mip);
            uint32_t w = MAX(1u, (uint32_t)t.width >> mip), h = MAX(1u, (uint32_t)t.height >> mip);
            NSUInteger row = (NSUInteger)bw * im->block_bytes;
            for (NSUInteger slice = 0; slice < MAX(b.arrayLength, 1ul); slice++) {
                [e copyFromTexture:b sourceSlice:slice sourceLevel:mip sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(bw, bh, 1)
                          toBuffer:st destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * bh];
                rn_enc_barrier(enc, RN_ENC_COMPUTE);
                [e copyFromBuffer:st sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * bh sourceSize:MTLSizeMake(w, h, 1)
                        toTexture:t destinationSlice:slice destinationLevel:mip destinationOrigin:MTLOriginMake(0, 0, 0)];
                rn_enc_barrier(enc, RN_ENC_COMPUTE);
            }
        }
        pthread_mutex_unlock(&im->block_mu);
    }
    static _Atomic uint64_t flushes, images;
    images += cmd->nblk;
    if (++flushes % 600 == 0) RN_LOG("views: %llu flushes of block textures so far (%llu image copies, %llu MB each way at most)\n",
                                    (unsigned long long)flushes, (unsigned long long)images, (unsigned long long)images * 64);
    cmd->nblk = 0;
}
// vkCreateImageView(device, VkImageViewCreateInfo*, alloc, *view)
RN_POOLED(I_vulkan_1_dll_vkCreateImageView) {
    const VkImageViewCreateInfo *ci = PTR(A1);
    RnImage *im = (RnImage *)(uintptr_t)ci->image;
    RnImageView *v = rn_pool_get(RN_POOL_VIEW, sizeof *v);
    v->magic = RN_VIEW_MAGIC;
    v->image = im; v->ci = *ci; v->ci.pNext = NULL;
    id<MTLTexture> t = RN_OBJ(id<MTLTexture>, im->tex);
    if (!t) { RN_LOG("vkCreateImageView: image has no memory bound\n"); free(v); RET(VK_ERROR_INITIALIZATION_FAILED); return; }
    MTLPixelFormat pf = (MTLPixelFormat)rn_mtl_format(ci->format);
    // depth/stencil formats viewed as one aspect
    if (pf == MTLPixelFormatDepth32Float_Stencil8 && ci->subresourceRange.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT) pf = MTLPixelFormatX32_Stencil8;
    if (pf == MTLPixelFormatX32_Stencil8) {   // (what keeps depth-stencil targets uncompressed: rn_needs_format_view)
        static _Atomic int said; if (!said++) RN_LOG("views: the engine views the stencil aspect of a %ux%u depth-stencil image\n", im->ci.extent.width, im->ci.extent.height);
    }
    if (pf != t.pixelFormat && !srgb_pair(pf, t.pixelFormat) && !(t.usage & MTLTextureUsagePixelFormatView)) {
        static _Atomic int said; if (said++ < 8) RN_LOG("vkCreateImageView: format %d view of an image of format %d made without MUTABLE_FORMAT (flags 0x%x)\n", ci->format, im->ci.format, im->ci.flags);
    }
    VkImageSubresourceRange r = ci->subresourceRange;
    uint32_t levels = r.levelCount == VK_REMAINING_MIP_LEVELS ? im->ci.mipLevels - r.baseMipLevel : r.levelCount;
    uint32_t layers = r.layerCount == VK_REMAINING_ARRAY_LAYERS ? im->ci.arrayLayers - r.baseArrayLayer : r.layerCount;
    if (im->ci.imageType == VK_IMAGE_TYPE_3D) layers = 1;
    MTLTextureType tt = view_type(ci->viewType, im->ci.samples);
    if (block_compressed(t.pixelFormat) && !block_compressed(pf)) {
        // An uncompressed view of a block-compressed image (Vulkan's block-texel view compatibility: Indy's MOTOR
        // compresses textures on the GPU, writing one 64 or 128-bit texel per 4x4 block: the terrain's virtual texture
        // caches). Metal has no such view: the image gets a texture of its own, a texel per block for each of its
        // mips down to one block, which every such view looks at, and which is copied into the image after the
        // passes that store to it (rn_block_flush)
        id<MTLTexture> blocks = block_texture(im, pf, t);
        uint32_t top = r.baseMipLevel + levels;
        if (!blocks || top > im->block_levels) {
            static _Atomic int said; if (said++ < 4) RN_LOG("views: format %d view of a block-compressed %ux%u image (format %d, mips %u..%u): no texture for it\n",
                ci->format, im->ci.extent.width, im->ci.extent.height, im->ci.format, r.baseMipLevel, top - 1);
            free(v); RET(VK_ERROR_FORMAT_NOT_SUPPORTED); return;
        }
        MTLTextureType bt = tt == MTLTextureType2D && blocks.textureType == MTLTextureType2DArray ? MTLTextureType2DArray : tt;
        id<MTLTexture> tv = [blocks newTextureViewWithPixelFormat:pf textureType:bt levels:NSMakeRange(r.baseMipLevel, levels)
                                                           slices:NSMakeRange(r.baseArrayLayer, layers)];
        if (!tv) { RN_LOG("views: no view of a block texture (format %d)\n", ci->format); free(v); RET(VK_ERROR_FORMAT_NOT_SUPPORTED); return; }
        v->tex = RN_RETAIN(tv);
        v->block_mips = ((1u << levels) - 1) << r.baseMipLevel;
        rn_block_views = 1;
        *(uint64_t *)PTR(A3) = RN_TOKEN(v);
        RET(VK_SUCCESS);
        return;
    }
    MTLTextureSwizzleChannels sw = {swz(ci->components.r, MTLTextureSwizzleRed), swz(ci->components.g, MTLTextureSwizzleGreen),
                                    swz(ci->components.b, MTLTextureSwizzleBlue), swz(ci->components.a, MTLTextureSwizzleAlpha)};
    bool identity = sw.red == MTLTextureSwizzleRed && sw.green == MTLTextureSwizzleGreen && sw.blue == MTLTextureSwizzleBlue &&
                    sw.alpha == MTLTextureSwizzleAlpha;
    if (pf == t.pixelFormat && tt == t.textureType && identity && r.baseMipLevel == 0 && levels == t.mipmapLevelCount &&
        r.baseArrayLayer == 0 && layers == im->ci.arrayLayers) {
        v->tex = RN_RETAIN(t);   // the whole image as it is
    } else {
        id<MTLTexture> tv = [t newTextureViewWithPixelFormat:pf textureType:tt levels:NSMakeRange(r.baseMipLevel, levels)
                                                      slices:NSMakeRange(r.baseArrayLayer, layers) swizzle:sw];
        if (!tv) { RN_LOG("vkCreateImageView: no view (format %d, type %d)\n", ci->format, ci->viewType); free(v); RET(VK_ERROR_FORMAT_NOT_SUPPORTED); return; }
        v->tex = RN_RETAIN(tv);
    }
    *(uint64_t *)PTR(A3) = RN_TOKEN(v);
    RET(VK_SUCCESS);
}
// (a view's or sampler's resource id may be in argument buffers of command buffers recorded or in flight, which
// don't keep it alive: released once those have run)
RN_POOLED(I_vulkan_1_dll_vkDestroyImageView) { RnImageView *v = PTR(A1); if (v) { v->magic = 0; rn_defer_release(v->tex); v->tex = NULL; rn_pool_put(RN_POOL_VIEW, v, sizeof *v); } }

// ---------------- samplers ----------------
static MTLSamplerAddressMode address(VkSamplerAddressMode m) {
    switch (m) {
    case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: return MTLSamplerAddressModeMirrorRepeat;
    case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: return MTLSamplerAddressModeClampToEdge;
    case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER: return MTLSamplerAddressModeClampToBorderColor;
    case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: return MTLSamplerAddressModeMirrorClampToEdge;
    default: return MTLSamplerAddressModeRepeat;
    }
}
// vkCreateSampler(device, VkSamplerCreateInfo*, alloc, *sampler)
RN_POOLED(I_vulkan_1_dll_vkCreateSampler) {
    const VkSamplerCreateInfo *ci = PTR(A1);
    MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
    d.minFilter = ci->minFilter == VK_FILTER_LINEAR ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    d.magFilter = ci->magFilter == VK_FILTER_LINEAR ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    d.mipFilter = ci->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
    d.sAddressMode = address(ci->addressModeU); d.tAddressMode = address(ci->addressModeV); d.rAddressMode = address(ci->addressModeW);
    d.maxAnisotropy = ci->anisotropyEnable ? (NSUInteger)(ci->maxAnisotropy < 1 ? 1 : ci->maxAnisotropy > 16 ? 16 : ci->maxAnisotropy) : 1;
    d.lodMinClamp = ci->minLod; d.lodMaxClamp = ci->maxLod;
    if (ci->compareEnable) d.compareFunction = (MTLCompareFunction)rn_compare(ci->compareOp);
    switch (ci->borderColor) {
    case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE: case VK_BORDER_COLOR_INT_OPAQUE_WHITE: d.borderColor = MTLSamplerBorderColorOpaqueWhite; break;
    case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: case VK_BORDER_COLOR_INT_OPAQUE_BLACK: d.borderColor = MTLSamplerBorderColorOpaqueBlack; break;
    default: d.borderColor = MTLSamplerBorderColorTransparentBlack; break;
    }
    d.supportArgumentBuffers = YES;   // id Tech 7's descriptor sets become argument buffers
    // The engine's min / max samplers (VkSamplerReductionModeCreateInfo): its depth pyramid for occlusion culling is
    // built and read through a maximum sampler, one sample for a 2x2 footprint. Averaged instead, the pyramid says
    // occluders are nearer than they are, and visible geometry is culled (terrain popping in and out at edges).
    uint8_t reduce = 0;
    for (const VkBaseInStructure *n = ci->pNext; n; n = n->pNext)
        if (n->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO) reduce = (uint8_t)((const VkSamplerReductionModeCreateInfo *)n)->reductionMode;
    if (@available(macOS 26.0, *)) {
        for (const VkBaseInStructure *n = ci->pNext; n; n = n->pNext) if (n->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO) {
            VkSamplerReductionMode m = ((const VkSamplerReductionModeCreateInfo *)n)->reductionMode;
            if (m == VK_SAMPLER_REDUCTION_MODE_MIN) d.reductionMode = MTLSamplerReductionModeMinimum;
            else if (m == VK_SAMPLER_REDUCTION_MODE_MAX) d.reductionMode = MTLSamplerReductionModeMaximum;
            static _Atomic int said;
            if (m && said++ < 4) RN_LOG("vkCreateSampler: %s sampler (min filter %d, mag %d, mip %d)\n", m == VK_SAMPLER_REDUCTION_MODE_MIN ? "minimum" : "maximum", ci->minFilter, ci->magFilter, ci->mipmapMode);
        }
    }
    if (@available(macOS 26.0, *)) { if (rn_lod_bias()) d.lodBias = ci->mipLodBias; }   // the engine biases its material samplers (-1: a mip sharper, for its TAA)
    RnSampler *s = rn_pool_get(RN_POOL_SAMPLER, sizeof *s);
    s->mtl = RN_RETAIN([RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newSamplerStateWithDescriptor:d]);
    s->ci = *ci; s->ci.pNext = NULL; s->reduce = reduce;
    *(uint64_t *)PTR(A3) = RN_TOKEN(s);
    RET(VK_SUCCESS);
}
RN_POOLED(I_vulkan_1_dll_vkDestroySampler) { RnSampler *s = PTR(A1); if (s) { rn_defer_release(s->mtl); s->mtl = NULL; rn_pool_put(RN_POOL_SAMPLER, s, sizeof *s); } }

// VkCompareOp -> MTLCompareFunction
uint32_t rn_compare(VkCompareOp op) {
    static const MTLCompareFunction m[] = {MTLCompareFunctionNever, MTLCompareFunctionLess, MTLCompareFunctionEqual,
        MTLCompareFunctionLessEqual, MTLCompareFunctionGreater, MTLCompareFunctionNotEqual, MTLCompareFunctionGreaterEqual,
        MTLCompareFunctionAlways};
    return (uint32_t)(op <= VK_COMPARE_OP_ALWAYS ? m[op] : MTLCompareFunctionAlways);
}
