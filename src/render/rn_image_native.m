// id Tech 7's image creation, native on Metal (RE1 style: the engine's own functions, not the API below them).
//
//   141c49d50  image create (rn_image_create): the engine's image options -> a texture object; writes the format
//              number the engine keeps in idImage+0x128
//   141c48020  idImage::Allocate (rn_image_allocate): the engine's AllocImage bookkeeping (guest), a Metal texture
//              per copy, views (guest CreateViews, for now), and the engine's tail (state tracker, live-image list).
//   141c489d0  idImage::CreateViews (rn_image_views): per copy, the attachment view (mip 0) and the shader view (all
//              mips, the engine's per-format swizzle), as Metal texture views.
//              The engine's memory allocation, memory binding and initial layout transitions are not done: textures
//              own their memory and Metal tracks hazards.
//
// While the engine's views, descriptors and passes still go through the transitional objects in rn_image.m, the
// object handed back is an RnImage (create info filled as the engine would have, so those consumers keep working).
#import <Metal/Metal.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_engine.h"

// The number 141c49d50 stores at *format_out (idImage+0x128) per engine format: kept so the engine's own code that
// still reads it (views, pass formats) sees what it always did. Format 12 depends on the depth cvar byte.
static const uint16_t api_formats[56] = {
    [1] = 109, [2] = 97, [3] = 37, [4] = 37, [5] = 9, [6] = 16, [7] = 16, [8] = 9, [9] = 9, [10] = 131, [11] = 137,
    [13] = 130, [14] = 100, [15] = 83, [16] = 70, [17] = 77, [18] = 4, [19] = 9, [20] = 122, [21] = 76, [22] = 143,
    [23] = 145, [24] = 139, [25] = 141, [26] = 83, [28] = 103, [29] = 98, [30] = 74, [31] = 124, [32] = 43, [33] = 132,
    [34] = 138, [35] = 146, [36] = 144, [53] = 126, [54] = 131, [55] = 13,
};
#define DEPTH_D24_CVAR GA(0x14667eb28ull, 0x146692928ull)

enum {
    G_ALLOC_IMAGE   = GA(0x141c4a310, 0x141c54680),   // idImage::AllocImage(img, opts): options, per-frame block, create per copy
    G_MEM_ALLOC     = GA(0x140357240, 0x1403571b0),   // Mem_Alloc(size, tag)
    G_TRACKER_CTOR  = GA(0x141c47dc0, 0x141c52130),   // ctor of the 0x3453-byte state tracker at idImage+0x130
    G_LOCK          = GA(0x1403e4de0, 0x1403e4cf0),   // (lock, wait) -> acquired
    G_UNLOCK        = GA(0x1403e4e20, 0x1403e4d30),
    G_LIST_GROW     = GA(0x1403570c0, 0x140357030),   // idList::Resize(list, capacity) -> ok
};
// the engine's list of allocated images (idList<idImage *>) and its lock
#define LIVE_LIST   GA(0x143987870ull, 0x143996740ull)   // +0 data, +8 count, +0xc capacity, +0x10 int16 granularity
#define LIVE_LOCK   GA(0x146680e58ull, 0x146694c58ull)
#define LIST_GROW_BY_ONE GA(0x144277360ull, 0x14428b0e0ull)

enum { IMG_KIND = 0x94, IMG_TRACKER = 0x130 };

static MTLTextureDescriptor *desc_of_opts(uint64_t o, MTLPixelFormat pf) {
    uint32_t type = rd32(o + OPT_TYPE), kind = rd32(o + OPT_KIND), usage = rd32(o + OPT_USAGE);
    uint32_t layers = rd32(o + OPT_LAYERS); if (!layers) layers = 1;
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.pixelFormat = pf;
    d.width = MAX(rd32(o + OPT_W), 1u); d.height = MAX(rd32(o + OPT_H), 1u); d.depth = MAX(rd32(o + OPT_D), 1u);
    d.mipmapLevelCount = MAX(rd32(o + OPT_MIPS), 1u);
    d.storageMode = MTLStorageModePrivate;
    switch (type) {
    case 1:  d.textureType = MTLTextureType3D; layers = 1; break;
    case 2:  d.textureType = layers > 1 ? MTLTextureTypeCubeArray : MTLTextureTypeCube; break;
    default: d.textureType = layers > 1 ? MTLTextureType2DArray : MTLTextureType2D; d.depth = 1; break;
    }
    d.arrayLength = layers;
    // the engine views its images in other formats (sRGB/linear, depth or stencil alone): views need PixelFormatView
    MTLTextureUsage u = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    if (kind == 1 || kind == 3) u |= MTLTextureUsageRenderTarget;
    if (usage & 2) {
        u |= MTLTextureUsageShaderWrite;
        if (pf == MTLPixelFormatR32Uint) u |= MTLTextureUsageShaderAtomic;
    }
    d.usage = u;
    // render targets and storage images: no lossless compression (the engine reuses their heap memory; rn_image.m
    // desc_of says why). RT_RN_GPU_COMPRESSION=1: keep it
    if ((u & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)) && !getenv("RT_RN_GPU_COMPRESSION")) d.allowGPUOptimizedContents = NO;
    return d;
}

// create info as 141c49d50 builds it, for the transitional consumers (rn_image.m views, descriptors)
static void fill_ci(VkImageCreateInfo *ci, uint64_t o, uint32_t api) {
    uint32_t type = rd32(o + OPT_TYPE), kind = rd32(o + OPT_KIND), usage = rd32(o + OPT_USAGE);
    VkImageUsageFlags u = kind == 1 ? 0x14 : kind == 3 ? 0x24 : 0x6;
    if (usage & 8) u |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (usage & 0x10) u |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (usage & 2) u |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (type == 1) u |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    *ci = (VkImageCreateInfo){
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = type == 2 ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
        .imageType = type == 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
        .format = (VkFormat)api,
        .extent = {rd32(o + OPT_W), rd32(o + OPT_H), rd32(o + OPT_D)},
        .mipLevels = rd32(o + OPT_MIPS),
        .arrayLayers = (type == 2 ? 6 : 1) * rd32(o + OPT_LAYERS),
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .usage = u,
    };
}

// 141c49d50(const options *, uint32_t *format_out) -> image object (no storage yet: rn_image_allocate gives it a
// texture; the engine's other callers size it, or place it through the transitional memory path)
void rn_image_create(CPU *c) {
    uint64_t o = A0;
    uint32_t f = rd32(o + OPT_FORMAT);
    uint32_t api = f < 56 ? api_formats[f] : 0;
    if (f == 12) api = rd8(DEPTH_D24_CVAR) ? 0x7d : 0x7e;
    wr32(A1, api);
    MTLPixelFormat pf = (MTLPixelFormat)rn_engine_format(f);
    if (!pf) { RN_LOG("image create: engine format %u has no Metal equivalent\n", f); RET(0); return; }
    MTLTextureDescriptor *d = desc_of_opts(o, pf);
    RnImage *im = calloc(1, sizeof *im);
    fill_ci(&im->ci, o, api);
    im->format = (uint32_t)pf;
    MTLSizeAndAlign sa = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) heapTextureSizeAndAlignWithDescriptor:d];
    im->size = sa.size; im->align = sa.align;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    im->desc = RN_RETAIN(d);
    if (d.textureType == MTLTextureType3D) { static int said; if (said++ < 40) RN_LOG("image 3D: engine fmt %u -> mtl %lu, %lux%lux%lu, %lu mips, usage %x\n", f, (unsigned long)pf,
        (unsigned long)d.width, (unsigned long)d.height, (unsigned long)d.depth, (unsigned long)d.mipmapLevelCount, rd32(o + OPT_USAGE)); }
    RET(RN_TOKEN(im));
}

static bool give_texture(RnImage *im) {
    if (!im || im->tex) return im != NULL;
    uint64_t t0_rn_cost_tex = rn_now();
    id<MTLTexture> t = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newTextureWithDescriptor:RN_OBJ(MTLTextureDescriptor *, im->desc)];
    rn_cost(RN_COST_TEX, t0_rn_cost_tex);
    if (!t) { static int said; if (said++ < 20) RN_LOG("image: newTexture failed (fmt %u)\n", im->format); return false; }
    im->tex = RN_RETAIN(t);
    rn_resident(im->tex, true);
    rn_zero_texture(im->tex);
    { extern _Atomic int64_t rn_mem_own_tex; rn_mem_own_tex += im->size; }
    return true;
}

// idList<idImage *>::AddUnique on the engine's live-image list, as Allocate does it (under the list's lock)
static void live_list_add(CPU *c, uint64_t img) {
    uint64_t a[2] = {LIVE_LOCK, 1};
    bool locked = (uint8_t)guest_call(c, G_LOCK, 2, a);
    int32_t n = (int32_t)rd32(LIVE_LIST + 8);
    uint64_t data = rd64(LIVE_LIST);
    bool present = false;
    for (int32_t i = 0; i < n && !present; i++) present = rd64(data + 8ull * i) == img;
    if (!present) {
        int32_t cap = (int32_t)rd32(LIVE_LIST + 0xc);
        bool ok = true;
        if (n == cap) {
            int32_t want;
            int16_t gran = (int16_t)rd16(LIVE_LIST + 0x10);
            if (rd8(LIST_GROW_BY_ONE)) want = cap + 1;
            else if (gran) { want = cap + gran; want -= want % gran; }
            else want = cap == 0 ? 1 : cap >= 0x40000000 ? 0x7fffffff : cap * 2;
            uint64_t g[2] = {LIVE_LIST, (uint32_t)want};
            ok = (uint8_t)guest_call(c, G_LIST_GROW, 2, g);
            n = (int32_t)rd32(LIVE_LIST + 8); cap = (int32_t)rd32(LIVE_LIST + 0xc); data = rd64(LIVE_LIST);
        }
        if (ok && n < cap) { wr64(data + 8ull * n, img); wr32(LIVE_LIST + 8, n + 1); }
    }
    if (locked) { uint64_t u[1] = {LIVE_LOCK}; guest_call(c, G_UNLOCK, 1, u); }
}

// ---- views (141c489d0) ----
// The engine's shader-view swizzle per engine format (CreateViews' jump table at 0x141c48dc8), as Metal swizzles.
// r,g,b,a; storage images (flag bit 1) use the identity.
enum { Z = MTLTextureSwizzleZero, O = MTLTextureSwizzleOne, R = MTLTextureSwizzleRed, G = MTLTextureSwizzleGreen,
       B = MTLTextureSwizzleBlue, A = MTLTextureSwizzleAlpha };
static MTLTextureSwizzleChannels engine_swizzle(uint32_t f) {
    switch (f) {
    case 1: case 2: case 3: case 11: case 23: case 32: case 34: case 35: return (MTLTextureSwizzleChannels){R, G, B, A};
    case 4:  return (MTLTextureSwizzleChannels){G, B, A, R};
    case 5:  return (MTLTextureSwizzleChannels){Z, Z, Z, R};
    case 6:  return (MTLTextureSwizzleChannels){R, R, R, G};
    case 7: case 15: case 17: case 25: case 26: case 28: return (MTLTextureSwizzleChannels){R, G, Z, O};
    case 8:  return (MTLTextureSwizzleChannels){R, R, R, O};
    case 9: case 14: case 16: case 19: case 21: case 24: case 29: case 30: case 55: return (MTLTextureSwizzleChannels){R, R, R, R};
    case 10: case 18: case 20: case 22: case 33: case 36: return (MTLTextureSwizzleChannels){R, G, B, O};
    case 12: case 13: case 31: case 53: return (MTLTextureSwizzleChannels){R, Z, Z, O};
    case 54: return (MTLTextureSwizzleChannels){R, G, B, Z};
    default: return (MTLTextureSwizzleChannels){Z, Z, Z, O};
    }
}
static bool is_depth_format(uint32_t f) { return f == 12 || f == 13 || f == 31 || f == 53; }   // 141bf94e0

// one view of a copy: levels [0, levels), every layer. Transitional RnImageView (ci filled as the engine's), owning
// a retained texture: the image's own when the view is all of it.
static uint64_t make_view(RnImage *im, uint32_t api_format, MTLTextureSwizzleChannels sw, uint32_t levels,
                          VkImageAspectFlags aspect) {
    id<MTLTexture> t = RN_OBJ(id<MTLTexture>, im ? im->tex : NULL);
    if (!t) return 0;
    VkImageViewType vt = t.textureType == MTLTextureType3D ? VK_IMAGE_VIEW_TYPE_3D
                       : t.textureType == MTLTextureTypeCube ? VK_IMAGE_VIEW_TYPE_CUBE
                       : t.textureType == MTLTextureTypeCubeArray ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                       : t.textureType == MTLTextureType2DArray ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    RnImageView *v = calloc(1, sizeof *v);
    v->magic = RN_VIEW_MAGIC;
    v->image = im;
    v->ci = (VkImageViewCreateInfo){
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = (VkImage)(uintptr_t)im, .viewType = vt,
        .format = (VkFormat)api_format,
        .subresourceRange = {aspect, 0, levels, 0, im->ci.arrayLayers},
    };
    bool depth = t.pixelFormat == MTLPixelFormatDepth32Float || t.pixelFormat == MTLPixelFormatDepth16Unorm ||
                 t.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;
    if (depth) sw = (MTLTextureSwizzleChannels){R, G, B, A};   // depth reads are .r; Metal won't swizzle depth
    bool identity = sw.red == R && sw.green == G && sw.blue == B && sw.alpha == A;
    if (identity && levels == t.mipmapLevelCount) v->tex = RN_RETAIN(t);
    else {
        NSUInteger slices = t.textureType == MTLTextureType3D ? 1 : t.arrayLength * (vt == VK_IMAGE_VIEW_TYPE_CUBE || vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY ? 6 : 1);
        id<MTLTexture> tv = [t newTextureViewWithPixelFormat:t.pixelFormat textureType:t.textureType
                                                      levels:NSMakeRange(0, levels) slices:NSMakeRange(0, slices) swizzle:sw];
        if (!tv) { free(v); return 0; }
        v->tex = RN_RETAIN(tv);
    }
    return RN_TOKEN(v);
}

uint64_t rn_view_whole(RnImage *im, uint32_t api_format) {
    RnImage *i = im; uint32_t levels = i && i->tex ? (uint32_t)RN_OBJ(id<MTLTexture>, i->tex).mipmapLevelCount : 1;
    return make_view(im, api_format, (MTLTextureSwizzleChannels){R, G, B, A}, levels, 1);
}

// 141c489d0: idImage::CreateViews(idImage *img)
void rn_image_views(CPU *c) {
    uint64_t img = A0;
    uint32_t flags = rd32(img + IMG_FLAGS), kind = rd32(img + IMG_KIND), f = rd32(img + IMG_OPTS + OPT_FORMAT);
    uint32_t api = rd32(img + IMG_FORMAT), mips = rd32(img + IMG_OPTS + OPT_MIPS);
    bool per_frame = (flags >> 8) & 1, storage = flags & 2;
    if (rd32(img + IMG_OPTS + OPT_TYPE) == 1 && (int32_t)rd32(img + IMG_OPTS + OPT_LAYERS) > 1)
        RN_LOG("image views: 3D texture array (the engine fails here: 'Cannot create 3D texture array')\n");
    VkImageAspectFlags att_aspect = kind == 3 ? (f == 13 ? 6 : 2) : 1;
    VkImageAspectFlags shader_aspect = is_depth_format(f) ? 2 : att_aspect;
    MTLTextureSwizzleChannels identity = {R, G, B, A};
    MTLTextureSwizzleChannels sw = storage ? identity : engine_swizzle(f);
    uint64_t blk = rd64(img + IMG_FRAME), arr = 0;
    if (per_frame) {
        uint64_t m[2] = {0x100, 0x45};
        arr = guest_call(c, G_MEM_ALLOC, 2, m);
        if (arr) memset(PTR(arr), 0, 0x100);
        wr64(img + 0xd0, arr);
    }
    int copies = per_frame ? 32 : 1;
    for (int i = 0; i < copies; i++) {
        RnImage *im = PTR(per_frame ? (blk ? rd64(blk + 0x108 + 8ull * i) : 0) : blk);
        uint64_t att_slot = per_frame ? (blk ? blk + 0x208 + 8ull * i : 0) : img + IMG_VIEW;
        uint64_t sh_slot = per_frame ? (arr ? arr + 8ull * i : 0) : img + 0xd0;
        uint64_t att = (kind != 0 || storage) ? make_view(im, api, identity, 1, att_aspect) : 0;
        uint64_t sh = make_view(im, api, sw, mips ? mips : 1, shader_aspect);
        if (!sh) RN_LOG("image views: none for engine format %u copy %d\n", f, i);
        if (att_slot) wr64(att_slot, att);
        if (sh_slot) wr64(sh_slot, sh);
    }
}

// 141c48020: idImage::Allocate(idImage *img, const options *opts)
void rn_image_allocate(CPU *c) {
    uint64_t img = A0, opts = A1;
    uint64_t a[2] = {img, opts};
    guest_call(c, G_ALLOC_IMAGE, 2, a);   // -> 141c49d50 (rn_image_create) per copy
    uint32_t flags = rd32(img + IMG_FLAGS);
    bool per_frame = (flags >> 8) & 1;
    uint64_t blk = rd64(img + IMG_FRAME);
    int copies = per_frame ? 32 : 1;
    if (per_frame && blk) {
        // the per-frame copies are the image at each dynamic-resolution size (block+0x4: per-copy width/height); the
        // engine binds them all to one memory block sized for the largest. Same here: one placement heap, every copy
        // at offset 0 (the textures keep the heap alive).
        id<MTLDevice> dev = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        NSUInteger size = 0, align = 1;
        for (int i = 0; i < copies; i++) {
            RnImage *im = PTR(rd64(blk + 0x108 + 8ull * i));
            if (im) { size = MAX(size, im->size); align = MAX(align, im->align); }
        }
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = (size + align - 1) / align * align;
        id<MTLHeap> heap = size ? [dev newHeapWithDescriptor:hd] : nil;
        if (heap) rn_resident((__bridge void *)heap, true);   // kept alive by its textures
        bool counted = false;
        for (int i = 0; i < copies; i++) {
            RnImage *im = PTR(rd64(blk + 0x108 + 8ull * i));
            if (!im || im->tex) continue;
            id<MTLTexture> t = [heap newTextureWithDescriptor:RN_OBJ(MTLTextureDescriptor *, im->desc) offset:0];
            if (t) { im->tex = RN_RETAIN(t); rn_zero_texture(im->tex);
                     // (the memory report: the copies share the heap, counted once)
                     extern _Atomic int64_t rn_mem_own_tex; if (!counted) { counted = true; rn_mem_own_tex += im->size; } else im->uncounted = true; }
            else RN_LOG("image allocate: per-frame copy %d (%ux%u, engine format %u) not placed\n", i,
                        rd32(blk + 4 + 8ull * i), rd32(blk + 8 + 8ull * i), rd32(img + IMG_OPTS + OPT_FORMAT));
        }
    } else if (!give_texture(PTR(blk)))
        RN_LOG("image allocate: no texture for %ux%u engine format %u\n", rd32(img + IMG_OPTS + OPT_W),
               rd32(img + IMG_OPTS + OPT_H), rd32(img + IMG_OPTS + OPT_FORMAT));
    // idImage+0xf8..0x127 (the engine's memory record) stays zero: its purge frees memory only when +0xf8 is set
    c->rcx = img; rn_image_views(c);   // rcx was clobbered by the guest calls above
    uint32_t kind = rd32(img + IMG_KIND);
    if (kind - 1 <= 3) {   // render targets and storage images: the engine's per-image state tracker
        uint64_t m[2] = {0x3453, 0x45};
        uint64_t t = guest_call(c, G_MEM_ALLOC, 2, m);
        if (t) { uint64_t k[1] = {t}; t = guest_call(c, G_TRACKER_CTOR, 1, k); }
        wr64(img + IMG_TRACKER, t);
        if (t) for (uint32_t b = 0x30f4; b <= 0x3102; b++) wr8(t + b, 1);
    }
    if (kind != 0) live_list_add(c, img);
    RN_TRACE("image allocate %ux%u fmt %u kind %u%s\n", rd32(img + IMG_OPTS + OPT_W), rd32(img + IMG_OPTS + OPT_H),
             rd32(img + IMG_OPTS + OPT_FORMAT), kind, per_frame ? " per-frame" : "");
}
