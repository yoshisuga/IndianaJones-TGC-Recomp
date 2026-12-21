// id Tech 8's swap chain on Metal (Engine -> Metal, as DOOM Eternal's renderer).
//
//   setup    vkCreateSwapchainKHR / vkGetSwapchainImagesKHR / vkDestroySwapchainKHR are one-off setup natives (as the
//            device's are): the swap chain's images are textures of the renderer's own, and the window's CAMetalLayer
//            is set up for the format, color space and present mode the engine asked for.
//   frame    the engine's acquire sites (F_140c9f0xx) and present sites (F_140c9f5xx) are patched (tools: patches.txt):
//            acquire hands out the next image (nothing to wait for: the queue runs in commit order), present copies
//            the image into the layer's next drawable once the frame's work has run, and presents it.
#include <stdatomic.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"

void *rn_dbg_snap_target(void *tex); void rn_dbg_snap_written(void *copy);   // rn_debug.m

#define SWAP_MAX 4
typedef struct RnSwapchain {
    RnSurface *surf;
    uint32_t w, h, n, next;
    VkFormat format;
    RnImage *img[SWAP_MAX];
} RnSwapchain;

static MTLPixelFormat swap_pixel_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return MTLPixelFormatRGB10A2Unorm;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return MTLPixelFormatRGBA16Float;
    case VK_FORMAT_B8G8R8A8_SRGB: return MTLPixelFormatBGRA8Unorm_sRGB;
    default: return MTLPixelFormatBGRA8Unorm;
    }
}

static RnImage *swap_image(uint32_t w, uint32_t h, VkFormat format) {
    MTLPixelFormat pf = swap_pixel_format(format);
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    RnImage *im = calloc(1, sizeof *im);
    im->ci = (VkImageCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = format,
        .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT};
    im->format = pf;
    im->desc = RN_RETAIN(d);
    im->tex = RN_RETAIN([RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newTextureWithDescriptor:d]);
    rn_resident(im->tex, true);
    return im;
}

// vkCreateSwapchainKHR(device, VkSwapchainCreateInfoKHR*, alloc, *swapchain)
void I_vulkan_1_dll_vkCreateSwapchainKHR(CPU *c) {
    const VkSwapchainCreateInfoKHR *ci = PTR(A1);
    RnSurface *surf = (RnSurface *)(uintptr_t)ci->surface;
    if (!surf || !surf->layer) { RET(VK_ERROR_SURFACE_LOST_KHR); return; }
    RnSwapchain *s = calloc(1, sizeof *s);
    s->surf = surf; s->w = ci->imageExtent.width; s->h = ci->imageExtent.height; s->format = ci->imageFormat;
    s->n = MIN(MAX(ci->minImageCount, 2u), (uint32_t)SWAP_MAX);
    @autoreleasepool {
        CAMetalLayer *layer = (__bridge CAMetalLayer *)surf->layer;
        bool pq = ci->imageColorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
        bool scrgb = ci->imageColorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
        layer.device = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        layer.pixelFormat = swap_pixel_format(ci->imageFormat);
        layer.wantsExtendedDynamicRangeContent = pq || scrgb;
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(pq ? kCGColorSpaceITUR_2100_PQ : scrgb ? kCGColorSpaceExtendedLinearSRGB : kCGColorSpaceSRGB);
        layer.colorspace = cs; CGColorSpaceRelease(cs);
        layer.framebufferOnly = NO;                      // present copies into the drawable
        layer.drawableSize = CGSizeMake(s->w, s->h);     // Core Animation scales it to the window
        layer.maximumDrawableCount = 3;
        layer.displaySyncEnabled = ci->presentMode == VK_PRESENT_MODE_FIFO_KHR || ci->presentMode == VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        for (uint32_t i = 0; i < s->n; i++) s->img[i] = swap_image(s->w, s->h, s->format);
        // Cleared to black once: Indy's MOTOR draws its 16:9 picture into part of the image and never writes the rest
        // (the letterbox bars), which on Windows is fresh zeroed memory; a new Metal texture holds anything
        {
            static id<MTLCommandQueue> clear_queue;
            if (!clear_queue) clear_queue = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newCommandQueue];
            id<MTLCommandBuffer> cb = [clear_queue commandBuffer];
            for (uint32_t i = 0; i < s->n; i++) {
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = RN_OBJ(id<MTLTexture>, s->img[i]->tex);
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
        RN_LOG("swap chain: %ux%u, %u images, format %d, color space %d, vsync %s\n", s->w, s->h, s->n, ci->imageFormat,
               ci->imageColorSpace, layer.displaySyncEnabled ? "on" : "off");
    }
    *(uint64_t *)PTR(A3) = RN_TOKEN(s);
    RET(VK_SUCCESS);
}

// vkGetSwapchainImagesKHR(device, swapchain, *count, images)
void I_vulkan_1_dll_vkGetSwapchainImagesKHR(CPU *c) {
    RnSwapchain *s = PTR(A1);
    uint32_t *count = PTR(A2);
    uint64_t *out = PTR(A3);
    if (!out) { *count = s->n; RET(VK_SUCCESS); return; }
    uint32_t n = MIN(*count, s->n);
    for (uint32_t i = 0; i < n; i++) out[i] = RN_TOKEN(s->img[i]);
    *count = n;
    RET(n < s->n ? VK_INCOMPLETE : VK_SUCCESS);
}

// vkDestroySwapchainKHR(device, swapchain, alloc): the images may still be named by views the engine holds this
// frame; they are left alive
void I_vulkan_1_dll_vkDestroySwapchainKHR(CPU *c) { free(PTR(A1)); }

// the engine's vkAcquireNextImageKHR sites (device, swapchain, timeout, semaphore, fence, *index): the next image.
// The queue runs in commit order, so nothing waits on the semaphore; it and the fence are signaled with the work so far.
uint64_t rn_swapchain_acquire(uint64_t swapchain, uint64_t semaphore, uint64_t fence, uint64_t index) {
    RnSwapchain *s = PTR(swapchain);
    if (!s) return (uint64_t)(int64_t)VK_ERROR_OUT_OF_DATE_KHR;
    wr32(index, s->next);
    s->next = (s->next + 1) % s->n;
    RnSync *sem = PTR(semaphore), *f = PTR(fence);
    if (sem) { uint64_t v = ++sem->next; rn_queue_signal(sem->event, v); }
    if (f) { uint64_t v = ++f->next; rn_queue_signal(f->event, v); f->target = v; }
    return VK_SUCCESS;
}

// Frame generation (rn_streamline.m, Metal 4): the frame MetalFX made between the last real frame and this one goes
// into a drawable of its own, presented before the real one. With vsync each takes the next refresh. Without, the real
// one waits until the generated one has been up for half the game's frame time, measured between presents without the
// time spent here waiting for drawables (with that time in, the wait fed back into it and the game slowed down).
static double fg_entry, fg_blocked, fg_frame;   // this present's start, its drawable waits, the frame time (average)
static void fg_time_present(void) {
    double now = CFAbsoluteTimeGetCurrent(), dt = fg_entry ? now - fg_entry - fg_blocked : 0;
    fg_entry = now; fg_blocked = 0;
    if (dt > 0 && dt < 0.25) fg_frame = fg_frame ? fg_frame * 0.9 + dt * 0.1 : dt;
}
// what reaches the screen while frame generation runs, logged every 5 seconds
static _Atomic uint32_t fg_shown[2];   // real, generated
static void fg_count(id<CAMetalDrawable> d, int generated) {
    [d addPresentedHandler:^(id<MTLDrawable> dr) { if (dr.presentedTime > 0) fg_shown[generated]++; }];
    static double t0; double now = CFAbsoluteTimeGetCurrent();
    if (!t0) t0 = now;
    if (now - t0 >= 5) {
        uint32_t r = atomic_exchange(&fg_shown[0], 0), g = atomic_exchange(&fg_shown[1], 0);
        RN_LOG("frame generation: on screen in %.1f s: %u real, %u generated (%.1f fps shown); game frame %.1f ms\n",
               now - t0, r, g, (r + g) / (now - t0), fg_frame * 1000);
        t0 = now;
    }
}
// gen (written by gc's work) into d, then d presented; gc is committed. split: the copy on the present queue
static void present_generated(id<CAMetalDrawable> d, id<MTLTexture> gen, void *gc, bool split) {
    NSUInteger w = MIN(gen.width, d.texture.width), h = MIN(gen.height, d.texture.height);
    id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)rn_mtl_queue4();
    if (split) {
        static id<MTLSharedEvent> done; static uint64_t at;
        if (!done) done = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newSharedEvent];
        rn_cb_commit(gc);
        [q signalEvent:done value:++at];
        id<MTL4CommandQueue> qp = (__bridge id<MTL4CommandQueue>)rn_mtl_queue4_present();
        void *pc = rn_cb_new();
        id<MTLBlitCommandEncoder> pb = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(pc, RN_ENC_BLIT, nil, NULL);
        [pb copyFromTexture:gen sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                  toTexture:d.texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [pb endEncoding];
        [qp waitForEvent:done value:at];
        [qp waitForDrawable:d];
        rn_cb_commit_present(pc);
        [qp signalDrawable:d];
    } else {
        id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(gc, RN_ENC_BLIT, nil, NULL);
        rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
        [b copyFromTexture:gen sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                 toTexture:d.texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        rn_order_end((__bridge void *)b, RN_ENC_BLIT);
        [b endEncoding];
        [q waitForDrawable:d];
        rn_cb_commit(gc);
        [q signalDrawable:d];
    }
    fg_count(d, 1);
    [d present];
}

// the engine's vkQueuePresentKHR sites (queue, VkPresentInfoKHR*): each swap chain's image into its layer's next
// drawable, after the work committed so far
uint64_t rn_swapchain_present(uint64_t queue, uint64_t info) {
    (void)queue;
    const VkPresentInfoKHR *pi = PTR(info);
    rn_dbg_frame_presented();
    fg_time_present();
    for (uint32_t i = 0; pi && i < pi->swapchainCount; i++) {
        RnSwapchain *s = (RnSwapchain *)(uintptr_t)pi->pSwapchains[i];
        uint32_t idx = pi->pImageIndices[i];
        if (pi->pResults) pi->pResults[i] = VK_SUCCESS;
        if (!s || idx >= s->n) continue;
        @autoreleasepool {
            CAMetalLayer *layer = (__bridge CAMetalLayer *)s->surf->layer;
            uint64_t t0_nd = rn_now();
            id<CAMetalDrawable> d = [layer nextDrawable];
            rn_wait_add(RN_WAIT_DRAWABLE, rn_now() - t0_nd);
            fg_blocked += (rn_now() - t0_nd) / 1e9;
            id<MTLTexture> src = RN_OBJ(id<MTLTexture>, s->img[idx]->tex);
            if (!d || !src) {   // nothing to present into: the frame's record buffers are zeroed all the same (rn_draw.m)
                extern void rn_ind_frame_end(void *);
                void *cb = rn_cb_new();
                id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
                rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
                rn_ind_frame_end((__bridge void *)b);
                rn_order_guard((__bridge void *)b);
                rn_order_end((__bridge void *)b, RN_ENC_BLIT);
                [b endEncoding];
                rn_cb_commit(cb);
                continue;
            }
            // The queue has to wait for the drawable before the copy into it, and everything committed after
            // that wait (the next frame) waits with it, for as long as the display holds the drawable. The copy
            // therefore goes to a queue of its own, which waits for this frame's work (an event) and the drawable.
            // RT_RN_ONE_QUEUE=1 or the file presentq holding 0: on the main queue, as before.
            static int split = -1; static uint32_t polls;
            if (split < 0) split = rn_mtl_queue4_present() && !getenv("RT_RN_ONE_QUEUE");
            if (rn_mtl_queue4_present() && ++polls % 120 == 0) {
                static char path[512];
                if (!path[0]) snprintf(path, sizeof path, "%s/Library/Caches/IndianaJonesTGC-recomp/presentq", getenv("HOME") ? getenv("HOME") : "/tmp");
                FILE *pf = fopen(path, "r"); int v;
                if (pf) { if (fscanf(pf, "%d", &v) == 1 && (v != 0) != split) { split = v != 0; RN_LOG("present copy: %s (live)\n", split ? "on its own queue" : "on the main queue"); } fclose(pf); }
            }
            double hold = 0;   // frame generation without vsync: how long the generated frame stays up
            {   // frame generation
                extern void *rn_sl_frame_gen(void *cb, void *backbuffer);
                static __weak CAMetalLayer *resident_layer0;
                if (resident_layer0 != layer) { if (@available(macOS 26.0, *)) rn_mtl_residency((__bridge void *)layer.residencySet); resident_layer0 = layer; }
                void *gc = rn_cb_new();
                id<MTLTexture> gen = (__bridge id<MTLTexture>)rn_sl_frame_gen(gc, (__bridge void *)src);
                if (gen) {
                    present_generated(d, gen, gc, split);
                    if (!layer.displaySyncEnabled) hold = fg_frame / 2;
                    uint64_t t1 = rn_now();
                    d = [layer nextDrawable];   // (and the real frame into another)
                    fg_blocked += (rn_now() - t1) / 1e9;
                    if (d) fg_count(d, 0);
                    if (!d) {   // as above, with nothing to present into
                        extern void rn_ind_frame_end(void *);
                        void *cb = rn_cb_new();
                        id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
                        rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
                        rn_ind_frame_end((__bridge void *)b);
                        rn_order_guard((__bridge void *)b);
                        rn_order_end((__bridge void *)b, RN_ENC_BLIT);
                        [b endEncoding];
                        rn_cb_commit(cb);
                        continue;
                    }
                } else rn_cb_drop(gc);
            }
            void *cb = rn_cb_new();
            id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
            rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
            NSUInteger w = MIN(src.width, d.texture.width), h = MIN(src.height, d.texture.height);
            if (!split) [b copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                     toTexture:d.texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            void *snap = rn_dbg_snap_target((__bridge void *)src);   // snap-now (rn_debug.m)
            if (snap) [b copyFromTexture:src toTexture:(__bridge id<MTLTexture>)snap];
            { extern void rn_dbg_stage_copy(void *); rn_dbg_stage_copy((__bridge void *)b); }   // RT_RN_STAGES (rn_debug.m)
            { extern void rn_ind_frame_end(void *); rn_ind_frame_end((__bridge void *)b); }   // indirect count draws (rn_draw.m)
            rn_order_guard((__bridge void *)b);
            rn_order_end((__bridge void *)b, RN_ENC_BLIT);
            [b endEncoding];
            {   // the queue waits for the drawable, signals it after the copy; then it's presented
                static __weak CAMetalLayer *resident_layer;
                if (resident_layer != layer) { if (@available(macOS 26.0, *)) rn_mtl_residency((__bridge void *)layer.residencySet); resident_layer = layer; }
                id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)rn_mtl_queue4();
                if (split) {
                    static id<MTLSharedEvent> done; static uint64_t at;
                    if (!done) done = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newSharedEvent];
                    rn_cb_commit(cb);
                    [q signalEvent:done value:++at];   // (the frame's image is written)
                    id<MTL4CommandQueue> qp = (__bridge id<MTL4CommandQueue>)rn_mtl_queue4_present();
                    void *pc = rn_cb_new();
                    id<MTLBlitCommandEncoder> pb = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(pc, RN_ENC_BLIT, nil, NULL);
                    [pb copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                              toTexture:d.texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                    rn_trace_end((__bridge void *)pb);
                    [pb endEncoding];
                    [qp waitForEvent:done value:at];
                    [qp waitForDrawable:d];
                    rn_cb_commit_present(pc);
                    [qp signalDrawable:d];
                } else {
                    extern __thread int rn_commit_tag;
                    [q waitForDrawable:d];
                    rn_commit_tag = 1; rn_cb_commit(cb); rn_commit_tag = 0;
                    [q signalDrawable:d];
                }
                if (snap) rn_dbg_snap_written(snap);
                { extern void rn_dbg_stage_written(void); rn_dbg_stage_written(); }
                {   // (slot 7: the present call itself)
                    extern _Atomic uint64_t rn_call_ns[8], rn_call_max[8], rn_call_n[8];
                    uint64_t t0 = rn_now();
                    if (hold > 0) [d presentAfterMinimumDuration:hold]; else [d present];
                    uint64_t dt = rn_now() - t0;
                    rn_call_ns[7] += dt; rn_call_n[7]++;
                    uint64_t mx = rn_call_max[7]; while (dt > mx && !atomic_compare_exchange_weak(&rn_call_max[7], &mx, dt)) {}
                }
            }
        }
    }
    static _Atomic uint64_t n;
    if (++n % 600 == 1) RN_LOG("present: %llu frames\n", (unsigned long long)n);
    { extern _Atomic uint64_t rn_capture_presents; rn_capture_presents++; }   // the shader capture run (rn_shader.m)
    return VK_SUCCESS;
}
