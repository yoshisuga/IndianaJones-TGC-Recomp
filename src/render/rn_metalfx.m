// MetalFX temporal upscaling: the scaler behind the game's DLSS Super Resolution (rn_streamline.m feeds it the
// game's DLSS inputs). A scaler is made for one set of formats and sizes and made again when they change.
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"
#include "rn_metalfx.h"
#include "rt.h"

struct RnMfx {
    __unsafe_unretained id<MTLFXTemporalScalerBase> scaler; void *scaler_obj;   // MTLFXTemporalScaler or MTL4FXTemporalScaler
    MTLPixelFormat cf, df, mf, of;
    uint32_t w, h, ow, oh;   // what the scaler was made for
    bool auto_exposure;
    void *tmp;   // id<MTLTexture>: MetalFX's output when the game's can't be (its usage), copied over after
};

static id<MTLDevice> device(void) { return RN_OBJ(id<MTLDevice>, rn_gpu.mtl); }
// for the support checks: the game asks before the renderer's device is made (Streamline starts first)
static id<MTLDevice> gpu(void) { id<MTLDevice> d = device(); return d ? d : MTLCreateSystemDefaultDevice(); }

bool rn_mfx_supported(void) {
    static int s = -1;
    if (s < 0) s = !getenv("RT_NO_METALFX") && [MTLFXTemporalScalerDescriptor supportsDevice:gpu()];
    return s;
}
float rn_mfx_max_scale(void) {
    static float m;
    if (!m) m = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:gpu()];
    return m > 1 ? m : 2;
}
RnMfx *rn_mfx_new(void) { return calloc(1, sizeof(RnMfx)); }
static void drop(RnMfx *f) {
    // all of it may still be in flight (Metal 4 command buffers don't retain)
    rn_defer_release(f->scaler_obj);
    if (f->tmp) rn_defer_retire(f->tmp);
    f->scaler_obj = f->tmp = NULL; f->scaler = nil;
}
void rn_mfx_free(RnMfx *f) { if (f) { drop(f); free(f); } }

static id<MTLTexture> new_tex(id<MTLTexture> like, MTLTextureUsage usage) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:like.pixelFormat width:like.width height:like.height mipmapped:NO];
    td.usage = usage; td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    id<MTLTexture> t = [like.device newTextureWithDescriptor:td];
    rn_resident((__bridge void *)t, true); rn_resident_commit();
    return t;
}

bool rn_mfx_encode(RnCmd *cmd, RnMfx *f, const RnMfxFrame *in) {
    id<MTLTexture> color = (__bridge id<MTLTexture>)in->color, depth = (__bridge id<MTLTexture>)in->depth;
    id<MTLTexture> mv = (__bridge id<MTLTexture>)in->motion, out = (__bridge id<MTLTexture>)in->output;
    if (!cmd || !cmd->mtl || !f || !color || !depth || !mv || !out) return false;
    @autoreleasepool {
        uint32_t w = (uint32_t)color.width, h = (uint32_t)color.height, ow = (uint32_t)out.width, oh = (uint32_t)out.height;
        if (f->scaler && (f->cf != color.pixelFormat || f->df != depth.pixelFormat || f->mf != mv.pixelFormat || f->of != out.pixelFormat ||
                          f->w != w || f->h != h || f->ow != ow || f->oh != oh || f->auto_exposure != in->auto_exposure)) drop(f);
        if (!f->scaler) {
            MTLFXTemporalScalerDescriptor *d = [MTLFXTemporalScalerDescriptor new];
            d.colorTextureFormat = color.pixelFormat; d.depthTextureFormat = depth.pixelFormat;
            d.motionTextureFormat = mv.pixelFormat; d.outputTextureFormat = out.pixelFormat;
            d.inputWidth = w; d.inputHeight = h; d.outputWidth = ow; d.outputHeight = oh;
            d.autoExposureEnabled = in->auto_exposure;
            d.inputContentPropertiesEnabled = true;   // (the content may be smaller than the input: dynamic resolution)
            d.inputContentMinScale = 1.0f; d.inputContentMaxScale = rn_mfx_max_scale();
            id<MTLFXTemporalScalerBase> s = nil;
            static id<MTL4Compiler> compiler;
            if (!compiler) compiler = [device() newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:nil];
            @try { s = (id<MTLFXTemporalScalerBase>)[d newTemporalScalerWithDevice:device() compiler:compiler]; }
            @catch (NSException *e) { rt_log("[metalfx] scaler: %s\n", e.reason.UTF8String); }
            if (!s) {
                static int said; if (said++ < 4) rt_log("[metalfx] no scaler for %ux%u -> %ux%u (color %lu depth %lu motion %lu output %lu)\n", w, h, ow, oh,
                    (unsigned long)color.pixelFormat, (unsigned long)depth.pixelFormat, (unsigned long)mv.pixelFormat, (unsigned long)out.pixelFormat);
                return false;
            }
            f->scaler_obj = (void *)CFBridgingRetain(s); f->scaler = s;
            f->cf = color.pixelFormat; f->df = depth.pixelFormat; f->mf = mv.pixelFormat; f->of = out.pixelFormat;
            f->w = w; f->h = h; f->ow = ow; f->oh = oh; f->auto_exposure = in->auto_exposure;
            if ((out.usage & s.outputTextureUsage) != s.outputTextureUsage)   // MetalFX writes ours, a blit copies it over
                f->tmp = (void *)CFBridgingRetain(new_tex(out, s.outputTextureUsage));
            rt_log("[metalfx] scaler %ux%u -> %ux%u (color %lu depth %lu motion %lu output %lu%s)\n", w, h, ow, oh,
                   (unsigned long)color.pixelFormat, (unsigned long)depth.pixelFormat, (unsigned long)mv.pixelFormat,
                   (unsigned long)out.pixelFormat, f->tmp ? ", through a copy" : "");
        }
        id<MTLFXTemporalScalerBase> s = f->scaler;
        id<MTLTexture> dst = f->tmp ? (__bridge id<MTLTexture>)f->tmp : out;
        s.colorTexture = color; s.depthTexture = depth; s.motionTexture = mv; s.outputTexture = dst;
        s.inputContentWidth = in->content_w && in->content_w <= w ? in->content_w : w;
        s.inputContentHeight = in->content_h && in->content_h <= h ? in->content_h : h;
        s.jitterOffsetX = in->jitter_x; s.jitterOffsetY = in->jitter_y;
        s.motionVectorScaleX = in->mv_scale_x; s.motionVectorScaleY = in->mv_scale_y;
        s.depthReversed = in->depth_reversed;
        s.reset = in->reset;
        s.preExposure = in->pre_exposure > 0 ? in->pre_exposure : 1.0f;
        s.exposureTexture = in->auto_exposure ? nil : (__bridge id<MTLTexture>)in->exposure;
        rn_enc_end(cmd);
        void *cb = cmd->mtl;
        rn_order_settle(cb);
        s.fence = (__bridge id<MTLFence>)rn_order_fence_obj();   // MetalFX waits for and updates the order fence like our encoders
        [(id<MTL4FXTemporalScaler>)s encodeToCommandBuffer:(__bridge id<MTL4CommandBuffer>)rn_cb_mtl4(cb)];
        if (dst != out) {
            id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
            rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
            [b copyFromTexture:dst toTexture:out];
            rn_order_end((__bridge void *)b, RN_ENC_BLIT);
            [b endEncoding];
        }
        static int said; if (said++ < 2) rt_log("[metalfx] upscale %ux%u (content %lux%lu) -> %ux%u, jitter %.3f %.3f, motion scale %.3f %.3f%s\n",
            w, h, (unsigned long)s.inputContentWidth, (unsigned long)s.inputContentHeight, ow, oh, s.jitterOffsetX, s.jitterOffsetY,
            s.motionVectorScaleX, s.motionVectorScaleY, s.depthReversed ? ", depth reversed" : "");
    }
    return true;
}

// ---- frame interpolation ----
// MetalFX keeps no history of its own: the previous frame's color is ours to keep, so each frame's color is copied
// into one of two textures (which also gives it the usage MetalFX asks for). Inputs whose usage doesn't fit are copied
// the same way.
enum { G_COLOR0, G_COLOR1, G_UI, G_DEPTH, G_MOTION, G_N };
struct RnMfxGen {
    __unsafe_unretained id<MTLFXFrameInterpolatorBase> fi; void *fi_obj;
    MTLPixelFormat cf, uf, df, mf, of;
    uint32_t iw, ih, ow, oh;
    void *tex[G_N];   // id<MTLTexture>: our copies
    void *out;        // id<MTLTexture>: the generated frame
    int cur;          // which color copy is this frame's
    bool history;     // the other one holds the previous frame
};

bool rn_mfx_gen_supported(void) {
    static int s = -1;
    if (s < 0) {
        s = 0;
        if (@available(macOS 26.0, *))
            s = !getenv("RT_NO_METALFX") && [MTLFXFrameInterpolatorDescriptor supportsDevice:gpu()] &&
                [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:gpu()];
    }
    return s;
}
RnMfxGen *rn_mfx_gen_new(void) { return calloc(1, sizeof(RnMfxGen)); }
static void gen_drop(RnMfxGen *g) {
    rn_defer_release(g->fi_obj);
    for (int i = 0; i < G_N; i++) { if (g->tex[i]) rn_defer_retire(g->tex[i]); g->tex[i] = NULL; }
    if (g->out) rn_defer_retire(g->out);
    g->fi_obj = g->out = NULL; g->fi = nil; g->history = false;
}
void rn_mfx_gen_free(RnMfxGen *g) { if (g) { gen_drop(g); free(g); } }

// ours[slot], made like src with the usage MetalFX asks for (and as a copy's destination)
static id<MTLTexture> gen_copy_tex(RnMfxGen *g, int slot, id<MTLTexture> src, MTLTextureUsage usage) {
    id<MTLTexture> t = (__bridge id<MTLTexture>)g->tex[slot];
    if (t && t.width == src.width && t.height == src.height && t.pixelFormat == src.pixelFormat) return t;
    if (t) rn_defer_retire(g->tex[slot]);
    t = new_tex(src, usage);
    g->tex[slot] = (void *)CFBridgingRetain(t);
    return t;
}

void *rn_mfx_gen_encode(void *cb, RnMfxGen *g, const RnMfxGenFrame *in, void *like_) {
    if (@available(macOS 26.0, *)) {
    id<MTLTexture> color = (__bridge id<MTLTexture>)in->color, ui = (__bridge id<MTLTexture>)in->ui;
    id<MTLTexture> depth = (__bridge id<MTLTexture>)in->depth, mv = (__bridge id<MTLTexture>)in->motion;
    id<MTLTexture> like = (__bridge id<MTLTexture>)like_;
    if (!cb || !g || !color || !depth || !mv || !like) return NULL;
    @autoreleasepool {
        uint32_t iw = (uint32_t)depth.width, ih = (uint32_t)depth.height, ow = (uint32_t)color.width, oh = (uint32_t)color.height;
        MTLPixelFormat uf = ui ? ui.pixelFormat : MTLPixelFormatInvalid;
        if (g->fi && (g->cf != color.pixelFormat || g->uf != uf || g->df != depth.pixelFormat || g->mf != mv.pixelFormat ||
                      g->of != like.pixelFormat || g->iw != iw || g->ih != ih || g->ow != ow || g->oh != oh)) gen_drop(g);
        if (!g->fi) {
            MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
            d.colorTextureFormat = color.pixelFormat; d.outputTextureFormat = like.pixelFormat;
            d.depthTextureFormat = depth.pixelFormat; d.motionTextureFormat = mv.pixelFormat;
            if (ui) d.uiTextureFormat = ui.pixelFormat;
            d.inputWidth = iw; d.inputHeight = ih; d.outputWidth = ow; d.outputHeight = oh;
            id<MTLFXFrameInterpolatorBase> fi = nil;
            static id<MTL4Compiler> compiler;
            if (!compiler) compiler = [device() newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:nil];
            @try { fi = (id<MTLFXFrameInterpolatorBase>)[d newFrameInterpolatorWithDevice:device() compiler:compiler]; }
            @catch (NSException *e) { rt_log("[metalfx] frame interpolator: %s\n", e.reason.UTF8String); }
            if (!fi) {
                static int said; if (said++ < 4) rt_log("[metalfx] no frame interpolator for %ux%u -> %ux%u (color %lu ui %lu depth %lu motion %lu output %lu)\n",
                    iw, ih, ow, oh, (unsigned long)color.pixelFormat, (unsigned long)uf, (unsigned long)depth.pixelFormat,
                    (unsigned long)mv.pixelFormat, (unsigned long)like.pixelFormat);
                return NULL;
            }
            g->fi_obj = (void *)CFBridgingRetain(fi); g->fi = fi;
            g->cf = color.pixelFormat; g->uf = uf; g->df = depth.pixelFormat; g->mf = mv.pixelFormat; g->of = like.pixelFormat;
            g->iw = iw; g->ih = ih; g->ow = ow; g->oh = oh; g->history = false;
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:like.pixelFormat width:ow height:oh mipmapped:NO];
            td.usage = fi.outputTextureUsage | MTLTextureUsageShaderRead; td.storageMode = MTLStorageModePrivate;
            td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            id<MTLTexture> out = [device() newTextureWithDescriptor:td];
            rn_resident((__bridge void *)out, true); rn_resident_commit();
            g->out = (void *)CFBridgingRetain(out);
            rt_log("[metalfx] frame interpolator %ux%u -> %ux%u (color %lu ui %lu%s depth %lu motion %lu output %lu)\n", iw, ih, ow, oh,
                   (unsigned long)color.pixelFormat, (unsigned long)uf, in->ui_composited ? " with the frame" : "",
                   (unsigned long)depth.pixelFormat, (unsigned long)mv.pixelFormat, (unsigned long)like.pixelFormat);
        }
        id<MTLFXFrameInterpolatorBase> fi = g->fi;
        g->cur ^= 1;
        MTLTextureUsage blit = MTLTextureUsageShaderRead;
        id<MTLTexture> c_now = gen_copy_tex(g, G_COLOR0 + g->cur, color, fi.colorTextureUsage | blit);
        id<MTLTexture> c_prev = (__bridge id<MTLTexture>)g->tex[G_COLOR0 + (g->cur ^ 1)];
        id<MTLTexture> u = ui, dz = depth, m = mv;
        bool copy_ui = ui && (ui.usage & fi.uiTextureUsage) != fi.uiTextureUsage;
        bool copy_depth = (depth.usage & fi.depthTextureUsage) != fi.depthTextureUsage;
        bool copy_mv = (mv.usage & fi.motionTextureUsage) != fi.motionTextureUsage;
        if (copy_ui) u = gen_copy_tex(g, G_UI, ui, fi.uiTextureUsage | blit);
        if (copy_depth) dz = gen_copy_tex(g, G_DEPTH, depth, fi.depthTextureUsage | blit);
        if (copy_mv) m = gen_copy_tex(g, G_MOTION, mv, fi.motionTextureUsage | blit);
        id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
        rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
        [b copyFromTexture:color toTexture:c_now];
        if (copy_ui) [b copyFromTexture:ui toTexture:u];
        if (copy_depth) [b copyFromTexture:depth toTexture:dz];
        if (copy_mv) [b copyFromTexture:mv toTexture:m];
        rn_order_end((__bridge void *)b, RN_ENC_BLIT);
        [b endEncoding];
        bool reset = in->reset || !g->history || !c_prev;
        g->history = true;
        if (reset) { static int said; if (said++ < 4) rt_log("[metalfx] frame interpolation: no history (%s)\n", in->reset ? "the game's reset" : "first frame"); }
        fi.colorTexture = c_now; fi.prevColorTexture = c_prev ? c_prev : c_now;
        fi.depthTexture = dz; fi.motionTexture = m; fi.uiTexture = u;
        fi.uiTextureComposited = u && in->ui_composited;
        fi.outputTexture = (__bridge id<MTLTexture>)g->out;
        fi.motionVectorScaleX = in->mv_scale_x; fi.motionVectorScaleY = in->mv_scale_y;
        fi.jitterOffsetX = in->jitter_x; fi.jitterOffsetY = in->jitter_y;
        fi.deltaTime = in->delta_time > 0 ? in->delta_time : 1.0f / 60;
        fi.nearPlane = in->near_plane; fi.farPlane = in->far_plane;
        fi.fieldOfView = in->fov_degrees; fi.aspectRatio = in->aspect;
        fi.depthReversed = in->depth_reversed;
        fi.shouldResetHistory = reset;
        if (@available(macOS 27.0, *)) {
            fi.contentWidth = in->content_w && in->content_w <= iw ? in->content_w : iw;
            fi.contentHeight = in->content_h && in->content_h <= ih ? in->content_h : ih;
        }
        rn_order_settle(cb);
        fi.fence = (__bridge id<MTLFence>)rn_order_fence_obj();
        [(id<MTL4FXFrameInterpolator>)fi encodeToCommandBuffer:(__bridge id<MTL4CommandBuffer>)rn_cb_mtl4(cb)];
        static int said; if (said++ < 2) rt_log("[metalfx] interpolate %ux%u -> %ux%u, jitter %.3f %.3f, motion scale %.3f %.3f, near %.3f far %.1f fov %.1f aspect %.3f, %.1f ms%s\n",
            iw, ih, ow, oh, fi.jitterOffsetX, fi.jitterOffsetY, fi.motionVectorScaleX, fi.motionVectorScaleY, fi.nearPlane, fi.farPlane,
            fi.fieldOfView, fi.aspectRatio, fi.deltaTime * 1000, fi.depthReversed ? ", depth reversed" : "");
        return g->out;
    }
    }
    return NULL;
}
