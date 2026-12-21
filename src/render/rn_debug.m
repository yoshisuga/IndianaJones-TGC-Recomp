// Debugging the native renderer against the reference build (make RENDERER=vulkan).
#import <Metal/Metal.h>
#import <CoreImage/CoreImage.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <mach/mach.h>
#include <stdatomic.h>
#include <unistd.h>
#include <mach/mach_time.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"
#include "rn_pipeline.h"

static _Atomic int frames_presented;

static void budget_frame(void);
// RT_RN_STAGING=1: every 5 seconds, the state of the engine's upload staging object (0x149a1e988): two rings of 4096
// commands (0x88 bytes each, one state byte each: 0 and 1 are not ready, above 1 is a command waiting to be run), the
// bytes of staging memory handed out and given back, and the batches waiting on their fences. Read from a thread of
// its own, because the frames stop when an allocation in it never succeeds.
static void staging_watch(void) {
    static dispatch_source_t t;
    t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    dispatch_source_set_timer(t, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC), 5 * NSEC_PER_SEC, NSEC_PER_SEC / 10);
    dispatch_source_set_event_handler(t, ^{
        const uint8_t *o = (const uint8_t *)(uintptr_t)0x149a1e988ull;
        uint64_t head, a28, a30, p0, p1; uint32_t chunks, chunk; uint16_t ta, tb;
        memcpy(&chunks, o + 0x10, 4); memcpy(&chunk, o + 0x14, 4);
        memcpy(&p0, o + 0x6f0, 8); memcpy(&p1, o + 0x6f8, 8);
        memcpy(&head, o + 0xa20, 8); memcpy(&a28, o + 0xa28, 8); memcpy(&a30, o + 0xa30, 8);
        memcpy(&ta, o + 0x89a38, 2); memcpy(&tb, o + 0x112a40, 2);
        uint32_t ha[9] = {0}, hb[9] = {0};
        for (int i = 0; i < 0x1000; i++) { uint8_t a = o[0x88a38 + i], b = o[0x111a40 + i]; ha[a > 8 ? 8 : a]++; hb[b > 8 ? 8 : b]++; }
        uint32_t ea, eb; memcpy(&ea, o + 0xa38 + 0x88 * (ta & 0xfff), 4); memcpy(&eb, o + 0x89a40 + 0x88 * (tb & 0xfff), 4);
        RN_LOG("staging: %u chunks of %u bytes; head %016llx, +a28 %016llx, given back %016llx; batches on fences %llu..%llu; "
               "ring A tail %04x (state %u, offset %u) states 0:%u 1:%u 2:%u 3:%u 4:%u 5:%u 6:%u 7:%u 8+:%u; "
               "ring B tail %04x (state %u, offset %u) states 0:%u 1:%u 2:%u 3:%u 4:%u 5:%u 6:%u 7:%u 8+:%u\n",
               chunks, chunk, head, a28, a30, p0, p1,
               ta, o[0x88a38 + (ta & 0xfff)], ea, ha[0], ha[1], ha[2], ha[3], ha[4], ha[5], ha[6], ha[7], ha[8],
               tb, o[0x111a40 + (tb & 0xfff)], eb, hb[0], hb[1], hb[2], hb[3], hb[4], hb[5], hb[6], hb[7], hb[8]);
        if (ha[0] <= 16) {   // the ring is all but full: which commands are not ready, and what the ones at the tail hold
            char line[1024]; int n = 0;
            for (int i = 0; i < 0x1000 && n < 900; i++) if (!o[0x88a38 + i]) n += snprintf(line + n, sizeof line - n, " %03x", i);
            RN_LOG("staging: ring A slots not ready:%s\n", line);
            for (int k = -1; k < 4; k++) {
                uint32_t i = (uint32_t)(ta + k) & 0xfff; uint64_t w[9]; memcpy(w, o + 0xa38 + 0x88 * i, sizeof w);
                RN_LOG("staging: slot %03x state %u: %016llx %016llx %016llx %016llx %016llx %016llx %016llx %016llx %016llx\n", i, o[0x88a38 + i],
                       w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);
            }
        }
    });
    dispatch_resume(t);
}
// GPU frame capture for Xcode's Metal debugger (its dependency viewer, per-pass targets, load and store actions).
// Only when the game is started with MTL_CAPTURE_ENABLED=1 (Metal's own switch: without it Metal refuses to write
// trace documents). F9, or touch ~/Library/Caches/IndianaJonesTGC-recomp/capture-now: the next two presented
// frames are written to ~/Library/Caches/IndianaJonesTGC-recomp/capture-<n>.gputrace (two, as the engine starts
// recording a frame before the one before it is presented). RT_RN_CAPTURE_KEY=<macOS virtual key code>: another key.
// The capture holds every resource those frames use: expect a long pause and a file of several GB.
static void capture_tick(int f) {
    static int on = -1, key = 0x65 /* kVK_F9 */, until, serial; static bool down; static char dir[1024];
    if (on < 0) {
        on = getenv("MTL_CAPTURE_ENABLED") != NULL;
        if (getenv("RT_RN_CAPTURE_KEY")) key = (int)strtol(getenv("RT_RN_CAPTURE_KEY"), NULL, 0);
        snprintf(dir, sizeof dir, "%s/Library/Caches/IndianaJonesTGC-recomp", getenv("HOME") ? getenv("HOME") : "/tmp");
        if (on) RN_LOG("capture: F9 (key code 0x%x) or %s/capture-now writes a GPU trace of two frames\n", key, dir);
    }
    if (!on) return;
    MTLCaptureManager *m = [MTLCaptureManager sharedCaptureManager];
    if (until) {
        if (f < until) return;
        [m stopCapture]; until = 0;
        RN_LOG("capture: written to %s/capture-%d.gputrace\n", dir, serial);
        return;
    }
    bool d = CGEventSourceKeyState(kCGEventSourceStateCombinedSessionState, (CGKeyCode)key), go = d && !down;
    down = d;
    if (!go && f % 30 == 0) {
        char trig[1100]; snprintf(trig, sizeof trig, "%s/capture-now", dir);
        if (access(trig, F_OK) == 0) { unlink(trig); go = true; }
    }
    if (!go) return;
    if (![m supportsDestination:MTLCaptureDestinationGPUTraceDocument]) { RN_LOG("capture: Metal does not allow trace documents here\n"); return; }
    @autoreleasepool {
        NSString *path;
        do path = [NSString stringWithFormat:@"%s/capture-%d.gputrace", dir, ++serial]; while ([NSFileManager.defaultManager fileExistsAtPath:path]);
        MTLCaptureDescriptor *cd = [MTLCaptureDescriptor new];
        cd.captureObject = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        cd.destination = MTLCaptureDestinationGPUTraceDocument;
        cd.outputURL = [NSURL fileURLWithPath:path];
        NSError *err = nil;
        if (![m startCaptureWithDescriptor:cd error:&err]) { RN_LOG("capture: %s\n", err.localizedDescription.UTF8String); return; }
        RN_LOG("capture: started at frame %d\n", f);
        until = f + 2;
    }
}
void rn_dbg_frame_presented(void) {
    int f = ++frames_presented;
    capture_tick(f);
    rn_trace_frame(f);
    { extern void rn_nan_frame(int); rn_nan_frame(f); }   // (rn_nan.m)
    if (f == 1 && getenv("RT_RN_STAGING")) staging_watch();
    budget_frame();
    if (f % 30 == 0) rn_dbg_skip_poll();
}
static void write_png(id<MTLTexture> t, NSString *path) {
    static CIContext *ci; static dispatch_once_t once;
    dispatch_once(&once, ^{ ci = [CIContext contextWithMTLDevice:t.device]; });
    CIImage *im = [CIImage imageWithMTLTexture:t options:@{kCIImageColorSpace: (__bridge_transfer id)CGColorSpaceCreateWithName(kCGColorSpaceSRGB)}];
    if (!im) { RN_LOG("dump: %s: format %lu not readable\n", path.lastPathComponent.UTF8String, (unsigned long)t.pixelFormat); return; }
    im = [im imageByApplyingOrientation:kCGImagePropertyOrientationDownMirrored];
    {   // RT_RN_DUMP_EV=n: HDR (float) targets are written 2^n brighter (scene radiance sits far below 1)
        static int ev = -1; if (ev < 0) ev = getenv("RT_RN_DUMP_EV") ? atoi(getenv("RT_RN_DUMP_EV")) : 0;
        MTLPixelFormat pf = t.pixelFormat;
        if (ev > 0 && (pf == MTLPixelFormatRG11B10Float || pf == MTLPixelFormatRGBA16Float || pf == MTLPixelFormatRGBA32Float || pf == MTLPixelFormatRGB9E5Float))
            @try { im = [im imageByApplyingFilter:@"CIExposureAdjust" withInputParameters:@{@"inputEV": @(ev)}]; }
            @catch (NSException *x) { RN_LOG("dump: exposure filter: %s\n", x.reason.UTF8String); }
    }
    CGImageRef cg = [ci createCGImage:im fromRect:im.extent];
    if (!cg) return;
    CGImageDestinationRef d = CGImageDestinationCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:path], CFSTR("public.png"), 1, NULL);
    if (d) { CGImageDestinationAddImage(d, cg, NULL); CGImageDestinationFinalize(d); CFRelease(d); }
    CGImageRelease(cg);
}

static bool copyable(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB: case MTLPixelFormatRGBA16Float: case MTLPixelFormatRGBA32Float:
    case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatBGR10A2Unorm:
    case MTLPixelFormatR8Unorm: case MTLPixelFormatRG8Unorm: case MTLPixelFormatR16Float: case MTLPixelFormatRG16Float:
    case MTLPixelFormatR32Float: case MTLPixelFormatRG32Float: case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatR16Unorm:
    case MTLPixelFormatRG16Unorm: case MTLPixelFormatRGB9E5Float:
        return true;
    default: return false;
    }
}

_Atomic uint64_t skipped_passes;   // empty render passes not encoded (logged with the GPU profile)
bool rn_pass_pending_clears(RnCmd *cmd);
void rn_enc_end(RnCmd *cmd) {
    if (cmd->pend_rp) {   // a render pass never started: encode it only for its clears
        if (rn_pass_pending_clears(cmd)) rn_render_enc(cmd);
        else { RN_RELEASE(cmd->pend_rp); skipped_passes++; }
    }
    if (cmd->pre_ok) rn_cmd_pre_end(cmd);   // (the kernels that run before the pass that ends here: rn_frame.m)
    if (!cmd->enc) { cmd->enc_kind = RN_ENC_NONE; return; }
    int kind = cmd->enc_kind;
    if (kind == RN_ENC_COMPUTE) rn_block_flush(cmd, cmd->enc);   // (rn_image.m: block views written in it)
    rn_prof_end(cmd, cmd->enc, kind);
    rn_order_end(cmd->enc, kind);
    [RN_OBJ(id<MTLCommandEncoder>, cmd->enc) endEncoding];
    RN_RELEASE(cmd->enc);
    cmd->enc_kind = RN_ENC_NONE;
    if (kind == RN_ENC_RENDER) { extern void rn_nan_pass_end(RnCmd *); rn_nan_pass_end(cmd); }   // (debugging: rn_nan.m)
}

// touch ~/Library/Caches/IndianaJonesTGC-recomp/snap-now: the next 8 presented frames are written as
// ~/Library/Caches/IndianaJonesTGC-recomp/snap/f<frame>.png (the game's own output, whatever window is in front).
// The presented image is copied in the present's own blit (rn_dbg_snap_target gives the shared texture to copy into,
// NULL when no snap is pending) and written once the queue has run that copy (rn_dbg_snap_written, after the commit)
static int snap_left;
void *rn_dbg_snap_target(void *texp) {
    id<MTLTexture> t = (__bridge id<MTLTexture>)texp;
    static char trig[1024];
    if (!trig[0]) snprintf(trig, sizeof trig, "%s/Library/Caches/IndianaJonesTGC-recomp/snap-now", getenv("HOME") ? getenv("HOME") : "/tmp");
    NSString *dir = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/IndianaJonesTGC-recomp/snap"];
    if (!snap_left && frames_presented % 15 == 0 && access(trig, F_OK) == 0) {
        unlink(trig); snap_left = getenv("RT_RN_SNAP_FRAMES") ? atoi(getenv("RT_RN_SNAP_FRAMES")) : 8;   // RT_RN_SNAP_FRAMES: a longer burst
        [[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
        [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    }
    {   // RT_RN_SNAP_EVERY=seconds: one frame that often, kept (nothing is removed)
        static int every = -1; static uint64_t last;
        if (every < 0) { every = getenv("RT_RN_SNAP_EVERY") ? atoi(getenv("RT_RN_SNAP_EVERY")) : 0; if (every) [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil]; }
        uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        if (every && !snap_left && now - last >= (uint64_t)every * 1000000000ull) { last = now; snap_left = 1; }
    }
    if (!snap_left || !t || !copyable(t.pixelFormat)) return NULL;
    snap_left--;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixelFormat width:t.width height:t.height mipmapped:NO];
    d.storageMode = MTLStorageModeShared; d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> c = [t.device newTextureWithDescriptor:d];
    rn_resident((__bridge_retained void *)c, true);
    return (__bridge void *)c;
}
void rn_dbg_snap_written(void *copy) {
    static id<MTLSharedEvent> ev; static uint64_t v;
    id<MTLTexture> c = (__bridge id<MTLTexture>)copy;
    if (!ev) ev = [c.device newSharedEvent];
    uint64_t at = ++v;
    rn_queue_signal((__bridge void *)ev, at);
    NSString *path = [[NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/IndianaJonesTGC-recomp/snap"]
                      stringByAppendingPathComponent:[NSString stringWithFormat:@"f%d.png", (int)frames_presented]];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        if ([ev waitUntilSignaledValue:at timeoutMS:5000]) write_png(c, path);
        rn_resident(copy, false);
        CFRelease(copy);   // rn_dbg_snap_target's reference
    });
}

// ---------------- stages (RT_RN_STAGES=substr,substr with snap-now; Metal 4) ----------------
// For the frame after snap-now is seen, every texture a matching pipeline renders to or writes from compute is noted
// (rn_dbg_stage); the present's blit copies each as it is at the end of that frame and they are written to
// snap/s<n>_<pipeline>_<c|w>_<w>x<h>_fmt<f>.png, with one log line each: how much of it is not zero, and the largest
// and mean of its first channel. Integer formats are drawn as one colour per value.
#define NSTAGE 256
static struct { void *tex; void *copy; char name[96]; char kind; } stage[NSTAGE];
static uint32_t nstage; static _Atomic int stage_on; static pthread_mutex_t stage_mu = PTHREAD_MUTEX_INITIALIZER;
static const char *stage_list(void) { static const char *l; static int init; if (!init) { l = getenv("RT_RN_STAGES"); init = 1; } return l; }
bool rn_dbg_stage_wants(const char *name) {
    if (!stage_on) return false;
    const char *l = stage_list(); if (!l) return false;
    char part[64];
    while (*l) {
        size_t n = strcspn(l, ","); if (n && n < sizeof part) { memcpy(part, l, n); part[n] = 0; if (strstr(name, part)) return true; }
        l += n; if (*l == ',') l++;
    }
    return false;
}
void rn_dbg_stage(const char *name, void *texp, char kind) {
    if (!stage_on || !texp) return;
    id<MTLTexture> t = (__bridge id<MTLTexture>)texp;
    if (t.textureType != MTLTextureType2D || t.sampleCount > 1) return;
    if (kind == 'd' && t.pixelFormat != MTLPixelFormatDepth32Float) return;
    pthread_mutex_lock(&stage_mu);
    uint32_t i = 0; while (i < nstage && !(stage[i].tex == texp && !strncmp(stage[i].name, name, sizeof stage[i].name - 1))) i++;
    if (i == nstage && nstage < NSTAGE && stage_on) {
        stage[nstage].tex = (void *)CFBridgingRetain(t); stage[nstage].kind = kind; stage[nstage].copy = NULL;
        snprintf(stage[nstage].name, sizeof stage[nstage].name, "%s", name); nstage++;
    }
    pthread_mutex_unlock(&stage_mu);
}
static float half_f(uint16_t h) {
    uint32_t e = (h >> 10) & 31, m = h & 1023; float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m + 1024), (int)e - 25);
    return h & 0x8000 ? -v : v;
}
static void stage_write(id<MTLTexture> c, NSString *base, const char *name) {
    MTLPixelFormat pf = c.pixelFormat; NSUInteger w = c.width, h = c.height, bpp = 0; int kind = 0;   // kind 1 half, 2 float, 3 uint (hashed picture), 4 unorm8
    switch (pf) {
    case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Uint: bpp = 1; kind = pf == MTLPixelFormatR8Uint ? 3 : 4; break;
    case MTLPixelFormatRG8Unorm: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Unorm: bpp = 2; kind = pf == MTLPixelFormatRG8Unorm ? 4 : 3; break;
    case MTLPixelFormatR16Float: bpp = 2; kind = 1; break;
    case MTLPixelFormatRG16Float: bpp = 4; kind = 1; break;
    case MTLPixelFormatRGBA16Float: bpp = 8; kind = 1; break;
    case MTLPixelFormatR32Float: case MTLPixelFormatDepth32Float: bpp = 4; kind = 2; break;
    case MTLPixelFormatRG32Float: bpp = 8; kind = 2; break;
    case MTLPixelFormatRGBA32Float: bpp = 16; kind = 2; break;
    case MTLPixelFormatR32Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatRGB9E5Float: bpp = 4; kind = pf == MTLPixelFormatRG11B10Float || pf == MTLPixelFormatRGB10A2Unorm || pf == MTLPixelFormatRGB9E5Float ? 0 : 3; break;
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB: bpp = 4; kind = 4; break;
    case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRGBA16Unorm: bpp = 8; kind = 3; break;
    case MTLPixelFormatRGBA32Uint: bpp = 16; kind = 3; break;
    default: break;
    }
    if (!bpp) { RN_LOG("stage: %s %lux%lu fmt %lu: format not read\n", name, (unsigned long)w, (unsigned long)h, (unsigned long)pf); return; }
    uint8_t *px = malloc(w * h * bpp);
    [c getBytes:px bytesPerRow:w * bpp fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    uint64_t nz = 0; double sum = 0, mx = 0; uint64_t nan = 0;
    uint8_t *pic = kind == 3 ? malloc(w * h * 4) : NULL;
    for (NSUInteger i = 0; i < w * h; i++) {
        const uint8_t *q = px + i * bpp; bool any = false; for (NSUInteger k = 0; k < bpp; k++) any |= q[k] != 0;
        nz += any;
        double v = 0;
        if (kind == 1) v = half_f(*(const uint16_t *)q); else if (kind == 2) v = *(const float *)q; else if (kind == 4) v = q[0] / 255.0;
        else if (kind == 3) { uint32_t x = 0; memcpy(&x, q, MIN(bpp, (NSUInteger)4)); v = x; }
        if (v != v) { nan++; v = 0; }
        sum += v; if (v > mx) mx = v;
        if (pic) { uint32_t x = 0; memcpy(&x, q, MIN(bpp, (NSUInteger)4)); if (bpp > 4) { uint32_t y; memcpy(&y, q + 4, 4); x ^= y * 0x9E3779B9u; }
            uint32_t hsh = x * 2654435761u; hsh ^= hsh >> 15; uint8_t *o = pic + i * 4;
            o[0] = any ? 64 + (hsh & 127) : 0; o[1] = any ? 64 + ((hsh >> 8) & 127) : 0; o[2] = any ? 64 + ((hsh >> 16) & 127) : 0; o[3] = 255; }
    }
    RN_LOG("stage: %s %lux%lu fmt %lu: %.1f%% not zero, first channel largest %g mean %g%s\n", name, (unsigned long)w, (unsigned long)h, (unsigned long)pf,
           100.0 * nz / (double)(w * h), mx, sum / (double)(w * h), nan ? " (has NaN)" : "");
    NSString *path = [NSString stringWithFormat:@"%@_%lux%lu_fmt%lu.png", base, (unsigned long)w, (unsigned long)h, (unsigned long)pf];
    if (pic) {
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef g = CGBitmapContextCreate(pic, w, h, 8, w * 4, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
        CGImageRef im = g ? CGBitmapContextCreateImage(g) : NULL;
        CGImageDestinationRef d = im ? CGImageDestinationCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:path], CFSTR("public.png"), 1, NULL) : NULL;
        if (d) { CGImageDestinationAddImage(d, im, NULL); CGImageDestinationFinalize(d); CFRelease(d); }
        if (im) CGImageRelease(im); if (g) CGContextRelease(g); CGColorSpaceRelease(cs); free(pic);
    } else if (pf == MTLPixelFormatDepth32Float && mx > 0) {   // grey, the largest depth white
        uint8_t *g8 = malloc(w * h);
        for (NSUInteger i = 0; i < w * h; i++) { float v = ((const float *)px)[i]; g8[i] = (uint8_t)(255.0 * sqrt(MAX(0.0, MIN(1.0, v / mx)))); }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
        CGContextRef g = CGBitmapContextCreate(g8, w, h, 8, w, cs, (CGBitmapInfo)kCGImageAlphaNone);
        CGImageRef im = g ? CGBitmapContextCreateImage(g) : NULL;
        CGImageDestinationRef d = im ? CGImageDestinationCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:path], CFSTR("public.png"), 1, NULL) : NULL;
        if (d) { CGImageDestinationAddImage(d, im, NULL); CGImageDestinationFinalize(d); CFRelease(d); }
        if (im) CGImageRelease(im); if (g) CGContextRelease(g); CGColorSpaceRelease(cs); free(g8);
    } else if (copyable(pf)) write_png(c, path);
    free(px);
}
// the present's blit: arm on snap-now, and a frame later copy what was noted
void rn_dbg_stage_copy(void *blit) {
    if (!stage_list()) return;
    if (!stage_on) { if (snap_left == 7) { stage_on = 1; RN_LOG("stage: noting the next frame's textures\n"); } return; }   // (the trigger's own present just ran)
    id<MTLBlitCommandEncoder> b = (__bridge id<MTLBlitCommandEncoder>)blit;
    pthread_mutex_lock(&stage_mu);
    stage_on = 0;
    for (uint32_t i = 0; i < nstage; i++) {
        id<MTLTexture> t = (__bridge id<MTLTexture>)stage[i].tex;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixelFormat width:t.width height:t.height mipmapped:NO];
        d.storageMode = MTLStorageModeShared; d.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> c = [t.device newTextureWithDescriptor:d];
        if (!c) continue;
        rn_resident((__bridge void *)c, true);
        stage[i].copy = (void *)CFBridgingRetain(c);
    }
    rn_resident_commit();
    for (uint32_t i = 0; i < nstage; i++) if (stage[i].copy)
        [b copyFromTexture:(__bridge id<MTLTexture>)stage[i].tex sourceSlice:0 sourceLevel:0 toTexture:(__bridge id<MTLTexture>)stage[i].copy destinationSlice:0 destinationLevel:0 sliceCount:1 levelCount:1];
    pthread_mutex_unlock(&stage_mu);
}
void rn_dbg_stage_written(void) {
    if (!stage_list() || stage_on || !nstage) return;
    static id<MTLSharedEvent> ev; static uint64_t v;
    if (!ev) ev = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newSharedEvent];
    uint64_t at = ++v;
    rn_queue_signal((__bridge void *)ev, at);
    pthread_mutex_lock(&stage_mu);
    uint32_t n = nstage; nstage = 0;
    typeof(stage[0]) *list = malloc(sizeof stage[0] * n); memcpy(list, stage, sizeof stage[0] * n);
    pthread_mutex_unlock(&stage_mu);
    NSString *dir = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/IndianaJonesTGC-recomp/snap"];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        bool ok = [ev waitUntilSignaledValue:at timeoutMS:5000];
        for (uint32_t i = 0; i < n; i++) {
            if (ok && list[i].copy) {
                char nm[80]; snprintf(nm, sizeof nm, "%s", list[i].name); for (char *q = nm; *q; q++) if (*q == '$' || *q == '=' || *q == '+' || *q == '/') *q = '-';
                stage_write((__bridge id<MTLTexture>)list[i].copy, [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"s%03u_%s_%c", i, nm, list[i].kind]], list[i].name);
            }
            if (list[i].copy) { rn_resident(list[i].copy, false); CFRelease(list[i].copy); }
            CFRelease(list[i].tex);
        }
        RN_LOG("stage: %u textures written\n", n);
        free(list);
    });
}

// ~/Library/Caches/IndianaJonesTGC-recomp/skip: "pipeline-name [mode]", re-read every 30 frames (rn_dbg_frame_presented)
static char skip_name[1024]; static int skip_mode;
const char *rn_dbg_skip_name(void) { return skip_name; }
int rn_dbg_skip_mode(void) { return skip_mode; }
// the skip file names one pipeline, or several separated by commas
bool rn_dbg_skip_match(const char *name) {
    size_t n = strlen(name);
    for (const char *at = skip_name; (at = strstr(at, name)); at += n)
        if ((at == skip_name || at[-1] == ',') && (at[n] == 0 || at[n] == ',')) return true;
    return false;
}
static void order_poll(void);
void rn_dbg_skip_poll(void) {
    static char path[512];
    if (!path[0]) snprintf(path, sizeof path, "%s/Library/Caches/IndianaJonesTGC-recomp/skip", getenv("HOME") ? getenv("HOME") : "/tmp");
    FILE *f = fopen(path, "r");
    char n[1024] = ""; int m = 0;
    if (f) { if (fscanf(f, "%1023s %d", n, &m) < 1) n[0] = 0; fclose(f); }
    if (strcmp(n, skip_name) || m != skip_mode) { skip_mode = m; memcpy(skip_name, n, sizeof n); RN_LOG("debug skip: '%s' mode %d\n", skip_name, skip_mode); }
    order_poll();
}

// ---------------- GPU ordering between encoders ----------------
// The engine aliases memory (transient targets and buffer views placed over the same heap range through different
// objects) and orders that with pipeline barriers. Metal tracks hazards per object, so aliased writes and reads were
// free to overlap. Every engine encoder waits for the previous one through one MTLFence and updates it when done:
// passes run in submission order on the GPU (the CPU never waits). RT_RN_NO_ORDER=1 turns it off.
static int order_live = -1;   // debugging: ~/Library/Caches/IndianaJonesTGC-recomp/order ("0" / "1") switches it live
static id<MTLFence> order_fence(void) {
    static id<MTLFence> f; static dispatch_once_t once;
    dispatch_once(&once, ^{
        f = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newFence];
        if (order_live < 0) order_live = getenv("RT_RN_NO_ORDER") == NULL;
        RN_LOG("encoder ordering %s\n", order_live ? "on" : "off (RT_RN_NO_ORDER)");
    });
    return order_live ? f : nil;
}
// Variable-rate compute shading (VRCS): the game's own option to shade flat areas of the screen at a lower rate, in its
// deferred texturing and lighting passes. The game's setting (r_VRCSEnabled) decides; RT_RN_VRCS=0/1, or 0/1 in
// ~/Library/Caches/IndianaJonesTGC-recomp/vrcs while running, overrides it without changing the saved settings.
// Called where the engine reads that setting, once per view (patches.txt, 140c57863). Returns whether VRCS is wanted.
uint32_t rn_vrcs(uint32_t game_setting) {
    static _Atomic int forced = -1;   // -1: the game's setting
    static _Atomic uint32_t calls;
    static int said = -1;
    if (calls++ % 30 == 0) {
        int v = -1;
        const char *env = getenv("RT_RN_VRCS");
        if (env) v = atoi(env) != 0;
        char path[512];
        snprintf(path, sizeof path, "%s/Library/Caches/IndianaJonesTGC-recomp/vrcs", getenv("HOME") ? getenv("HOME") : "/tmp");
        FILE *f = fopen(path, "r");
        if (f) {
            int live;
            if (fscanf(f, "%d", &live) == 1) v = live != 0;
            fclose(f);
        }
        forced = v;
    }
    int on = forced >= 0 ? forced : game_setting != 0;
    if (on != said) {
        said = on;
        RN_LOG("variable-rate compute shading %s (%s)\n", on ? "on" : "off", forced >= 0 ? "override" : "the game's setting");
    }
    return (uint32_t)on;
}
// Overlap (RT_RN_OVERLAP=1, or "1" in ~/Library/Caches/IndianaJonesTGC-recomp/overlap while running): a render pass's
// vertex stage waits only for the compute, copy and acceleration structure work before it, and its fragment stage
// for everything before it. As it is otherwise, a pass's vertex stage waits for the fragment stage of the pass
// before, so the GPU never tiles one pass while it shades another. What it gives up: a vertex shader that reads
// what an earlier pass rendered would no longer wait for it.
int rn_overlap = -1;
static id<MTLFence> work_fence(void) {   // updated after every compute, copy and acceleration structure encoder
    static id<MTLFence> f; static dispatch_once_t once;
    dispatch_once(&once, ^{ f = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newFence]; });
    return f;
}
static void order_poll(void) {
    {
        static char op[512];
        if (!op[0]) snprintf(op, sizeof op, "%s/Library/Caches/IndianaJonesTGC-recomp/overlap", getenv("HOME") ? getenv("HOME") : "/tmp");
        FILE *fo = fopen(op, "r"); int o;
        if (fo) { if (fscanf(fo, "%d", &o) == 1 && (o != 0) != rn_overlap) { rn_overlap = o != 0; RN_LOG("render pass overlap %s (live)\n", rn_overlap ? "on" : "off"); } fclose(fo); }
    }
    static char path[512];
    if (!path[0]) snprintf(path, sizeof path, "%s/Library/Caches/IndianaJonesTGC-recomp/order", getenv("HOME") ? getenv("HOME") : "/tmp");
    FILE *fp = fopen(path, "r"); int v;
    if (fp) { if (fscanf(fp, "%d", &v) == 1 && v != order_live) { order_live = v != 0; RN_LOG("encoder ordering %s (live)\n", order_live ? "on" : "off"); } fclose(fp); }
}
void *rn_order_fence_obj(void) { return (__bridge void *)order_fence(); }
#define M4_WORK (MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
void rn_order_begin(void *enc, int kind) {
    id<MTLFence> f = order_fence(); if (!f || !enc) return;
    if (rn_overlap < 0) { rn_overlap = getenv("RT_RN_OVERLAP") != NULL; if (rn_overlap) RN_LOG("render pass overlap on (RT_RN_OVERLAP)\n"); }
    if (kind == RN_ENC_RENDER && rn_overlap) {
        [(__bridge id<MTL4RenderCommandEncoder>)enc waitForFence:work_fence() beforeEncoderStages:MTLStageVertex | MTLStageObject | MTLStageMesh];
        [(__bridge id<MTL4RenderCommandEncoder>)enc waitForFence:f beforeEncoderStages:MTLStageFragment];
        extern void rn_render_after_queue_overlap(void *); rn_render_after_queue_overlap(enc);
    }
    else if (kind == RN_ENC_RENDER) {
        [(__bridge id<MTL4RenderCommandEncoder>)enc waitForFence:f beforeEncoderStages:MTLStageVertex | MTLStageObject | MTLStageMesh];
        extern void rn_render_after_queue(void *); rn_render_after_queue(enc);   // (across command buffers too)
    }
    else { [(__bridge id<MTL4ComputeCommandEncoder>)enc waitForFence:f beforeEncoderStages:M4_WORK];
           rn_enc_after_queue(enc); }   // (and after everything committed before: the fence alone doesn't hold across command buffers)
}
void rn_order_end(void *enc, int kind) {
    rn_trace_end(enc);
    id<MTLFence> f = order_fence(); if (!f || !enc) return;
    if (kind == RN_ENC_RENDER) [(__bridge id<MTL4RenderCommandEncoder>)enc updateFence:f afterEncoderStages:MTLStageFragment];
    else { [(__bridge id<MTL4ComputeCommandEncoder>)enc updateFence:f afterEncoderStages:M4_WORK];
           [(__bridge id<MTL4ComputeCommandEncoder>)enc updateFence:work_fence() afterEncoderStages:M4_WORK]; }
}
// Work beside acceleration structure builds (RT_RN_RT_OVERLAP=1, off by default). Builds run on their own
// part of the GPU, yet everything after them waits for them, though only rays read what they write. With this on:
//   builds         wait for everything before them, as always, but no longer update the order fence
//   most encoders  (render passes, the engine's dispatches and copies) wait for everything before them but builds
//   rays           the first draw or dispatch that uses a structure makes its encoder wait for the builds from there on
//   one engine command buffer    passes and copies it records after builds of its own wait for them; dispatches do
//                  only if they are given something to write in memory those builds read (skinned vertices)
//   anything else  (uploads, ray traces, the present) waits for everything, builds included
// The present's wait keeps one frame's builds out of the next, whose skinning rewrites the vertices they read.
// What this gives up: a pass that writes memory a build still reads (the engine reuses its transient memory) is no
// longer held back.
bool rn_beside_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("RT_RN_RT_OVERLAP");
        // (without the queue barriers nothing would order a ray after the builds it needs)
        on = e && atoi(e) != 0 && !getenv("RT_RN_NO_QUEUE_BARRIER");
        if (on) RN_LOG("work beside acceleration structure builds: on (RT_RN_RT_OVERLAP)\n");
    }
    return on;
}
static void begin_beside(RnCmd *cmd, void *enc, int kind, bool beside) {
    cmd->beside = beside;
    if (!cmd->beside || !rn_beside_on() || rn_overlap > 0) {
        rn_order_begin(enc, kind);
        return;
    }
    id<MTLFence> f = order_fence();
    if (!f || !enc) return;
    if (kind == RN_ENC_RENDER)
        [(__bridge id<MTL4RenderCommandEncoder>)enc waitForFence:f beforeEncoderStages:MTLStageVertex | MTLStageObject | MTLStageMesh];
    else
        [(__bridge id<MTL4ComputeCommandEncoder>)enc waitForFence:f beforeEncoderStages:M4_WORK];
    rn_after_queue_beside(enc, kind);
}
void rn_order_begin_beside(RnCmd *cmd, void *enc, int kind) { begin_beside(cmd, enc, kind, !cmd->built); }
void rn_order_begin_dispatches(RnCmd *cmd, void *enc) { begin_beside(cmd, enc, RN_ENC_COMPUTE, true); }
void *rn_place_of(void *resource) {
    id<MTLResource> r = (__bridge id<MTLResource>)resource;
    if ([r conformsToProtocol:@protocol(MTLTexture)])
        while (((id<MTLTexture>)r).parentTexture) r = ((id<MTLTexture>)r).parentTexture;
    id<MTLHeap> heap = r.heap;
    return heap ? (__bridge void *)heap : (__bridge void *)r;
}
void rn_order_build_reads(RnCmd *cmd, void *buffer) {
    if (!buffer || cmd->nbuild_reads > 16) return;
    void *place = rn_place_of(buffer);
    for (uint32_t i = 0; i < cmd->nbuild_reads; i++) if (cmd->build_reads[i] == place) return;
    if (cmd->nbuild_reads < 16) cmd->build_reads[cmd->nbuild_reads] = place;
    cmd->nbuild_reads++;
}
void rn_order_dispatch_writes(RnCmd *cmd, void *resource) {
    if (!cmd->built || !cmd->beside || !resource) return;
    bool hit = cmd->nbuild_reads > 16;
    void *place = hit ? NULL : rn_place_of(resource);
    for (uint32_t i = 0; i < cmd->nbuild_reads && !hit; i++) hit = cmd->build_reads[i] == place;
    if (hit) rn_order_structures(cmd, 1u << RN_COMP);
}
void rn_order_structures(RnCmd *cmd, uint32_t stages) {
    if (!cmd->beside || !cmd->enc) return;
    cmd->beside = false;
    if (rn_beside_on()) rn_after_structures(cmd->enc, cmd->enc_kind, (stages & 1u << RN_VERT) != 0);
}
// An encoder of builds begins. It waits for everything before it, like any other. The fence's wait is for the build
// stage alone: waiting for it before the encoder's other stages too, though it has no such commands, kept all later
// work behind the builds (measured: 0 of 200 runs overlapped, against 200 of 200).
void rn_order_begin_builds(void *enc) {
    id<MTLFence> f = order_fence();
    if (!rn_beside_on() || !f || !enc) {
        rn_order_begin(enc, RN_ENC_ACCEL);
        return;
    }
    [(__bridge id<MTL4ComputeCommandEncoder>)enc waitForFence:f beforeEncoderStages:MTLStageAccelerationStructure];
    rn_enc_after_queue(enc);
}
void rn_order_end_builds(void *enc) {
    if (rn_beside_on()) rn_trace_end(enc);
    else rn_order_end(enc, RN_ENC_ACCEL);
}
// A wait holds back an encoder's commands: one without any would let the next frame past it.
static _Atomic uint64_t guards;
uint64_t rn_order_frame(void) { return guards; }
static void guard_fill(void *blit) {
    static id<MTLBuffer> guard; static dispatch_once_t once;
    dispatch_once(&once, ^{
        guard = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:256 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        rn_resident((__bridge void *)guard, true);
        rn_resident_commit();
    });
    [(__bridge id<MTL4ComputeCommandEncoder>)blit fillBuffer:guard range:NSMakeRange(0, 16) value:0];
}
void rn_order_guard(void *blit) {
    if (!rn_beside_on()) return;
    guard_fill(blit);
    guards++;
}
// Before work that orders itself by the order fence alone (MetalFX): the builds no longer update that fence.
void rn_order_settle(void *cb) {
    if (!rn_beside_on()) return;
    id<MTLBlitCommandEncoder> b = (__bridge_transfer id<MTLBlitCommandEncoder>)rn_cb_encoder(cb, RN_ENC_BLIT, nil, NULL);
    rn_order_begin((__bridge void *)b, RN_ENC_BLIT);
    guard_fill((__bridge void *)b);
    rn_order_end((__bridge void *)b, RN_ENC_BLIT);
    [b endEncoding];
}

// ---------------- GPU pass profiler (RT_RN_GPUPROF=1) ----------------
// A timestamp at the start and end of every render pass / compute encoder (counter sample buffer at stage boundaries),
// summed per pass name (the first pipeline the pass runs) and logged every 300 frames as ms per frame.
#define PROF_N 16384   // encoders in flight at most (2 samples each)
#define PROF_PER_SB 2048   // Metal caps a sample buffer at 32 KB (4096 timestamps)
static struct ProfEntry { const char *name; uint32_t ndisp; } prof_e[PROF_N];
static _Atomic uint32_t prof_next;
static double prof_ns_per_tick;
static id prof_heaps[PROF_N / PROF_PER_SB], prof_heap;   // id<MTL4CounterHeap> (4096 entries at most each), 2 timestamps an encoder (mach ticks); prof_heap: they exist
#define HEAP(i) ((id<MTL4CounterHeap>)prof_heaps[(i) / PROF_PER_SB])
#define HSLOT(i) (2 * ((i) % PROF_PER_SB))
bool rn_prof_on(void) {
    static int on = -1;
    if (on < 0) {
        on = 0;
        id<MTLDevice> dev = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        if (getenv("RT_RN_GPUPROF")) {
            if (@available(macOS 26.0, *)) {
                MTL4CounterHeapDescriptor *hd = [MTL4CounterHeapDescriptor new]; hd.type = MTL4CounterHeapTypeTimestamp; hd.count = 2 * PROF_PER_SB;
                NSError *err = nil;
                for (int k = 0; k < PROF_N / PROF_PER_SB; k++) { prof_heaps[k] = [dev newCounterHeapWithDescriptor:hd error:&err]; if (!prof_heaps[k]) break; prof_heap = prof_heaps[k]; }
                if (!prof_heaps[PROF_N / PROF_PER_SB - 1]) prof_heap = nil;
                mach_timebase_info_data_t tb; mach_timebase_info(&tb);
                prof_ns_per_tick = (double)tb.numer / tb.denom;
                on = prof_heap != nil;
                RN_LOG("gpu profiler %s\n", on ? "on (Metal 4 timestamp heap)" : err.localizedDescription.UTF8String);
            }
        }
    }
    return on;
}
// stats: per name, summed until the next report
#define PROF_NAMES 1024
static struct { const char *name; double ns; uint32_t n; } prof_s[PROF_NAMES];
static pthread_mutex_t prof_mu = PTHREAD_MUTEX_INITIALIZER;
static void prof_add(const char *name, double ns) {
    pthread_mutex_lock(&prof_mu);
    uint32_t h = (uint32_t)(((uintptr_t)name >> 4) * 2654435761u) % PROF_NAMES;
    for (uint32_t i = 0; i < PROF_NAMES; i++, h = (h + 1) % PROF_NAMES)
        if (prof_s[h].name == name || !prof_s[h].name) { prof_s[h].name = name; prof_s[h].ns += ns; prof_s[h].n++; break; }
    pthread_mutex_unlock(&prof_mu);
}
static int prof_cmp(const void *a, const void *b) {
    double x = ((const typeof(prof_s[0]) *)a)->ns, y = ((const typeof(prof_s[0]) *)b)->ns; return x < y ? 1 : x > y ? -1 : 0;
}
static void prof_report(void) {
    static uint32_t frames; if (++frames % 300) return;
    pthread_mutex_lock(&prof_mu);
    typeof(prof_s[0]) *v = malloc(sizeof prof_s); memcpy(v, prof_s, sizeof prof_s); memset(prof_s, 0, sizeof prof_s);
    pthread_mutex_unlock(&prof_mu);
    qsort(v, PROF_NAMES, sizeof *v, prof_cmp);
    double total = 0; for (int i = 0; i < PROF_NAMES; i++) total += v[i].ns;
    RN_LOG("gpu profile: %.2f ms/frame in passes (%.1f empty passes/frame skipped); top:\n", total / 300 / 1e6, atomic_exchange(&skipped_passes, 0) / 300.0);
    for (int i = 0; i < 30 && v[i].name; i++) RN_LOG("  %6.2f ms  %5.1f/frame  %s\n", v[i].ns / 300 / 1e6, v[i].n / 300.0, v[i].name);
    free(v);
}
// a new encoder on cmd: its sample pair (render: descriptor attachment set here; compute: a pass descriptor)
static int prof_take(RnCmd *cmd) {
    uint32_t i = prof_next++ % PROF_N;
    prof_e[i].name = NULL; prof_e[i].ndisp = 0;
    cmd->prof = (int)i;
    struct ProfEntry *e = &prof_e[i];
    if (@available(macOS 26.0, *)) rn_cb_done(cmd->mtl, ^(double s0, double e0, NSError *err) {
        NSData *d = [HEAP(i) resolveCounterRange:NSMakeRange(HSLOT(i), 2)];
        if (d.length < 16) return;
        const uint64_t *t = d.bytes;
        if (!t[0] || t[1] < t[0] || t[1] - t[0] > 2400000000ull) return;   // (never written, or not this encoder's pair)
        prof_add(e->name ? e->name : "(empty pass)", (double)(t[1] - t[0]) * prof_ns_per_tick);
    });
    return (int)i;
}
void rn_prof_render(void *rpd, RnCmd *cmd) {
    cmd->prof = -1;
    if (!rn_prof_on()) return;
    prof_take(cmd);   // (rn_prof_begin / rn_prof_end write its timestamps)
    (void)rpd;
}
void *rn_prof_compute_encoder(RnCmd *cmd) {   // +1 retained: the caller takes it with __bridge_transfer
    cmd->prof = -1;
    if (!rn_prof_on()) return rn_cb_encoder(cmd->mtl, RN_ENC_COMPUTE, nil, cmd->at);
    prof_take(cmd); void *e = rn_cb_encoder(cmd->mtl, RN_ENC_COMPUTE, nil, cmd->at); rn_prof_begin(cmd, e, RN_ENC_COMPUTE); return e;
}
void rn_prof_name(RnCmd *cmd, const char *name) {
    rn_trace_name(cmd->enc, name);
    if (cmd->prof < 0) return;
    struct ProfEntry *e = &prof_e[cmd->prof];
    if (!e->name) e->name = name;
    e->ndisp++;
}
_Bool rn_prof_same(RnCmd *cmd, const char *name) { return cmd->prof < 0 || !prof_e[cmd->prof].name || prof_e[cmd->prof].name == name; }
void rn_prof_frame(void) { if (prof_heap) prof_report(); }
// the encoder's first and last timestamp (rn_pass.m / above when it is made, rn_enc_end before it ends)
void rn_prof_begin(RnCmd *cmd, void *enc, int kind) {
    if (!prof_heap || cmd->prof < 0 || !enc) return;
    if (@available(macOS 26.0, *)) {
        if (kind == RN_ENC_RENDER) [(__bridge id<MTL4RenderCommandEncoder>)enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:MTLRenderStageVertex intoHeap:HEAP(cmd->prof) atIndex:HSLOT(cmd->prof)];
        else [(__bridge id<MTL4ComputeCommandEncoder>)enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:HEAP(cmd->prof) atIndex:HSLOT(cmd->prof)];
    }
}
void rn_prof_end(RnCmd *cmd, void *enc, int kind) {
    if (!prof_heap || cmd->prof < 0 || !enc) return;
    if (@available(macOS 26.0, *)) {
        if (kind == RN_ENC_RENDER) [(__bridge id<MTL4RenderCommandEncoder>)enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:MTLRenderStageFragment intoHeap:HEAP(cmd->prof) atIndex:HSLOT(cmd->prof) + 1];
        else if (kind == RN_ENC_COMPUTE) [(__bridge id<MTL4ComputeCommandEncoder>)enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:HEAP(cmd->prof) atIndex:HSLOT(cmd->prof) + 1];
    }
    cmd->prof = -1;
}
// ---------------- where a frame's time goes (always on; a line every 5 seconds) ----------------
static _Atomic uint64_t wait_ns[RN_WAIT_N], wait_cnt[RN_WAIT_N];
_Atomic uint64_t rn_gpu_busy_ns;   // rn_frame.m: the GPU-busy clock (the engine's command buffers)
_Atomic uint64_t rn_gpu_all_ns;    // rn_mtl.m: the same over every command buffer committed
void rn_wait_add(int kind, uint64_t ns) { wait_ns[kind] += ns; wait_cnt[kind]++; }
static _Atomic uint32_t counts[8];
// The last 300 command buffers that ran, in the order they started, printed every ten seconds or so with
// RT_RN_TIMELINE=1, and (a few times a run) whenever the GPU sat idle over 3 ms a frame with work committed:
// when each was created, committed, started and ended (ms, from the first one's start), and its encoders' kinds.
#define TL_N 512
static struct { uint64_t serial; double created, committed, start, end; char kinds[16]; int tag; } tl[TL_N];
static uint32_t tl_next; static pthread_mutex_t tl_mu = PTHREAD_MUTEX_INITIALIZER;
static int tl_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_TIMELINE") != NULL; return v; }
void rn_timeline_add(uint64_t serial, double created, double committed, double start, double end, id kinds, int tag) {
    pthread_mutex_lock(&tl_mu);
    typeof(tl[0]) *e = &tl[tl_next++ % TL_N];
    e->serial = serial; e->created = created; e->committed = committed; e->start = start; e->end = end; e->tag = tag;
    snprintf(e->kinds, sizeof e->kinds, "%s", ((NSString *)kinds).UTF8String);
    pthread_mutex_unlock(&tl_mu);
}
static int tl_cmp(const void *a, const void *b) { double x = ((const typeof(tl[0]) *)a)->start, y = ((const typeof(tl[0]) *)b)->start; return x < y ? -1 : x > y; }
static void tl_dump(bool stalled) {
    static uint32_t calls, stalls;
    if (stalled && !tl_on()) { if (stalls++ >= 6) return; }
    else if (!tl_on() || ++calls % 2) return;
    typeof(tl[0]) *v = malloc(sizeof tl);
    pthread_mutex_lock(&tl_mu); memcpy(v, tl, sizeof tl); pthread_mutex_unlock(&tl_mu);
    qsort(v, TL_N, sizeof *v, tl_cmp);
    int from = TL_N - 300; double t0 = v[from].start, prev_end = t0;
    RN_LOG("timeline: serial, created, committed, started, ended (ms), idle before it, encoders, tag (1 present copy, 2 present queue, 4 zero-buffer fill, 5 engine transfer, 6 image clear); a transfer's digits: 2 to texture, 3 clear, 5/6 buffer copies, 7 read back)\n");
    for (int i = from; i < TL_N; i++) {
        if (v[i].start <= 0) continue;
        RN_LOG("tl %6llu  %8.2f %8.2f %8.2f %8.2f  %6.2f  %-15s %d\n", (unsigned long long)v[i].serial, (v[i].created - t0) * 1e3, (v[i].committed - t0) * 1e3,
               (v[i].start - t0) * 1e3, (v[i].end - t0) * 1e3, v[i].start > prev_end ? (v[i].start - prev_end) * 1e3 : 0.0, v[i].kinds, v[i].tag);
        if (v[i].tag != 2 && v[i].end > prev_end) prev_end = v[i].end;
    }
    free(v);
}
// RT_RN_GPUPROF: what the frame's render passes load and store, by target size and format (uncompressed bytes: the
// renderer's targets have no lossless compression, so this is what moves between memory and the tile buffers)
static struct { uint32_t w, h, fmt, n; uint64_t load, store; } traffic[64]; static pthread_mutex_t traffic_mu = PTHREAD_MUTEX_INITIALIZER;
static uint32_t fmt_bytes(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatR8Unorm: case MTLPixelFormatStencil8: return 1;
    case MTLPixelFormatRG8Unorm: case MTLPixelFormatR16Float: case MTLPixelFormatR16Unorm: case MTLPixelFormatDepth16Unorm: return 2;
    case MTLPixelFormatRGBA16Float: case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRG32Float: return 8;
    case MTLPixelFormatRGBA32Float: return 16;
    case MTLPixelFormatDepth32Float_Stencil8: return 5;
    default: return 4;
    }
}
void rn_dbg_pass_traffic(void *rpp) {
    extern bool rn_prof_on(void); if (!rn_prof_on()) return;
    MTLRenderPassDescriptor *rp = (__bridge MTLRenderPassDescriptor *)rpp;
    pthread_mutex_lock(&traffic_mu);
    for (int i = 0; i < 9; i++) {
        MTLRenderPassAttachmentDescriptor *a = i < 8 ? (MTLRenderPassAttachmentDescriptor *)rp.colorAttachments[i] : (MTLRenderPassAttachmentDescriptor *)rp.depthAttachment;
        id<MTLTexture> t = a.texture; if (!t) continue;
        uint32_t w = (uint32_t)t.width, h = (uint32_t)t.height, f = (uint32_t)t.pixelFormat;
        uint64_t bytes = (uint64_t)w * h * fmt_bytes(t.pixelFormat) * MAX(t.sampleCount, 1u);
        for (int k = 0; k < 64; k++) {
            if (traffic[k].n && !(traffic[k].w == w && traffic[k].h == h && traffic[k].fmt == f)) continue;
            traffic[k].w = w; traffic[k].h = h; traffic[k].fmt = f; traffic[k].n++;
            if (a.loadAction == MTLLoadActionLoad) traffic[k].load += bytes;
            if (a.storeAction != MTLStoreActionDontCare) traffic[k].store += bytes;
            break;
        }
    }
    pthread_mutex_unlock(&traffic_mu);
}
// Is memory short? What macOS had to bring back for the game since the last line (pages it had compressed, pages read
// from disk), and every 30 seconds where the game's memory is: by kind of region, and the largest regions.
#include <mach/mach_vm.h>
typedef struct { uint64_t at, size, in, out; uint32_t tag; } MemRegion;   // in: in memory, out: compressed or swapped out
static int region_cmp(const void *a, const void *b) {
    uint64_t x = ((const MemRegion *)a)->in + ((const MemRegion *)a)->out, y = ((const MemRegion *)b)->in + ((const MemRegion *)b)->out;
    return x < y ? 1 : x > y ? -1 : 0;
}
static void regions_report(void) {
    static MemRegion tag[256], top[4096]; uint32_t n = 0; uint64_t t0 = rn_now();
    memset(tag, 0, sizeof tag);
    mach_vm_address_t at = 0; mach_vm_size_t size = 0; natural_t depth = 0;
    for (uint32_t k = 0; k < 400000; k++) {
        vm_region_submap_info_data_64_t i; mach_msg_type_number_t c = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &at, &size, &depth, (vm_region_recurse_info_t)&i, &c) != KERN_SUCCESS) break;
        if (i.is_submap) { depth++; continue; }
        MemRegion r = {at, size, (uint64_t)i.pages_resident * vm_kernel_page_size, (uint64_t)i.pages_swapped_out * vm_kernel_page_size, i.user_tag & 255};
        tag[r.tag].size += r.size; tag[r.tag].in += r.in; tag[r.tag].out += r.out; tag[r.tag].tag = r.tag;
        if (r.in + r.out > 8u << 20 && n < 4096) top[n++] = r;
        at += size;
    }
    qsort(tag, 256, sizeof *tag, region_cmp); qsort(top, n, sizeof *top, region_cmp);
    RN_LOG("memory by kind (macOS's region tag: in memory + compressed or swapped out, of reserved, MB), walked in %.0f ms:\n", (rn_now() - t0) / 1e6);
    for (int k = 0; k < 12 && tag[k].in + tag[k].out; k++) RN_LOG("  tag %3u: %6llu + %5llu of %7llu\n", tag[k].tag, tag[k].in >> 20, tag[k].out >> 20, tag[k].size >> 20);
    for (uint32_t k = 0; k < 24 && k < n; k++) RN_LOG("  region %llx tag %3u: %6llu + %5llu of %7llu\n", top[k].at, top[k].tag, top[k].in >> 20, top[k].out >> 20, top[k].size >> 20);
}
static void paging_report(double f) {
    static int64_t back0; static int32_t disk0, faults0; static uint32_t n; static _Atomic int busy;
    task_vm_info_data_t vi; mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    task_events_info_data_t ev; mach_msg_type_number_t ec = TASK_EVENTS_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &c) != KERN_SUCCESS || task_info(mach_task_self(), TASK_EVENTS_INFO, (task_info_t)&ev, &ec) != KERN_SUCCESS) return;
    RN_LOG("paging a frame: %.1f pages uncompressed, %.1f read from disk, %.1f faults; %.0f MB of the game is compressed now\n",
           (vi.decompressions - back0) / f, (ev.pageins - disk0) / f, (ev.faults - faults0) / f, vi.compressed / 1048576.0);
    back0 = vi.decompressions; disk0 = ev.pageins; faults0 = ev.faults;
    if (n++ % 6 == 0 && !atomic_exchange(&busy, 1))
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ regions_report(); atomic_store(&busy, 0); });
}
// What the CPU spends on a frame, from the processor's own counters (macOS keeps them per process): instructions and
// clock cycles, on the fast cores and the efficiency ones. More instructions: more work. Fewer cycles a second: slower cores.
#include <libproc.h>
#include <sys/resource.h>
#include <mach/mach_time.h>
static void work_report(double f) {
    static struct rusage_info_v6 was; static bool have;
    struct rusage_info_v6 r;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t *)&r)) return;
    mach_timebase_info_data_t tb; mach_timebase_info(&tb); double ms = (double)tb.numer / tb.denom / 1e6;
    if (have) {
        double pi = r.ri_pinstructions - was.ri_pinstructions, pc = r.ri_pcycles - was.ri_pcycles;
        double ei = (r.ri_instructions - was.ri_instructions) - pi, ec = (r.ri_cycles - was.ri_cycles) - pc;
        double pt = (r.ri_user_ptime - was.ri_user_ptime + r.ri_system_ptime - was.ri_system_ptime) * ms;
        double all = (r.ri_user_time - was.ri_user_time + r.ri_system_time - was.ri_system_time) * ms, et = all - pt;
        double sys = (r.ri_system_time - was.ri_system_time) * ms;
        RN_LOG("cpu work a frame: %.0f M instructions, %.1f ms of core time (%.1f of it in the kernel); fast cores %.0f M in %.1f ms at %.2f GHz, %.2f a cycle; "
               "efficiency cores %.0f M in %.1f ms at %.2f GHz, %.2f a cycle\n", (pi + ei) / f / 1e6, all / f, sys / f,
               pi / f / 1e6, pt / f, pt > 0 ? pc / pt / 1e6 : 0, pc > 0 ? pi / pc : 0, ei / f / 1e6, et / f, et > 0 ? ec / et / 1e6 : 0, ec > 0 ? ei / ec : 0);
    }
    was = r; have = true;
}
// RT_RN_CPU_PROF=file: where the running threads are, 200 times a second, appended as {ms, thread, pc, lr} (4 x 8
// bytes) after a header {magic, the image's load address, the clock at ms 0}; tools outside name the addresses. No thread is suspended by us.
#include <mach-o/dyld.h>
#include <mach/thread_act.h>
static void *cpu_prof(void *path) {
    pthread_setname_np("cpu profiler"); pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    FILE *o = fopen(path, "wb"); if (!o) return NULL;
    uint64_t head[4] = {0x464f525055504352ull, (uint64_t)(uintptr_t)_dyld_get_image_header(0), rn_now(), 0}; fwrite(head, sizeof head, 1, o);
    thread_act_array_t th = NULL; mach_msg_type_number_t n = 0; uint64_t t0 = head[2]; thread_t self = mach_thread_self();
    for (uint32_t tick = 0;; tick++) {
        if (tick % 200 == 0) {
            for (mach_msg_type_number_t i = 0; i < n; i++) mach_port_deallocate(mach_task_self(), th[i]);
            if (th) vm_deallocate(mach_task_self(), (vm_address_t)th, n * sizeof *th);
            th = NULL; n = 0; if (task_threads(mach_task_self(), &th, &n) != KERN_SUCCESS) { th = NULL; n = 0; }
            fflush(o);
            for (mach_msg_type_number_t i = 0; i < n; i++) {
                char name[64] = "";
                pthread_t pt = pthread_from_mach_thread_np(th[i]);
                if (pt) pthread_getname_np(pt, name, sizeof name);
                rn_trace_thread(th[i], name[0] ? name : "unnamed");
            }
        }
        uint64_t t = (rn_now() - t0) / 1000000;
        for (mach_msg_type_number_t i = 0; i < n; i++) {
            if (th[i] == self) continue;
            thread_basic_info_data_t b; mach_msg_type_number_t c = THREAD_BASIC_INFO_COUNT;
            if (thread_info(th[i], THREAD_BASIC_INFO, (thread_info_t)&b, &c) != KERN_SUCCESS || b.run_state != TH_STATE_RUNNING) continue;
            arm_thread_state64_t st; c = ARM_THREAD_STATE64_COUNT;
            if (thread_get_state(th[i], ARM_THREAD_STATE64, (thread_state_t)&st, &c) != KERN_SUCCESS) continue;
            uint64_t rec[4] = {t, th[i], (uint64_t)arm_thread_state64_get_pc(st), (uint64_t)arm_thread_state64_get_lr(st)};
            fwrite(rec, sizeof rec, 1, o);
        }
        usleep(5000);
    }
}
static void cpu_prof_start(void) {
    static bool done; if (done) return; done = true;
    const char *e = getenv("RT_RN_CPU_PROF"); pthread_t t;
    if (e && *e && !pthread_create(&t, NULL, cpu_prof, strdup(e))) { pthread_detach(t); RN_LOG("cpu profile: to %s\n", e); }
}
static void traffic_report(double frames) {
    extern bool rn_prof_on(void); if (!rn_prof_on()) return;
    typeof(traffic[0]) v[64];
    pthread_mutex_lock(&traffic_mu); memcpy(v, traffic, sizeof v); memset(traffic, 0, sizeof traffic); pthread_mutex_unlock(&traffic_mu);
    double load = 0, store = 0; for (int k = 0; k < 64; k++) { load += v[k].load; store += v[k].store; }
    RN_LOG("render pass targets a frame: %.1f MB loaded, %.1f MB stored (uncompressed); by size and format:\n", load / frames / 1048576, store / frames / 1048576);
    for (int k = 0; k < 64; k++) if (v[k].n && (v[k].load + v[k].store) / frames > 1048576)
        RN_LOG("  %5ux%-5u format %3u: %5.1f attachments a frame, %6.1f MB loaded, %6.1f MB stored\n", v[k].w, v[k].h, v[k].fmt, v[k].n / frames, v[k].load / frames / 1048576, v[k].store / frames / 1048576);
}
static _Atomic uint32_t sites[16];
void rn_count_site(int site) { sites[site & 15]++; }
// where the GPU's idle time between command buffers goes: before the next one was committed (the CPU was late), or
// after (it was committed and still did not start). Also the time from a commit to its start, summed.
static _Atomic uint64_t gap_cpu_ns, gap_gpu_ns, gap_lat_ns, gap_present_ns;
static double gap_after_ms;   // the last report's idle after commit, a frame (a stall prints the timeline)
// every thread that used more than 2 % of a core since the last call, by name: which threads the frame's CPU time
// goes to (the game's workers, Metal's submission and completion queues), read from inside the process
static void threads_report(void) {
    static struct { uint64_t id, ns; } prev[256]; static uint32_t nprev; static uint64_t last;
    thread_act_array_t th; mach_msg_type_number_t n = 0;
    if (task_threads(mach_task_self(), &th, &n) != KERN_SUCCESS) return;
    uint64_t now = rn_now(); double wall = last ? (double)(now - last) : 0; last = now;
    static typeof(prev) cur; uint32_t ncur = 0; char line[1400]; int at = 0;
    for (mach_msg_type_number_t i = 0; i < n; i++) {
        thread_identifier_info_data_t ii; mach_msg_type_number_t c = THREAD_IDENTIFIER_INFO_COUNT;
        thread_extended_info_data_t ei; mach_msg_type_number_t ce = THREAD_EXTENDED_INFO_COUNT;
        if (thread_info(th[i], THREAD_IDENTIFIER_INFO, (thread_info_t)&ii, &c) == KERN_SUCCESS &&
            thread_info(th[i], THREAD_EXTENDED_INFO, (thread_info_t)&ei, &ce) == KERN_SUCCESS) {
            uint64_t ns = ei.pth_user_time + ei.pth_system_time, was = 0; bool seen = false;
            for (uint32_t k = 0; k < nprev; k++) if (prev[k].id == ii.thread_id) { was = prev[k].ns; seen = true; break; }
            if (ncur < 256) { cur[ncur].id = ii.thread_id; cur[ncur++].ns = ns; }
            double share = seen && wall > 0 ? 100.0 * (double)(ns - was) / wall : 0;
            if (share > 2.0 && at < (int)sizeof line - 96) {
                char name[64] = ""; pthread_t pt = pthread_from_mach_thread_np(th[i]);
                if (pt) pthread_getname_np(pt, name, sizeof name);
                if (!name[0] && ii.dispatch_qaddr) snprintf(name, sizeof name, "dispatch thread");
                at += snprintf(line + at, sizeof line - at, " %s %.0f%% (pri %d);", name[0] ? name : "unnamed", share, ei.pth_curpri);
            }
        }
        mach_port_deallocate(mach_task_self(), th[i]);
    }
    vm_deallocate(mach_task_self(), (vm_address_t)th, n * sizeof *th);
    memcpy(prev, cur, sizeof prev); nprev = ncur;
    if (at) RN_LOG("threads over 2 %% of a core:%s\n", line);
}
_Atomic uint64_t rn_call_ns[8], rn_call_max[8], rn_call_n[8];   // rn_mtl.m, rn_swap.m: time inside Metal's commit and present calls
void rn_gap_add(double commit, double start, double end, int tag) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static double covered;
    pthread_mutex_lock(&mu);
    if (covered > 0 && start > covered && start - covered < 1.0) {
        double mid = commit < covered ? covered : commit > start ? start : commit;
        gap_cpu_ns += (uint64_t)((mid - covered) * 1e9); gap_gpu_ns += (uint64_t)((start - mid) * 1e9);
        if (tag == 1) gap_present_ns += (uint64_t)((start - mid) * 1e9);
    }
    if (start > commit) gap_lat_ns += (uint64_t)((start - commit) * 1e9);
    if (end > covered) covered = end;
    pthread_mutex_unlock(&mu);
}
void rn_count_add(int what) { counts[what < 0 || what > 7 ? 7 : what]++; }
static void budget_frame(void) {
    static uint64_t t0, busy0, all0; static uint32_t frames;
    uint64_t now = rn_now();
    if (!t0) { t0 = now; busy0 = rn_gpu_busy_ns; all0 = rn_gpu_all_ns; }
    frames++;
    if (now - t0 < 5000000000ull) return;
    double f = frames, w[RN_WAIT_N], blocked = 0;
    for (int k = 0; k < RN_WAIT_N; k++) { w[k] = atomic_exchange(&wait_ns[k], 0) / 1e6 / f; atomic_store(&wait_cnt[k], 0); blocked += w[k]; }
    uint64_t busy = rn_gpu_busy_ns, all = rn_gpu_all_ns;
    RN_LOG("frame time: %.1f ms a frame (%.1f fps); GPU busy %.1f ms (%.1f in the engine's command buffers); CPU blocked %.1f ms: drawable %.1f, frames in flight %.1f, fences %.1f, semaphores %.1f, queries %.1f, argument ring %.1f\n",
           (now - t0) / 1e6 / f, f * 1e9 / (now - t0), (all - all0) / 1e6 / f, (busy - busy0) / 1e6 / f, blocked, w[0], w[1], w[2], w[3], w[4], w[5]);
    {
        double n[8]; for (int k = 0; k < 8; k++) n[k] = atomic_exchange(&counts[k], 0) / f;
        RN_LOG("submitted a frame: %.0f command buffers, %.0f encoders (kinds 0..5: %.0f %.0f %.0f %.0f %.0f %.0f), %.0f barriers\n",
               n[0], n[2] + n[3] + n[4] + n[5] + n[6] + n[7], n[2], n[3], n[4], n[5], n[6], n[7], n[1]);
        double s[16]; for (int k = 0; k < 16; k++) s[k] = atomic_exchange(&sites[k], 0) / f;
        RN_LOG("barriers a frame by site: copies %.0f, count draws %.0f, dispatch clamp %.0f, engine barrier in compute %.0f, in blit %.0f, uploads %.0f, acceleration structures %.0f, trace rays %.0f; compressed targets reset %.0f; empty command buffers not sent %.0f\n",
               s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9]);
        { extern _Atomic uint64_t rn_big_ns, rn_big_n, rn_big_bytes;
          RN_LOG("bindless tables re-encoded a frame: %.1f (%.2f ms, %.0f KB)\n", atomic_exchange(&rn_big_n, 0) / f, atomic_exchange(&rn_big_ns, 0) / 1e6 / f, atomic_exchange(&rn_big_bytes, 0) / 1024.0 / f); }
        gap_after_ms = atomic_load(&gap_gpu_ns) / 1e6 / f;
        RN_LOG("GPU idle a frame: %.1f ms before the next command buffer was committed, %.1f ms after (%.1f of it before the present copy); commit to start %.2f ms a command buffer\n",
               atomic_exchange(&gap_cpu_ns, 0) / 1e6 / f, atomic_exchange(&gap_gpu_ns, 0) / 1e6 / f, atomic_exchange(&gap_present_ns, 0) / 1e6 / f, n[0] > 0 ? atomic_exchange(&gap_lat_ns, 0) / 1e6 / f / n[0] : 0.0);
        {   // where the calling threads wait inside Metal: per second of wall time, and the longest single call
            static const char *what[8] = {"frame", "present copy", "present queue", "3", "zero fill", "transfer", "image clear", "present call"};
            char line[512]; int at = 0;
            for (int k = 0; k < 8; k++) {
                uint64_t ns = atomic_exchange(&rn_call_ns[k], 0), mx = atomic_exchange(&rn_call_max[k], 0), n = atomic_exchange(&rn_call_n[k], 0);
                if (n) at += snprintf(line + at, sizeof line - at, " %s %llu calls %.2f ms total, longest %.2f;", what[k], (unsigned long long)n, ns / 1e6, mx / 1e6);
            }
            if (at) RN_LOG("time inside Metal's commit and present calls since the last line:%s\n", line);
        }
    }
    {   // is the machine holding the CPU back? macOS's thermal state, and how fast this thread's core runs a fixed
        // piece of work now against the fastest it has run it (a few hundred microseconds, every five seconds)
        static volatile uint64_t sink; static uint64_t best;
        uint64_t s0 = rn_now(), x = 88172645463325252ull;
        for (int i = 0; i < 400000; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; }
        sink = x;
        uint64_t took = rn_now() - s0; if (!best || took < best) best = took;
        static const char *names[] = {"nominal", "fair", "serious", "critical"};
        NSInteger ts = NSProcessInfo.processInfo.thermalState;
        extern int pthread_cpu_number_np(size_t *); size_t cpu = 0; pthread_cpu_number_np(&cpu);
        RN_LOG("machine: thermal state %s; this core (cpu %zu) runs at %.0f %% of its best speed (%.0f us for the test loop, best %.0f)\n",
               ts >= 0 && ts < 4 ? names[ts] : "?", cpu, 100.0 * best / took, took / 1e3, best / 1e3);
    }
    threads_report();
    traffic_report(f);
    tl_dump(gap_after_ms > 3.0);
    paging_report(f);
    work_report(f);
    cpu_prof_start();
    {   // memory: the whole process, and what Metal has allocated of it
        task_vm_info_data_t vi; mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &cnt) == KERN_SUCCESS)
            RN_LOG("memory: %.1f GB in use by the game (%.1f GB of it Metal's), of %.0f GB\n", vi.phys_footprint / 1073741824.0,
                   RN_OBJ(id<MTLDevice>, rn_gpu.mtl).currentAllocatedSize / 1073741824.0, NSProcessInfo.processInfo.physicalMemory / 1073741824.0);
        extern void rn_alloc_stats(int64_t *now, int64_t *made, double *free_mb);
        int64_t allocs, made; double held;
        rn_alloc_stats(&allocs, &made, &held);
        RN_LOG("command allocators: %lld (%lld made so far), the free ones hold %.0f MB\n", allocs, made, held);
        extern int rn_resident_stats(uint64_t *largest, uint64_t *all);
        uint64_t largest, all;
        int sets = rn_resident_stats(&largest, &all);
        RN_LOG("residency sets: %d, the largest %.0f MB of %.0f MB\n", sets, largest / 1048576.0, all / 1048576.0);
    }
    if (prof_heap) {
        pthread_mutex_lock(&prof_mu);
        typeof(prof_s[0]) *v = malloc(sizeof prof_s); memcpy(v, prof_s, sizeof prof_s); memset(prof_s, 0, sizeof prof_s);
        pthread_mutex_unlock(&prof_mu);
        qsort(v, PROF_NAMES, sizeof *v, prof_cmp);
        double total = 0; for (int i = 0; i < PROF_NAMES; i++) total += v[i].ns;
        RN_LOG("gpu profile: %.2f ms a frame in render and compute passes; top:\n", total / f / 1e6);
        for (int i = 0; i < 40 && v[i].name; i++) RN_LOG("  %6.2f ms  %5.1f a frame  %s\n", v[i].ns / f / 1e6, v[i].n / f, v[i].name);
        free(v);
    }
    t0 = now; busy0 = busy; all0 = all; frames = 0;
}
