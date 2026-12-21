// NVIDIA Streamline (sl.interposer.dll, SDK 2.12) answered natively: the game's DLSS Super Resolution runs on MetalFX
// (rn_metalfx.m). The game loads the interposer from streamline\production, checks its signature and looks up the
// core functions one by one (F_140c9b8a0); patches.txt answers the check, hands it a module handle of ours and
// returns these functions from the lookups. Feature functions (slDLSSSetOptions, ...) come through
// slGetFeatureFunction. Frame generation (DLSS-G) is MetalFX's frame interpolator: the game tags its frame without the
// UI, the UI, depth and motion, and rn_swap.m presents the generated frame before each real one (rn_sl_frame_gen).
// Reflex is reported for frame generation's sake and does nothing (see supported); ray reconstruction (DLSS-RR) is
// reported unsupported.
//
// The structures are Streamline's (MIT, github.com/NVIDIA-RTX/Streamline, include/), read by offset: every one starts
// with sl::BaseStructure {next, 16-byte type id, version}, 32 bytes. RT_SL_LOG=1 logs every call.
#import <Metal/Metal.h>
#include <pthread.h>
#include <string.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_metalfx.h"
#include "rt.h"

enum { SL_OK = 0, SL_INVALID_PARAMETER = 25, SL_FEATURE_MISSING = 31, SL_FEATURE_NOT_SUPPORTED = 32 };
enum { FEATURE_DLSS = 0, FEATURE_REFLEX = 3, FEATURE_PCL = 4, FEATURE_DLSS_G = 1000, FEATURE_DLSS_RR = 1001 };
// sl::BufferType: the resource tags read here
enum { TAG_DEPTH = 0, TAG_MOTION = 1, TAG_HUDLESS = 2, TAG_COLOR_IN = 3, TAG_COLOR_OUT = 4, TAG_EXPOSURE = 13, TAG_UI = 23,
       TAG_BACKBUFFER = 53, NTAG = 54 };
enum { BOOL_FALSE = 0, BOOL_TRUE = 1 };   // sl::Boolean (2: not given)

static bool logging(void) { static int l = -1; if (l < 0) l = getenv("RT_SL_LOG") != NULL; return l; }
#define SL_LOG(...) do { if (logging()) rt_log("[streamline] " __VA_ARGS__); } while (0)

// one viewport (sl::ViewportHandle): what the game tagged and set for it
typedef struct Viewport {
    uint32_t id; bool used;
    void *tex[NTAG];                 // id<MTLTexture> of each tagged buffer
    uint32_t extent_w[NTAG], extent_h[NTAG];
    // sl::DLSSOptions
    uint32_t mode, out_w, out_h; float pre_exposure; bool auto_exposure;
    // sl::Constants
    float jitter_x, jitter_y, mv_scale_x, mv_scale_y, near_plane, far_plane, fov, aspect; bool reset, depth_inverted;
    RnMfx *mfx;
    // sl::DLSSGOptions
    uint32_t fg_mode, fg_frames, fg_flags; bool fg_ui;
    RnMfxGen *gen;
    uint32_t presented;   // frames presented since the last slDLSSGGetState
} Viewport;
static Viewport viewports[4];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static uint32_t viewport_id(uint64_t handle) { return handle ? rd32(handle + 32) : 0; }   // its value, after the base
static Viewport *viewport(uint32_t vid) {
    for (int i = 0; i < 4; i++) if (viewports[i].used && viewports[i].id == vid) return &viewports[i];
    for (int i = 0; i < 4; i++) if (!viewports[i].used) {
        memset(&viewports[i], 0, sizeof viewports[i]);
        viewports[i].used = true; viewports[i].id = vid; viewports[i].pre_exposure = 1; viewports[i].mv_scale_x = viewports[i].mv_scale_y = 1;
        return &viewports[i];
    }
    return NULL;
}

static bool supported(uint32_t feature) {
    bool fg = rn_mfx_supported() && rn_mfx_gen_supported();
    // Reflex: the game turns frame generation off with it (F_140c988d0 lets Reflex's "unsupported" fall through to
    // r_streamlineLoadDLSS_FG and r_streamlineDLSSGMode), so it is there while frame generation is; its calls do
    // nothing and its state says low latency is not available
    return (feature == FEATURE_DLSS && rn_mfx_supported()) || ((feature == FEATURE_DLSS_G || feature == FEATURE_REFLEX) && fg);
}

// DLSS's render size for each sl::DLSSMode (output size times this): off, max performance, balanced, max quality,
// ultra performance, ultra quality, DLAA. Ratios MetalFX can't reach are brought to its largest.
static float mode_ratio(uint32_t mode) {
    static const float r[] = {1.0f, 0.5f, 0.58f, 2.0f / 3.0f, 1.0f / 3.0f, 0.77f, 1.0f};
    float k = mode < 7 ? r[mode] : 1.0f, min = 1.0f / rn_mfx_max_scale();
    return k < min ? min : k;
}

// ---- the frame token: a C++ object (sl::FrameToken has a virtual operator uint32_t), so a vtable comes first ----
typedef struct Token { uint64_t vtbl; uint8_t base[32]; uint32_t index; } Token;
static void token_index(CPU *c) { RET(rd32(A0 + offsetof(Token, index))); }
static Token tokens[8];
static uint64_t token_vtbl[1];

// ---- core functions ----
// slInit(const Preferences&, uint64_t sdkVersion)
static void sl_init(CPU *c) {
    uint64_t p = A0; uint64_t f = rd64(p + 96); uint32_t n = rd32(p + 104);   // featuresToLoad, numFeaturesToLoad
    char list[256] = ""; size_t at = 0;
    for (uint32_t i = 0; i < n && i < 16 && f; i++) at += snprintf(list + at, sizeof list - at, " %u", rd32(f + 4 * i));
    rt_log("[streamline] slInit (SDK %llx): features%s; DLSS runs on MetalFX%s\n", (unsigned long long)A1, list, rn_mfx_supported() ? "" : " (not available on this GPU)");
    RET(SL_OK);
}
static void sl_shutdown(CPU *c) {
    pthread_mutex_lock(&mu);
    for (int i = 0; i < 4; i++) { rn_mfx_free(viewports[i].mfx); viewports[i].mfx = NULL; viewports[i].used = false; }
    pthread_mutex_unlock(&mu);
    RET(SL_OK);
}
// slIsFeatureSupported(Feature, const AdapterInfo&)
static void sl_is_feature_supported(CPU *c) { SL_LOG("slIsFeatureSupported %u -> %d\n", (uint32_t)A0, supported((uint32_t)A0)); RET(supported((uint32_t)A0) ? SL_OK : SL_FEATURE_NOT_SUPPORTED); }
// slIsFeatureLoaded(Feature, bool&)
static void sl_is_feature_loaded(CPU *c) { wr8(A1, supported((uint32_t)A0)); RET(SL_OK); }
// slSetFeatureLoaded(Feature, bool)
static void sl_set_feature_loaded(CPU *c) {
    SL_LOG("slSetFeatureLoaded %u %u\n", (uint32_t)A0, (uint8_t)A1);
    if ((uint32_t)A0 == FEATURE_DLSS_G && !(uint8_t)A1) {   // unloaded: no frame generation until it is set again
        pthread_mutex_lock(&mu);
        for (int i = 0; i < 4; i++) viewports[i].fg_mode = 0;
        pthread_mutex_unlock(&mu);
    }
    RET(supported((uint32_t)A0) || !(uint8_t)A1 ? SL_OK : SL_FEATURE_NOT_SUPPORTED);
}
// slGetFeatureRequirements(Feature, FeatureRequirements&): Vulkan, one viewport, no extensions or queues of its own
static void sl_get_feature_requirements(CPU *c) {
    if (!supported((uint32_t)A0)) { RET(SL_FEATURE_NOT_SUPPORTED); return; }
    uint64_t r = A1;
    static const uint32_t tags[] = {TAG_DEPTH, TAG_MOTION, TAG_COLOR_IN, TAG_COLOR_OUT};
    wr32(r + 32, 1u << 2);   // flags: eVulkanSupported
    wr32(r + 36, 1); wr32(r + 40, 4);   // maxNumCPUThreads, maxNumViewports
    wr32(r + 44, 4); wr64(r + 48, G(tags));   // the tags it needs
    for (uint32_t o = 104; o < 184; o += 8) wr64(r + o, 0);   // the Vulkan queues, extensions and features
    RET(SL_OK);
}
// slGetFeatureVersion(Feature, FeatureVersion&): {major, minor, build} for Streamline and for NGX
static void sl_get_feature_version(CPU *c) {
    if (!supported((uint32_t)A0)) { RET(SL_FEATURE_NOT_SUPPORTED); return; }
    uint64_t v = A1;
    wr32(v + 32, 2); wr32(v + 36, 12); wr32(v + 40, 0);
    wr32(v + 44, 3); wr32(v + 48, 10); wr32(v + 52, 0);
    RET(SL_OK);
}
static void sl_upgrade_interface(CPU *c) { RET(SL_OK); }   // slUpgradeInterface(void**): Vulkan has no interfaces to wrap
static void sl_get_native_interface(CPU *c) { wr64(A1, A0); RET(SL_OK); }   // slGetNativeInterface(proxy, void** base)
static void sl_set_vulkan_info(CPU *c) { RET(SL_OK); }   // slSetVulkanInfo(const VulkanInfo&): the renderer is ours
// slGetNewFrameToken(FrameToken*&, const uint32_t* frameIndex)
static void sl_get_new_frame_token(CPU *c) {
    static uint32_t next;
    pthread_mutex_lock(&mu);
    if (!token_vtbl[0]) token_vtbl[0] = rt_host_fn(token_index, "sl::FrameToken::operator uint32_t");
    uint32_t index = A1 ? rd32(A1) : next;
    next = index + 1;
    Token *t = &tokens[index % 8];
    t->vtbl = G(token_vtbl); t->index = index;
    pthread_mutex_unlock(&mu);
    wr64(A0, G(t));
    RET(SL_OK);
}

// the texture of an sl::Resource {type, VkImage native, memory, VkImageView view, ...}: its view's, else its image's
static void *resource_tex(uint64_t r) {
    if (!r) return NULL;
    RnImageView *v = PTR(rd64(r + 56));
    if (v && v->tex) return v->tex;
    RnImage *im = PTR(rd64(r + 40));
    return im ? im->tex : NULL;
}
// tags: an array of sl::ResourceTag {Resource*, BufferType, lifecycle, Extent {top, left, width, height}}, 64 bytes each
static void set_tags(uint32_t vid, uint64_t tags, uint32_t n) {
    pthread_mutex_lock(&mu);
    Viewport *vp = viewport(vid);
    for (uint32_t i = 0; vp && i < n; i++) {
        uint64_t t = tags + 64ull * i;
        uint32_t type = rd32(t + 40);
        if (type >= NTAG) continue;
        vp->tex[type] = resource_tex(rd64(t + 32));
        vp->extent_w[type] = rd32(t + 56); vp->extent_h[type] = rd32(t + 60);
        SL_LOG("tag %u: viewport %u %p extent %ux%u\n", type, vid, vp->tex[type], vp->extent_w[type], vp->extent_h[type]);
    }
    pthread_mutex_unlock(&mu);
}
// slSetTag(const ViewportHandle&, const ResourceTag*, uint32_t, CommandBuffer*)
static void sl_set_tag(CPU *c) { set_tags(viewport_id(A0), A1, (uint32_t)A2); RET(SL_OK); }
// slSetTagForFrame(const FrameToken&, const ViewportHandle&, const ResourceTag*, uint32_t, CommandBuffer*)
static void sl_set_tag_for_frame(CPU *c) { set_tags(viewport_id(A1), A2, (uint32_t)A3); RET(SL_OK); }
// slSetConstants(const Constants&, const FrameToken&, const ViewportHandle&)
static void sl_set_constants(CPU *c) {
    uint64_t k = A0;
    pthread_mutex_lock(&mu);
    Viewport *vp = viewport(viewport_id(A2));
    if (vp) {
        uint32_t u;
        u = rd32(k + 352); memcpy(&vp->jitter_x, &u, 4); u = rd32(k + 356); memcpy(&vp->jitter_y, &u, 4);
        u = rd32(k + 360); memcpy(&vp->mv_scale_x, &u, 4); u = rd32(k + 364); memcpy(&vp->mv_scale_y, &u, 4);
        vp->depth_inverted = rd8(k + 444) == BOOL_TRUE;
        u = rd32(k + 424); memcpy(&vp->near_plane, &u, 4); u = rd32(k + 428); memcpy(&vp->far_plane, &u, 4);
        u = rd32(k + 432); memcpy(&vp->fov, &u, 4); u = rd32(k + 436); memcpy(&vp->aspect, &u, 4);
        vp->reset = rd8(k + 447) == BOOL_TRUE;
    }
    pthread_mutex_unlock(&mu);
    RET(SL_OK);
}
// slFreeResources(Feature, const ViewportHandle&)
static void sl_free_resources(CPU *c) {
    pthread_mutex_lock(&mu);
    Viewport *vp = viewport(viewport_id(A1));
    if (vp && (uint32_t)A0 == FEATURE_DLSS) { rn_mfx_free(vp->mfx); vp->mfx = NULL; }
    if (vp && (uint32_t)A0 == FEATURE_DLSS_G) { rn_mfx_gen_free(vp->gen); vp->gen = NULL; }
    pthread_mutex_unlock(&mu);
    RET(SL_OK);
}
// slEvaluateFeature(Feature, const FrameToken&, const BaseStructure** inputs, uint32_t n, CommandBuffer*): the inputs
// name the viewport (sl::ViewportHandle) and may carry tags of their own (sl::ResourceTag)
static const uint8_t type_viewport[16] = {0x35, 0x64, 0x1b, 0x17, 0x3c, 0x9b, 0xc8, 0x4f, 0x99, 0x94, 0xfb, 0xe5, 0x25, 0x69, 0xaa, 0xa4};
static const uint8_t type_tag[16] = {0xad, 0x5a, 0x6a, 0x4c, 0x45, 0xb4, 0x6c, 0x49, 0x87, 0xff, 0x1a, 0xf3, 0x84, 0x5b, 0xe6, 0x53};
static void sl_evaluate_feature(CPU *c) {
    uint32_t feature = (uint32_t)A0; uint64_t inputs = A2; uint32_t n = (uint32_t)A3;
    RnCmd *cmd = PTR(AN(4));
    if (feature != FEATURE_DLSS || !supported(feature)) { RET(SL_FEATURE_NOT_SUPPORTED); return; }
    uint32_t vid = 0;
    for (uint32_t i = 0; i < n; i++)
        for (uint64_t s = rd64(inputs + 8ull * i); s; s = rd64(s)) {
            if (!memcmp(PTR(s + 8), type_viewport, 16)) vid = viewport_id(s);
            else if (!memcmp(PTR(s + 8), type_tag, 16)) set_tags(vid, s, 1);
        }
    pthread_mutex_lock(&mu);
    Viewport *vp = viewport(vid);
    bool done = false;
    if (vp) {
        if (!vp->mfx) vp->mfx = rn_mfx_new();
        uint32_t cw = vp->extent_w[TAG_COLOR_IN], ch = vp->extent_h[TAG_COLOR_IN];
        id<MTLTexture> color = (__bridge id<MTLTexture>)vp->tex[TAG_COLOR_IN];
        // sl::Constants::mvecScale brings the motion vectors to -1..1 of the render size; MetalFX's scale to pixels
        float rw = cw ? cw : color.width, rh = ch ? ch : color.height;
        RnMfxFrame f = {
            .color = vp->tex[TAG_COLOR_IN], .depth = vp->tex[TAG_DEPTH], .motion = vp->tex[TAG_MOTION],
            .output = vp->tex[TAG_COLOR_OUT], .exposure = vp->tex[TAG_EXPOSURE],
            .content_w = cw, .content_h = ch,
            .jitter_x = vp->jitter_x, .jitter_y = vp->jitter_y,
            .mv_scale_x = vp->mv_scale_x * rw, .mv_scale_y = vp->mv_scale_y * rh,
            .pre_exposure = vp->pre_exposure, .reset = vp->reset, .depth_reversed = vp->depth_inverted,
            .auto_exposure = vp->auto_exposure || !vp->tex[TAG_EXPOSURE],
        };
        done = rn_mfx_encode(cmd, vp->mfx, &f);
        if (!done) { static int said; if (said++ < 4) rt_log("[streamline] DLSS evaluate: missing input (color %p output %p depth %p motion %p)\n", f.color, f.output, f.depth, f.motion); }
    }
    pthread_mutex_unlock(&mu);
    RET(done ? SL_OK : SL_INVALID_PARAMETER);
}

// ---- DLSS Super Resolution's feature functions ----
// slDLSSGetOptimalSettings(const DLSSOptions&, DLSSOptimalSettings&)
static void sl_dlss_get_optimal_settings(CPU *c) {
    uint64_t o = A0, s = A1;
    uint32_t mode = rd32(o + 32), w = rd32(o + 36), h = rd32(o + 40);
    float k = mode_ratio(mode);
    uint32_t rw = (uint32_t)(w * k + 0.5f), rh = (uint32_t)(h * k + 0.5f);
    wr32(s + 32, rw); wr32(s + 36, rh); wr32(s + 40, 0);   // optimal size, sharpness (DLSS no longer sharpens)
    wr32(s + 44, rw); wr32(s + 48, rh); wr32(s + 52, rw); wr32(s + 56, rh);   // dynamic resolution range: just that
    SL_LOG("slDLSSGetOptimalSettings mode %u %ux%u -> %ux%u\n", mode, w, h, rw, rh);
    RET(SL_OK);
}
// slDLSSGetState(const ViewportHandle&, DLSSState&)
static void sl_dlss_get_state(CPU *c) { wr64(A1 + 32, 0); RET(SL_OK); }
// slDLSSSetOptions(const ViewportHandle&, const DLSSOptions&)
static void sl_dlss_set_options(CPU *c) {
    uint64_t o = A1;
    pthread_mutex_lock(&mu);
    Viewport *vp = viewport(viewport_id(A0));
    if (vp) {
        uint32_t u = rd32(o + 48);
        vp->mode = rd32(o + 32); vp->out_w = rd32(o + 36); vp->out_h = rd32(o + 40);
        memcpy(&vp->pre_exposure, &u, 4);
        vp->auto_exposure = rd8(o + 84) == BOOL_TRUE;
        SL_LOG("slDLSSSetOptions viewport %u mode %u output %ux%u pre-exposure %.3f auto exposure %d\n", vp->id, vp->mode, vp->out_w, vp->out_h, vp->pre_exposure, vp->auto_exposure);
    }
    pthread_mutex_unlock(&mu);
    RET(SL_OK);
}

// ---- DLSS Frame Generation's feature functions ----
// slDLSSGSetOptions(const ViewportHandle&, const DLSSGOptions&)
static void sl_dlssg_set_options(CPU *c) {
    uint64_t o = A1;
    pthread_mutex_lock(&mu);
    Viewport *vp = viewport(viewport_id(A0));
    if (vp) {
        uint32_t mode = rd32(o + 32), frames = rd32(o + 36), flags = rd32(o + 40);
        bool ui = rd32(o + 24) >= 4 && rd8(o + 112) == BOOL_TRUE;   // enableUserInterfaceRecomposition (version 4 on)
        if (mode != vp->fg_mode || frames != vp->fg_frames || flags != vp->fg_flags || ui != vp->fg_ui)
            rt_log("[streamline] frame generation: mode %u, %u frame(s), flags %x, UI %s\n", mode, frames, flags, ui ? "apart" : "in the frame");
        vp->fg_mode = mode; vp->fg_frames = frames; vp->fg_flags = flags; vp->fg_ui = ui;
    }
    pthread_mutex_unlock(&mu);
    RET(SL_OK);
}
// slDLSSGGetState(const ViewportHandle&, DLSSGState&, const DLSSGOptions*): working, one generated frame per real
// one, no fence for the game to wait on (the inputs are copied before the game can write them again)
static void sl_dlssg_get_state(CPU *c) {
    uint64_t st = A1;
    pthread_mutex_lock(&mu);
    Viewport *vp = viewport(viewport_id(A0));
    uint32_t presented = vp ? vp->presented : 0;
    if (vp) vp->presented = 0;
    pthread_mutex_unlock(&mu);
    uint32_t version = rd32(st + 24);
    wr64(st + 32, 0); wr32(st + 40, 0); wr32(st + 44, 64); wr32(st + 48, presented);   // VRAM, status, smallest size
    if (version >= 2) {
        wr32(st + 52, 1);                    // numFramesToGenerateMax
        wr8(st + 56, BOOL_FALSE); wr8(st + 57, BOOL_TRUE);   // (reserved), VSync supported
        wr64(st + 64, 0); wr64(st + 72, 0);  // inputsProcessingCompletionFence and its value
    }
    if (version >= 4) wr8(st + 80, BOOL_FALSE);   // dynamic multi frame generation
    RET(SL_OK);
}

// ---- Reflex's feature functions (there for frame generation, see supported) ----
// slReflexGetState(ReflexState&): {lowLatencyAvailable, latencyReportAvailable, ...} both false
static void sl_reflex_get_state(CPU *c) { wr8(A0 + 32, 0); wr8(A0 + 33, 0); RET(SL_OK); }
static void sl_reflex_set_options(CPU *c) {   // slReflexSetOptions(const ReflexOptions&)
    static uint32_t last = ~0u; uint32_t mode = rd32(A0 + 32);
    if (mode != last) { last = mode; SL_LOG("slReflexSetOptions mode %u (nothing to do)\n", mode); }
    RET(SL_OK);
}
static void sl_reflex_sleep(CPU *c) { RET(SL_OK); }   // slReflexSleep(const FrameToken&)

// slGetFeatureFunction(Feature, const char* name, void*& function)
static void sl_get_feature_function(CPU *c) {
    static const struct { const char *name; gfn fn; } dlss[] = {
        {"slDLSSGetOptimalSettings", sl_dlss_get_optimal_settings}, {"slDLSSGetState", sl_dlss_get_state},
        {"slDLSSSetOptions", sl_dlss_set_options},
    };
    static const struct { const char *name; gfn fn; } dlssg[] = {
        {"slDLSSGSetOptions", sl_dlssg_set_options}, {"slDLSSGGetState", sl_dlssg_get_state},
    };
    static const struct { const char *name; gfn fn; } reflex[] = {
        {"slReflexGetState", sl_reflex_get_state}, {"slReflexSetOptions", sl_reflex_set_options}, {"slReflexSleep", sl_reflex_sleep},
    };
    const char *name = PTR(A1);
    if ((uint32_t)A0 == FEATURE_REFLEX && supported(FEATURE_REFLEX))
        for (size_t i = 0; i < sizeof reflex / sizeof *reflex; i++)
            if (!strcmp(name, reflex[i].name)) { SL_LOG("slGetFeatureFunction %s\n", name); wr64(A2, rt_host_fn(reflex[i].fn, reflex[i].name)); RET(SL_OK); return; }
    if ((uint32_t)A0 == FEATURE_DLSS_G && supported(FEATURE_DLSS_G))
        for (size_t i = 0; i < sizeof dlssg / sizeof *dlssg; i++)
            if (!strcmp(name, dlssg[i].name)) { SL_LOG("slGetFeatureFunction %s\n", name); wr64(A2, rt_host_fn(dlssg[i].fn, dlssg[i].name)); RET(SL_OK); return; }
    if ((uint32_t)A0 == FEATURE_DLSS && supported(FEATURE_DLSS))
        for (size_t i = 0; i < sizeof dlss / sizeof *dlss; i++)
            if (!strcmp(name, dlss[i].name)) { SL_LOG("slGetFeatureFunction %s\n", name); wr64(A2, rt_host_fn(dlss[i].fn, dlss[i].name)); RET(SL_OK); return; }
    SL_LOG("slGetFeatureFunction %u %s: not available\n", (uint32_t)A0, name);
    wr64(A2, 0);
    RET(SL_FEATURE_MISSING);
}

// ---- frame generation at present (rn_swap.m) ----
// The generated frame between the last present's and this one (id<MTLTexture>, encoded into cb), or NULL when frame
// generation is off or this frame's inputs are missing. backbuffer: this frame with its UI, the generated frame's
// size and format.
void *rn_sl_frame_gen(void *cb, void *backbuffer) {
    static double last;
    double now = CFAbsoluteTimeGetCurrent(), dt = last ? now - last : 0;
    last = now;
    void *out = NULL;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < 4; i++) {
        Viewport *vp = &viewports[i];
        if (!vp->used || vp->fg_mode == 0) continue;
        vp->presented += 2;
        id<MTLTexture> bb = (__bridge id<MTLTexture>)backbuffer, hudless = (__bridge id<MTLTexture>)vp->tex[TAG_HUDLESS];
        void *ui = vp->fg_ui ? vp->tex[TAG_UI] : NULL;
        if (!hudless || !vp->tex[TAG_DEPTH] || !vp->tex[TAG_MOTION] || !bb || hudless.width != bb.width || hudless.height != bb.height) {
            static int said; if (said++ < 4) rt_log("[streamline] frame generation: missing input (without UI %p, depth %p, motion %p, frame %p)\n",
                vp->tex[TAG_HUDLESS], vp->tex[TAG_DEPTH], vp->tex[TAG_MOTION], backbuffer);
            break;
        }
        if (!vp->gen) vp->gen = rn_mfx_gen_new();
        id<MTLTexture> depth = (__bridge id<MTLTexture>)vp->tex[TAG_DEPTH];
        uint32_t cw = vp->extent_w[TAG_DEPTH], ch = vp->extent_h[TAG_DEPTH];
        float rw = cw ? cw : depth.width, rh = ch ? ch : depth.height;
        RnMfxGenFrame f = {
            .color = vp->tex[TAG_HUDLESS], .ui = ui ? ui : backbuffer, .ui_composited = !ui,
            .depth = vp->tex[TAG_DEPTH], .motion = vp->tex[TAG_MOTION], .content_w = cw, .content_h = ch,
            .jitter_x = vp->jitter_x, .jitter_y = vp->jitter_y,
            .mv_scale_x = vp->mv_scale_x * rw, .mv_scale_y = vp->mv_scale_y * rh,
            .near_plane = vp->near_plane, .far_plane = vp->far_plane, .fov_degrees = vp->fov > 3.2f ? vp->fov : vp->fov * 57.29578f,   // (Streamline asks for radians; this game passes degrees)
            .aspect = vp->aspect > 0 ? vp->aspect : (float)bb.width / bb.height, .delta_time = (float)dt,
            .reset = vp->reset || dt > 0.25, .depth_reversed = vp->depth_inverted,
        };
        out = rn_mfx_gen_encode(cb, vp->gen, &f, backbuffer);
        break;
    }
    pthread_mutex_unlock(&mu);
    return out;
}

// RT_SL_LOG=1: what the game decides frame generation from, each time it changes (patches.txt, F_140c9f800): the
// upscaler in use (2: DLSS), r_streamlineDLSSGMode, r_streamlineLoadDLSS_FG, the loaded and supported feature bits
void rn_sl_fg_probe(uint64_t wanted, uint64_t loaded) {
    if (!logging()) return;
    uint64_t gm = rd64(0x149a1d3c0ull), ld = rd64(0x149a1cf40ull);
    uint32_t v[7] = {(uint32_t)wanted, (uint32_t)loaded, rd32(0x144a86e7cull), gm ? rd32(gm + 8) : 99, ld ? rd32(ld + 8) : 99,
                     rd16(0x149a1cd98ull), rd16(0x149a1cd9cull)};
    static uint32_t last[7]; static bool seen;
    if (seen && !memcmp(v, last, sizeof v)) return;
    seen = true; memcpy(last, v, sizeof v);
    SL_LOG("frame generation wanted %u (loaded %u): upscaler %u, r_streamlineDLSSGMode %u, r_streamlineLoadDLSS_FG %u, loaded %x, supported %x\n",
           v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
}

// ---- the loader's patches (patches.txt, F_140c9b8a0) ----
void I_vulkan_1_dll_vkGetDeviceProcAddr(CPU *c);
void I_vulkan_1_dll_vkGetInstanceProcAddr(CPU *c);
// Streamline stays on for a GPU that is not NVIDIA's while DLSS runs on MetalFX (patches.txt, F_140c333a0)
int rn_sl_active(void) { return supported(FEATURE_DLSS); }
#define MODULE 0x5100000000ull   // the interposer's module handle: an address nothing is mapped at
uint64_t rn_sl_module(void) { return MODULE; }
// GetProcAddress(the interposer, name)
uint64_t rn_sl_proc(uint64_t module, uint64_t name_addr) {
    const char *name = PTR(name_addr);
    static const struct { const char *name; gfn fn; } core[] = {
        {"slInit", sl_init}, {"slShutdown", sl_shutdown}, {"slIsFeatureSupported", sl_is_feature_supported},
        {"slIsFeatureLoaded", sl_is_feature_loaded}, {"slSetFeatureLoaded", sl_set_feature_loaded},
        {"slGetFeatureRequirements", sl_get_feature_requirements}, {"slGetFeatureVersion", sl_get_feature_version},
        {"slUpgradeInterface", sl_upgrade_interface}, {"slGetNativeInterface", sl_get_native_interface},
        {"slSetVulkanInfo", sl_set_vulkan_info}, {"slGetNewFrameToken", sl_get_new_frame_token},
        {"slSetTag", sl_set_tag}, {"slSetTagForFrame", sl_set_tag_for_frame}, {"slSetConstants", sl_set_constants},
        {"slFreeResources", sl_free_resources}, {"slEvaluateFeature", sl_evaluate_feature},
        {"slGetFeatureFunction", sl_get_feature_function},
    };
    // the interposer's Vulkan entry points: the renderer's own (manual hooking, so nothing is wrapped)
    static const struct { const char *name; gfn fn; } vk[] = {
        {"vkGetDeviceProcAddr", I_vulkan_1_dll_vkGetDeviceProcAddr}, {"vkGetInstanceProcAddr", I_vulkan_1_dll_vkGetInstanceProcAddr},
    };
    if (module != MODULE || !name) return 0;
    for (size_t i = 0; i < sizeof core / sizeof *core; i++)
        if (!strcmp(name, core[i].name)) return rt_host_fn(core[i].fn, core[i].name);
    for (size_t i = 0; i < sizeof vk / sizeof *vk; i++)
        if (!strcmp(name, vk[i].name)) return rt_host_fn(vk[i].fn, vk[i].name);
    rt_log("[streamline] %s: not provided\n", name);
    return 0;
}
