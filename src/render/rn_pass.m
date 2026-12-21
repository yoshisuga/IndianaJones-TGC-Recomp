// id Tech 7's render passes on Metal (RE1 style: the engine's own pass logic).
//
// The engine opens passes lazily (141c35c00, from draws and GL_Clear 141c31fd0): it builds a render pass and a
// framebuffer object for the context's targets (cached by the engine, keyed on its own state), and opens a pass only
// when they differ from the open one (ctx+0x228 / +0x230). Here:
//   - the cache entries get unique ids instead of API objects (patched create sites in 141c36990 / 141c361f0), so the
//     engine's caches and its "same pass?" test keep working unchanged;
//   - opening the pass (patched site in 141c35c00) starts a Metal render encoder from the context's own fields:
//     color views ctx+0x3d0[ctx+0x3c8], depth view ctx+0x3c0 (format ctx+0x384), clears (ctx+0x370[i] with colors at
//     ctx+0x250[i], depth ctx+0x380/0x2d0, stencil ctx+0x381/0x2d4), area ctx+0x3b0/0x3b4;
//   - the pass ends where the engine ends it (pass change, barrier flush 141c37550, new segment, frame end);
//     the barrier itself becomes a memory barrier in the open compute encoder (rn_cmd_barrier, rn_frame.m).
#import <Metal/Metal.h>
#include <pthread.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_engine.h"
#include "rn_mtl.h"
#include "rn_pipeline.h"

enum { CTX_CMD = 0x1e8, CTX_FB_COLORS = 0x3c8, CTX_FB_VIEWS = 0x3d0, CTX_FB_DEPTH = 0x3c0 };

// an id for an engine cache entry (render pass, framebuffer)
uint64_t rn_cache_token(void) {
    static _Atomic uint64_t next = 0x1000;
    return next += 0x10;
}

static id<MTLTexture> view_tex(uint64_t view) {
    RnImageView *v = PTR(view);
    return v ? RN_OBJ(id<MTLTexture>, v->tex) : nil;
}
static bool has_stencil(MTLPixelFormat f) {
    return f == MTLPixelFormatDepth32Float_Stencil8 || f == MTLPixelFormatStencil8 || f == MTLPixelFormatX32_Stencil8;
}

static void pass_pending(RnCmd *cmd, MTLRenderPassDescriptor *rp, uint64_t ctx);
void rn_cmd_end_pass(uint64_t token);   // rn_frame.m

// the engine opens a pass on ctx (141c35c00, at its vkCmdBeginRenderPass site)
void rn_pass_begin(uint64_t ctx) {
    RnCmd *cmd = PTR(rd64(rd64(ctx + CTX_CMD)));
    if (!cmd || !cmd->mtl) return;
    rn_enc_end(cmd);
    @autoreleasepool {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        uint32_t n = MIN(rd32(ctx + CTX_FB_COLORS), 8u), used = 0;
        for (uint32_t i = 0; i < n; i++) {
            id<MTLTexture> t = view_tex(rd64(ctx + CTX_FB_VIEWS + 8ull * i));
            if (!t) continue;
            MTLRenderPassColorAttachmentDescriptor *a = rp.colorAttachments[i];
            a.texture = t;
            if (rd8(ctx + CTX_PASS_CLEAR + i)) {
                const float *cc = PTR(ctx + CTX_CLEAR_COLOR + 16ull * i);
                a.loadAction = MTLLoadActionClear;
                a.clearColor = MTLClearColorMake(cc[0], cc[1], cc[2], cc[3]);
            } else a.loadAction = MTLLoadActionLoad;
            a.storeAction = MTLStoreActionStore;
            used++;
        }
        id<MTLTexture> dt = rd32(ctx + CTX_DEPTH_FORMAT) ? view_tex(rd64(ctx + CTX_FB_DEPTH)) : nil;
        if (dt) {
            rp.depthAttachment.texture = dt;
            rp.depthAttachment.loadAction = rd8(ctx + CTX_PASS_CLEAR_Z) ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.depthAttachment.clearDepth = *(const float *)PTR(ctx + CTX_CLEAR_DEPTH);
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            if (has_stencil(dt.pixelFormat)) {
                rp.stencilAttachment.texture = dt;
                rp.stencilAttachment.loadAction = rd8(ctx + CTX_PASS_CLEAR_S) ? MTLLoadActionClear : MTLLoadActionLoad;
                rp.stencilAttachment.clearStencil = rd8(ctx + CTX_CLEAR_STENCIL);
                rp.stencilAttachment.storeAction = MTLStoreActionStore;
            }
            used++;
        }
        if (!used) {   // no attachments: a pass for its area alone
            rp.renderTargetWidth = MAX(rd32(ctx + CTX_AREA_W), 1u);
            rp.renderTargetHeight = MAX(rd32(ctx + CTX_AREA_H), 1u);
            rp.defaultRasterSampleCount = 1;
        }
        pass_pending(cmd, rp, ctx);
    }
    static _Atomic uint64_t passes;
    if (rn_trace && ++passes % 1000 == 0) RN_LOG("pass: %llu opened\n", passes);
}

// a pass is ready to open: started at the first draw or clear (rn_render_enc), so a pass that ends with neither is
// never encoded and costs no loads and stores of its targets (unless it clears: rn_pass_pending_clears)
static void pass_pending(RnCmd *cmd, MTLRenderPassDescriptor *rp, uint64_t ctx) {
    {
        id<MTLTexture> dt = rp.depthAttachment.texture;
        cmd->pend_rp = RN_RETAIN(rp);
        for (int i = 0; i < 10; i++) {   // (for the dry run's feedback check, rn_draw.m check_sets)
            id<MTLTexture> t = i < 8 ? rp.colorAttachments[i].texture : i == 8 ? dt : rp.stencilAttachment.texture;
            cmd->rt_att[i] = (__bridge void *)(t.parentTexture ?: t);
        }
        cmd->enc_kind = RN_ENC_RENDER;
        cmd->rs.valid = false;
        id<MTLTexture> t0 = rp.colorAttachments[0].texture ?: dt;
        cmd->rt_w = t0 ? (uint32_t)t0.width : rp.renderTargetWidth;
        cmd->rt_h = t0 ? (uint32_t)t0.height : rp.renderTargetHeight;
        for (int i = 0; i < 8; i++) cmd->rt_color[i] = (uint32_t)rp.colorAttachments[i].texture.pixelFormat;
        cmd->rt_depth = (uint32_t)rp.depthAttachment.texture.pixelFormat;
        cmd->rt_stencil = (uint32_t)rp.stencilAttachment.texture.pixelFormat;
        cmd->rt_samples = t0 ? (uint32_t)t0.sampleCount : 1;
        cmd->dbg_ctx = ctx; cmd->dbg_draws = cmd->dbg_skipped = 0; cmd->dbg_clear = 0;
        cmd->dbg_depth = (__bridge void *)dt;
        for (int i = 0; i < 8; i++) {
            cmd->dbg_tex[i] = (__bridge void *)rp.colorAttachments[i].texture;
            if (rp.colorAttachments[i].loadAction == MTLLoadActionClear) cmd->dbg_clear |= 1 << i;
        }
    }
}

// ---------------- id Tech 8: dynamic rendering ----------------
// The engine begins rendering at its vkCmdBeginRendering site (F_140b74340, reached from every draw body when the
// context's targets changed) with a VkRenderingInfo it built from its own state, and ends it at its EndRendering sites.
static MTLLoadAction load_op(VkAttachmentLoadOp op) {
    return op == VK_ATTACHMENT_LOAD_OP_CLEAR ? MTLLoadActionClear : op == VK_ATTACHMENT_LOAD_OP_LOAD ? MTLLoadActionLoad : MTLLoadActionDontCare;
}
static MTLStoreAction store_op(VkAttachmentStoreOp op, bool resolve) {
    if (resolve) return op == VK_ATTACHMENT_STORE_OP_STORE ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionMultisampleResolve;
    return op == VK_ATTACHMENT_STORE_OP_DONT_CARE ? MTLStoreActionDontCare : MTLStoreActionStore;
}
void rn_begin_rendering(uint64_t token, uint64_t info) {
    RnCmd *cmd = PTR(token);
    const VkRenderingInfo *ri = PTR(info);
    if (!cmd || !cmd->mtl || !ri) return;
    rn_enc_end(cmd);
    @autoreleasepool {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        uint32_t used = 0;
        for (uint32_t i = 0; i < ri->colorAttachmentCount && i < 8; i++) {
            const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[i];
            id<MTLTexture> t = view_tex((uint64_t)(uintptr_t)a->imageView);
            if (!t) continue;
            MTLRenderPassColorAttachmentDescriptor *c = rp.colorAttachments[i];
            c.texture = t;
            c.loadAction = load_op(a->loadOp);
            const VkClearColorValue *cc = &a->clearValue.color;
            c.clearColor = MTLClearColorMake(cc->float32[0], cc->float32[1], cc->float32[2], cc->float32[3]);
            id<MTLTexture> rt = a->resolveMode ? view_tex((uint64_t)(uintptr_t)a->resolveImageView) : nil;
            c.resolveTexture = rt;
            c.storeAction = store_op(a->storeOp, rt != nil);
            used++;
        }
        const VkRenderingAttachmentInfo *da = ri->pDepthAttachment, *sa = ri->pStencilAttachment;
        id<MTLTexture> dt = da ? view_tex((uint64_t)(uintptr_t)da->imageView) : nil;
        id<MTLTexture> st = sa ? view_tex((uint64_t)(uintptr_t)sa->imageView) : nil;
        if (dt) {
            rp.depthAttachment.texture = dt;
            rp.depthAttachment.loadAction = load_op(da->loadOp);
            rp.depthAttachment.clearDepth = da->clearValue.depthStencil.depth;
            rp.depthAttachment.storeAction = store_op(da->storeOp, false);
            used++;
        }
        if (st && has_stencil(st.pixelFormat)) {
            rp.stencilAttachment.texture = st;
            rp.stencilAttachment.loadAction = load_op(sa->loadOp);
            rp.stencilAttachment.clearStencil = sa->clearValue.depthStencil.stencil;
            rp.stencilAttachment.storeAction = store_op(sa->storeOp, false);
            if (!dt) used++;
        }
        if (!used || ri->renderArea.extent.width) {
            rp.renderTargetWidth = MAX(ri->renderArea.offset.x + ri->renderArea.extent.width, 1u);
            rp.renderTargetHeight = MAX(ri->renderArea.offset.y + ri->renderArea.extent.height, 1u);
        }
        if (!used) rp.defaultRasterSampleCount = 1;
        if (ri->layerCount > 1) rp.renderTargetArrayLength = ri->layerCount;
        pass_pending(cmd, rp, 0);
    }
}
void rn_end_rendering(uint64_t token) { rn_cmd_end_pass(token); }

void *rn_render_enc(RnCmd *cmd) {
    if (cmd->enc || !cmd->pend_rp || cmd->enc_kind != RN_ENC_RENDER) return cmd->enc_kind == RN_ENC_RENDER ? cmd->enc : NULL;
    @autoreleasepool {
        { extern void rn_ind_guard(RnCmd *); rn_ind_guard(cmd); }   // (GPU-written indirect draw records, before the pass reads them)
        { extern void rn_ind_pass(RnCmd *); rn_ind_pass(cmd); }     // (a pass with indirect count draws: a command buffer of its own)
        MTLRenderPassDescriptor *rp = (__bridge_transfer MTLRenderPassDescriptor *)cmd->pend_rp; cmd->pend_rp = NULL;
        rn_prof_render((__bridge void *)rp, cmd);
        { extern void rn_dbg_pass_traffic(void *); rn_dbg_pass_traffic((__bridge void *)rp); }
        void *e = rn_cb_encoder(cmd->mtl, RN_ENC_RENDER, rp, cmd->at);
        if (!e) { static int said; if (said++ < 8) RN_LOG("pass: no encoder\n"); cmd->enc_kind = RN_ENC_NONE; return NULL; }
        cmd->enc = e;
        rn_prof_begin(cmd, e, RN_ENC_RENDER);
        cmd->rs.valid = false;
        rn_order_begin_beside(cmd, cmd->enc, RN_ENC_RENDER);
    }
    return cmd->enc;
}
// a deferred pass that ends: encoded only if it clears something (the clear is its whole effect)
bool rn_pass_pending_clears(RnCmd *cmd) {
    MTLRenderPassDescriptor *rp = RN_OBJ(MTLRenderPassDescriptor *, cmd->pend_rp);
    for (int i = 0; i < 8; i++) if (rp.colorAttachments[i].texture && rp.colorAttachments[i].loadAction == MTLLoadActionClear) return true;
    return (rp.depthAttachment.texture && rp.depthAttachment.loadAction == MTLLoadActionClear) ||
           (rp.stencilAttachment.texture && rp.stencilAttachment.loadAction == MTLLoadActionClear);
}

// ---------------- clearing a depth rectangle inside the open pass ----------------
// 141c32140 (rdi = ctx, rbx = rect x0 y0 x1 y1, depth in [rsp+0x60]) clears part of the depth target with the pass
// open: a triangle covering the rectangle (viewport + scissor) at that depth, depth test always, no color writes.
static const char *clear_src =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "struct V { float4 p [[position]]; };\n"
    "vertex V clear_vs(uint i [[vertex_id]], constant float &z [[buffer(0)]]) {\n"
    "  float2 uv = float2((i << 1) & 2, i & 2); V o; o.p = float4(uv * 2 - 1, z, 1); return o; }\n";
typedef struct { uint32_t color[8], depth, stencil, samples; void *ps; } ClearPipe;
static id<MTLDepthStencilState> clear_dss;
static id<MTLRenderPipelineState> clear_pipeline(RnCmd *cmd) {
    static ClearPipe cache[32]; static int n; static id<MTLFunction> vs;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    id<MTLDevice> dev = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    if (!vs) {
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(clear_src) options:nil error:&err];
        if (!lib) RN_LOG("clear: %s\n", err.localizedDescription.UTF8String);
        vs = [lib newFunctionWithName:@"clear_vs"];
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionAlways; dd.depthWriteEnabled = YES;
        clear_dss = [dev newDepthStencilStateWithDescriptor:dd];
    }
    id<MTLRenderPipelineState> ps = nil;
    for (int i = 0; i < n && !ps; i++)
        if (!memcmp(cache[i].color, cmd->rt_color, sizeof cmd->rt_color) && cache[i].depth == cmd->rt_depth &&
            cache[i].stencil == cmd->rt_stencil && cache[i].samples == cmd->rt_samples) ps = RN_OBJ(id<MTLRenderPipelineState>, cache[i].ps);
    if (!ps && vs) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = vs;
        for (int i = 0; i < 8; i++) { d.colorAttachments[i].pixelFormat = cmd->rt_color[i]; d.colorAttachments[i].writeMask = MTLColorWriteMaskNone; }
        d.depthAttachmentPixelFormat = cmd->rt_depth; d.stencilAttachmentPixelFormat = cmd->rt_stencil;
        d.rasterSampleCount = MAX(cmd->rt_samples, 1u);
        NSError *err = nil;
        ps = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!ps) RN_LOG("clear: %s\n", err.localizedDescription.UTF8String);
        else if (n < 32) {
            ClearPipe *c = &cache[n++];
            memcpy(c->color, cmd->rt_color, sizeof c->color); c->depth = cmd->rt_depth; c->stencil = cmd->rt_stencil;
            c->samples = cmd->rt_samples; c->ps = RN_RETAIN(ps);
        }
    }
    pthread_mutex_unlock(&mu);
    return ps;
}
void rn_clear_depth_rect(uint64_t ctx, uint64_t rect, uint32_t depth_bits) {
    RnCmd *cmd = PTR(rd64(rd64(ctx + CTX_CMD)));
    if (!cmd || cmd->enc_kind != RN_ENC_RENDER || !cmd->rt_depth) return;
    int32_t x0 = MAX((int32_t)rd32(rect), 0), y0 = MAX((int32_t)rd32(rect + 4), 0);
    int32_t x1 = MIN((int32_t)rd32(rect + 8), (int32_t)cmd->rt_w), y1 = MIN((int32_t)rd32(rect + 12), (int32_t)cmd->rt_h);
    if (x1 <= x0 || y1 <= y0) return;
    @autoreleasepool {
        id<MTLRenderPipelineState> ps = clear_pipeline(cmd);
        if (!ps) return;
        id<MTLRenderCommandEncoder> e = RN_OBJ(id<MTLRenderCommandEncoder>, rn_render_enc(cmd));
        if (!e) return;
        float z; memcpy(&z, &depth_bits, 4);
        cmd->rs.valid = false;   // the draws' cached state no longer holds
        [e setRenderPipelineState:ps];
        [e setDepthStencilState:clear_dss];
        [e setCullMode:MTLCullModeNone];
        [e setDepthBias:0 slopeScale:0 clamp:0];
        [e setViewport:(MTLViewport){x0, y0, x1 - x0, y1 - y0, 0, 1}];
        [e setScissorRect:(MTLScissorRect){(NSUInteger)x0, (NSUInteger)y0, (NSUInteger)(x1 - x0), (NSUInteger)(y1 - y0)}];
        rn_bind_bytes((__bridge void *)e, cmd->at, RN_VERT, &z, 4, 0);
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
}
