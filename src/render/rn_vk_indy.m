// Indy's MOTOR (id Tech 7) reaches command buffers, submission, the swap chain and render passes through vulkan-1.dll
// itself, where DOOM The Dark Ages' renderer patches id Tech 8's call sites (patches.txt there). So the same functions
// are answered here at the Vulkan entry points:
//
//   vkBeginCommandBuffer / vkEndCommandBuffer   rn_cmd_open / rn_cmd_close (rn_frame.m)
//   vkQueueSubmit                               rn_engine_submit (rn_frame.m)
//   vkAcquireNextImageKHR / vkQueuePresentKHR   rn_swapchain_acquire / rn_swapchain_present (rn_swap.m)
//
// id Tech 8 renders with dynamic rendering (VkRenderingInfo, rn_begin_rendering in rn_pass.m). MOTOR still uses render
// pass objects: a VkRenderPass keeps its attachments' formats and load / store ops, a VkFramebuffer its image views
// (or none, when it is imageless: the views then come with vkCmdBeginRenderPass), and vkCmdBeginRenderPass turns the
// two into the VkRenderingInfo rn_begin_rendering takes. Only the first subpass is drawn: vkCmdNextSubpass logs.
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/param.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_pipeline.h"
#include "rn_vk_indy.h"

uint64_t rn_engine_submit(uint32_t count, uint64_t submits, uint64_t fence);
uint64_t rn_swapchain_acquire(uint64_t swapchain, uint64_t semaphore, uint64_t fence, uint64_t index);
uint64_t rn_swapchain_present(uint64_t queue, uint64_t info);
void rn_cmd_open(uint64_t token);
void rn_cmd_close(uint64_t token);
void rn_begin_rendering(uint64_t token, uint64_t info);
void rn_end_rendering(uint64_t token);

// ---------------- command buffers, submission, swap chain ----------------

// vkBeginCommandBuffer(commandBuffer, beginInfo)
void I_vulkan_1_dll_vkBeginCommandBuffer(CPU *c) {
    rn_cmd_open(A0);
    RnCmd *cmd = PTR(A0);
    if (cmd && cmd->vk) memset(cmd->vk, 0, sizeof(RnVkState));   // a recording starts with no state bound
    RET(VK_SUCCESS);
}
// vkEndCommandBuffer(commandBuffer)
void I_vulkan_1_dll_vkEndCommandBuffer(CPU *c) { rn_cmd_close(A0); RET(VK_SUCCESS); }
// vkQueueSubmit(queue, submitCount, pSubmits, fence)
void I_vulkan_1_dll_vkQueueSubmit(CPU *c) { RET(rn_engine_submit((uint32_t)A1, A2, A3)); }
// vkAcquireNextImageKHR(device, swapchain, timeout, semaphore, fence, pImageIndex)
void I_vulkan_1_dll_vkAcquireNextImageKHR(CPU *c) { RET(rn_swapchain_acquire(A1, A3, AN(4), AN(5))); }
// vkQueuePresentKHR(queue, pPresentInfo)
void I_vulkan_1_dll_vkQueuePresentKHR(CPU *c) {
    extern void rn_frame_at_present(void);
    rn_frame_at_present();   // (the frame's submits are over: rn_frame.m counts it)
    RET(rn_swapchain_present(A0, A1));
}
// vkResetCommandPool(device, commandPool, flags): rn_cmd_open starts each command buffer afresh
void I_vulkan_1_dll_vkResetCommandPool(CPU *c) { RET(VK_SUCCESS); }

// ---------------- render passes and framebuffers ----------------

enum { RP_MAX_ATTACHMENTS = 9 };   // 8 colour and a depth / stencil
typedef struct RnAttachment {
    VkFormat format;
    VkAttachmentLoadOp load, stencil_load;
    VkAttachmentStoreOp store, stencil_store;
} RnAttachment;
typedef struct RnRenderPass {
    // first, so that a pipeline's renderPass reads as the target formats (rn_pipeline.m, graphics())
    RnPassInfo targets;
    uint32_t attachment_count;
    RnAttachment attachments[RP_MAX_ATTACHMENTS];
    // the first subpass: which attachments it draws to (VK_ATTACHMENT_UNUSED where none)
    uint32_t color_count;
    uint32_t color[8], resolve[8];
    uint32_t depth;
} RnRenderPass;
typedef struct RnFramebuffer {
    uint32_t width, height, layers;
    uint32_t view_count;            // 0: imageless (the views come with vkCmdBeginRenderPass)
    uint64_t views[RP_MAX_ATTACHMENTS];
} RnFramebuffer;

static uint32_t ref_index(const VkAttachmentReference *r) { return r ? r->attachment : VK_ATTACHMENT_UNUSED; }

// vkCreateRenderPass(device, pCreateInfo, pAllocator, pRenderPass)
void I_vulkan_1_dll_vkCreateRenderPass(CPU *c) {
    const VkRenderPassCreateInfo *ci = PTR(A1);
    RnRenderPass *rp = calloc(1, sizeof *rp);
    rp->attachment_count = MIN(ci->attachmentCount, (uint32_t)RP_MAX_ATTACHMENTS);
    for (uint32_t i = 0; i < rp->attachment_count; i++) {
        const VkAttachmentDescription *a = &ci->pAttachments[i];
        rp->attachments[i] = (RnAttachment){ a->format, a->loadOp, a->stencilLoadOp, a->storeOp, a->stencilStoreOp };
    }
    rp->depth = VK_ATTACHMENT_UNUSED;
    if (ci->subpassCount) {
        const VkSubpassDescription *s = &ci->pSubpasses[0];
        rp->color_count = MIN(s->colorAttachmentCount, 8u);
        for (uint32_t i = 0; i < rp->color_count; i++) {
            rp->color[i] = ref_index(&s->pColorAttachments[i]);
            rp->resolve[i] = s->pResolveAttachments ? ref_index(&s->pResolveAttachments[i]) : VK_ATTACHMENT_UNUSED;
        }
        rp->depth = ref_index(s->pDepthStencilAttachment);
        rp->targets.ncolor = rp->color_count;
        for (uint32_t i = 0; i < rp->color_count; i++)
            rp->targets.color[i] = rp->color[i] < rp->attachment_count ? rn_mtl_format(rp->attachments[rp->color[i]].format) : 0;
        if (rp->depth < rp->attachment_count) rp->targets.depth = rn_mtl_format(rp->attachments[rp->depth].format);
    }
    if (ci->subpassCount > 1) RN_LOG("vkCreateRenderPass: %u subpasses; only the first is drawn\n", ci->subpassCount);
    *(uint64_t *)PTR(A3) = RN_TOKEN(rp);
    RET(VK_SUCCESS);
}
// vkDestroyRenderPass(device, renderPass, pAllocator)
void I_vulkan_1_dll_vkDestroyRenderPass(CPU *c) { free(PTR(A1)); }

// vkCreateFramebuffer(device, pCreateInfo, pAllocator, pFramebuffer)
void I_vulkan_1_dll_vkCreateFramebuffer(CPU *c) {
    const VkFramebufferCreateInfo *ci = PTR(A1);
    RnFramebuffer *fb = calloc(1, sizeof *fb);
    fb->width = ci->width;
    fb->height = ci->height;
    fb->layers = ci->layers;
    if (!(ci->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT)) {
        fb->view_count = MIN(ci->attachmentCount, (uint32_t)RP_MAX_ATTACHMENTS);
        for (uint32_t i = 0; i < fb->view_count; i++) fb->views[i] = (uint64_t)(uintptr_t)ci->pAttachments[i];
    }
    *(uint64_t *)PTR(A3) = RN_TOKEN(fb);
    RET(VK_SUCCESS);
}
// vkDestroyFramebuffer(device, framebuffer, pAllocator)
void I_vulkan_1_dll_vkDestroyFramebuffer(CPU *c) { free(PTR(A1)); }

// the views of an imageless framebuffer: VkRenderPassAttachmentBeginInfo in the begin info's chain
static const VkImageView *begin_views(const VkRenderPassBeginInfo *bi) {
    for (const VkBaseInStructure *s = bi->pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO)
            return ((const VkRenderPassAttachmentBeginInfo *)s)->pAttachments;
    return NULL;
}

// vkCmdBeginRenderPass(commandBuffer, pRenderPassBegin, contents)
void I_vulkan_1_dll_vkCmdBeginRenderPass(CPU *c) {
    const VkRenderPassBeginInfo *bi = PTR(A1);
    const RnRenderPass *rp = PTR((uint64_t)(uintptr_t)bi->renderPass);
    const RnFramebuffer *fb = PTR((uint64_t)(uintptr_t)bi->framebuffer);
    if (!rp || !fb) return;
    const VkImageView *imageless = fb->view_count ? NULL : begin_views(bi);
    uint64_t views[RP_MAX_ATTACHMENTS] = {0};
    for (uint32_t i = 0; i < rp->attachment_count; i++)
        views[i] = imageless ? (uint64_t)(uintptr_t)imageless[i] : i < fb->view_count ? fb->views[i] : 0;

    VkRenderingAttachmentInfo color[8] = {0}, depth = {0}, stencil = {0};
    for (uint32_t i = 0; i < rp->color_count; i++) {
        uint32_t a = rp->color[i];
        color[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        if (a == VK_ATTACHMENT_UNUSED || a >= rp->attachment_count) continue;
        color[i].imageView = (VkImageView)(uintptr_t)views[a];
        color[i].loadOp = rp->attachments[a].load;
        color[i].storeOp = rp->attachments[a].store;
        if (a < bi->clearValueCount) color[i].clearValue = bi->pClearValues[a];
        uint32_t r = rp->resolve[i];
        if (r != VK_ATTACHMENT_UNUSED && r < rp->attachment_count) {
            color[i].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            color[i].resolveImageView = (VkImageView)(uintptr_t)views[r];
        }
    }
    uint32_t d = rp->depth;
    bool has_depth = d != VK_ATTACHMENT_UNUSED && d < rp->attachment_count;
    if (has_depth) {
        VkClearValue clear = d < bi->clearValueCount ? bi->pClearValues[d] : (VkClearValue){0};
        depth = (VkRenderingAttachmentInfo){ .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = (VkImageView)(uintptr_t)views[d], .loadOp = rp->attachments[d].load,
            .storeOp = rp->attachments[d].store, .clearValue = clear };
        stencil = depth;   // rn_begin_rendering uses it only when the texture has a stencil
        stencil.loadOp = rp->attachments[d].stencil_load;
        stencil.storeOp = rp->attachments[d].stencil_store;
    }
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = bi->renderArea,
        .layerCount = fb->layers ? fb->layers : 1,
        .colorAttachmentCount = rp->color_count,
        .pColorAttachments = color,
        .pDepthAttachment = has_depth ? &depth : NULL,
        .pStencilAttachment = has_depth ? &stencil : NULL,
    };
    rn_begin_rendering(A0, (uint64_t)(uintptr_t)&ri);
}
// vkCmdEndRenderPass(commandBuffer)
void I_vulkan_1_dll_vkCmdEndRenderPass(CPU *c) { rn_end_rendering(A0); }

// ---------------- shaders, pipelines, uploads ----------------
void rn_shader_module(const void *code, size_t size, uint64_t out);   // rn_shader.m
void rn_pipeline_create(uint32_t count, uint64_t infos, uint64_t out);
void rn_compute_create_n(uint32_t count, uint64_t infos, uint64_t out);
void rn_copy_buffer_to_image(uint64_t cmdh, uint64_t buf, uint64_t img, uint32_t count, uint64_t regions);

// vkCreateShaderModule(device, pCreateInfo, pAllocator, pShaderModule): the SPIR-V, kept for Metal (rn_shader.m)
void I_vulkan_1_dll_vkCreateShaderModule(CPU *c) {
    const VkShaderModuleCreateInfo *ci = PTR(A1);
    rn_shader_module(ci->pCode, ci->codeSize, A3);
    RET(VK_SUCCESS);
}
// vkCreatePipelineCache(device, pCreateInfo, pAllocator, pPipelineCache): Metal caches compiled pipelines itself
void I_vulkan_1_dll_vkCreatePipelineCache(CPU *c) {
    static uint64_t cache_token = 1;
    *(uint64_t *)PTR(A3) = RN_TOKEN(&cache_token);
    RET(VK_SUCCESS);
}
// vkCreateGraphicsPipelines(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines)
void I_vulkan_1_dll_vkCreateGraphicsPipelines(CPU *c) { rn_pipeline_create((uint32_t)A2, A3, AN(5)); RET(VK_SUCCESS); }
// vkCreateComputePipelines(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines)
void I_vulkan_1_dll_vkCreateComputePipelines(CPU *c) { rn_compute_create_n((uint32_t)A2, A3, AN(5)); RET(VK_SUCCESS); }
// vkCmdCopyBufferToImage(commandBuffer, srcBuffer, dstImage, dstImageLayout, regionCount, pRegions)
void I_vulkan_1_dll_vkCmdCopyBufferToImage(CPU *c) { rn_copy_buffer_to_image(A0, A1, A2, (uint32_t)AN(4), AN(5)); }
// vkFlushMappedMemoryRanges(device, memoryRangeCount, pMemoryRanges): unified memory, always coherent
void I_vulkan_1_dll_vkFlushMappedMemoryRanges(CPU *c) { RET(VK_SUCCESS); }

// ---------------- graphics state ----------------
// MOTOR binds and sets state with ordinary Vulkan commands; they are kept per command buffer and read at the draw
// (rn_vk_draw_indexed in rn_draw.m). The pipeline and descriptor set binds are in rn_rt.m, with the ray tracing ones.
RnVkState *rn_vk_state(RnCmd *cmd) {
    if (!cmd->vk) cmd->vk = calloc(1, sizeof(RnVkState));
    return cmd->vk;
}
static RnVkState *state_of(CPU *c) { RnCmd *cmd = PTR(A0); return cmd ? rn_vk_state(cmd) : NULL; }

// vkCmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets)
void I_vulkan_1_dll_vkCmdBindVertexBuffers(CPU *c) {
    RnVkState *vk = state_of(c); if (!vk) return;
    uint32_t first = (uint32_t)A1, n = (uint32_t)A2;
    const uint64_t *bufs = PTR(A3), *offs = PTR(AN(4));
    for (uint32_t i = 0; i < n && first + i < 16; i++) { vk->vb[first + i] = PTR(bufs[i]); vk->vb_offset[first + i] = offs[i]; }
}
// vkCmdBindIndexBuffer(commandBuffer, buffer, offset, indexType)
void I_vulkan_1_dll_vkCmdBindIndexBuffer(CPU *c) {
    RnVkState *vk = state_of(c); if (!vk) return;
    vk->ib = PTR(A1); vk->ib_offset = A2; vk->index32 = (uint32_t)A3 == VK_INDEX_TYPE_UINT32;
}
// vkCmdSetViewport(commandBuffer, firstViewport, viewportCount, pViewports): viewport 0. draw() takes whole pixels
// and depth 0..1, as id Tech 8 hands them; anything else is logged once.
void I_vulkan_1_dll_vkCmdSetViewport(CPU *c) {
    RnVkState *vk = state_of(c); if (!vk || (uint32_t)A1 != 0 || !(uint32_t)A2) return;
    const VkViewport *v = PTR(A3);
    vk->viewport[0] = (int32_t)v->x; vk->viewport[1] = (int32_t)v->y; vk->viewport[2] = (int32_t)v->width; vk->viewport[3] = (int32_t)v->height;
    static int said;
    if ((v->height < 0 || v->minDepth != 0 || v->maxDepth != 1) && said++ < 4)
        RN_LOG("vk: viewport %g %g %g %g depth %g..%g (draw() takes 0..1 and a positive height)\n", v->x, v->y, v->width, v->height, v->minDepth, v->maxDepth);
}
// vkCmdSetScissor(commandBuffer, firstScissor, scissorCount, pScissors)
void I_vulkan_1_dll_vkCmdSetScissor(CPU *c) {
    RnVkState *vk = state_of(c); if (!vk || (uint32_t)A1 != 0 || !(uint32_t)A2) return;
    const VkRect2D *r = PTR(A3);
    vk->scissor[0] = r->offset.x; vk->scissor[1] = r->offset.y; vk->scissor[2] = (int32_t)r->extent.width; vk->scissor[3] = (int32_t)r->extent.height;
}
// vkCmdSetStencilCompareMask / WriteMask / Reference(commandBuffer, faceMask, value): one value for both faces
void I_vulkan_1_dll_vkCmdSetStencilCompareMask(CPU *c) { RnVkState *vk = state_of(c); if (vk) vk->stencil_compare_mask = (uint32_t)A2; }
void I_vulkan_1_dll_vkCmdSetStencilWriteMask(CPU *c) { RnVkState *vk = state_of(c); if (vk) vk->stencil_write_mask = (uint32_t)A2; }
void I_vulkan_1_dll_vkCmdSetStencilReference(CPU *c) { RnVkState *vk = state_of(c); if (vk) vk->stencil_reference = (uint32_t)A2; }
// vkCmdSetLineWidth: Metal draws 1-pixel lines only
void I_vulkan_1_dll_vkCmdSetLineWidth(CPU *c) { (void)c; }
// vkCmdSetCullModeEXT(commandBuffer, cullMode) / vkCmdSetFrontFaceEXT(commandBuffer, frontFace)
void I_vulkan_1_dll_vkCmdSetCullModeEXT(CPU *c) {
    RnVkState *vk = state_of(c); if (!vk) return;
    uint32_t m = (uint32_t)A1;
    vk->cull = m == VK_CULL_MODE_FRONT_BIT ? MTLCullModeFront : m == VK_CULL_MODE_BACK_BIT ? MTLCullModeBack : MTLCullModeNone;
    vk->dyn_raster = true;
}
void I_vulkan_1_dll_vkCmdSetFrontFaceEXT(CPU *c) {
    RnVkState *vk = state_of(c); if (!vk) return;
    vk->ccw = (uint32_t)A1 == VK_FRONT_FACE_COUNTER_CLOCKWISE;
    vk->dyn_raster = true;
}
// vkCmdPushConstants(commandBuffer, layout, stageFlags, offset, size, pValues)
void I_vulkan_1_dll_vkCmdPushConstants(CPU *c) {
    RnVkState *vk = state_of(c); if (!vk) return;
    uint32_t off = (uint32_t)A3, size = (uint32_t)AN(4);
    if (off + size > sizeof vk->push) { static int said; if (said++ < 4) RN_LOG("vk: push constants %u+%u past 256 bytes\n", off, size); return; }
    memcpy((uint8_t *)vk->push + off, PTR(AN(5)), size);
    vk->push_dwords = MAX(vk->push_dwords, (off + size + 3) / 4);
}
// vkCmdDrawIndexed(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance)
void I_vulkan_1_dll_vkCmdDrawIndexed(CPU *c) {
    RnCmd *cmd = PTR(A0); if (!cmd) return;
    rn_vk_draw_indexed(cmd, rn_vk_state(cmd), (uint32_t)A1, (uint32_t)A2, (uint32_t)A3, (int32_t)AN(4), (uint32_t)AN(5));
}
// vkCmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ)
void I_vulkan_1_dll_vkCmdDispatch(CPU *c) {
    RnCmd *cmd = PTR(A0); if (!cmd) return;
    rn_vk_dispatch(cmd, rn_vk_state(cmd), NULL, 0, (uint32_t)A1, (uint32_t)A2, (uint32_t)A3);
}
// vkCmdDispatchIndirect(commandBuffer, buffer, offset)
void I_vulkan_1_dll_vkCmdDispatchIndirect(CPU *c) {
    RnCmd *cmd = PTR(A0); if (!cmd || !A1) return;
    rn_vk_dispatch(cmd, rn_vk_state(cmd), PTR(A1), A2, 0, 0, 0);
}
// vkCmdDrawIndexedIndirect(commandBuffer, buffer, offset, drawCount, stride)
void I_vulkan_1_dll_vkCmdDrawIndexedIndirect(CPU *c) {
    RnCmd *cmd = PTR(A0); if (!cmd) return;
    rn_vk_draw_indexed_indirect(cmd, rn_vk_state(cmd), PTR(A1), A2, NULL, 0, (uint32_t)A3, (uint32_t)AN(4));
}
// vkCmdDrawIndexedIndirectCount(KHR)(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride)
void I_vulkan_1_dll_vkCmdDrawIndexedIndirectCountKHR(CPU *c) {
    RnCmd *cmd = PTR(A0); if (!cmd) return;
    rn_vk_draw_indexed_indirect(cmd, rn_vk_state(cmd), PTR(A1), A2, PTR(A3), AN(4), (uint32_t)AN(5), (uint32_t)AN(6));
}
void I_vulkan_1_dll_vkCmdDrawIndexedIndirectCount(CPU *c) { I_vulkan_1_dll_vkCmdDrawIndexedIndirectCountKHR(c); }
// vkCmdSetDepthBias(commandBuffer, constantFactor, clamp, slopeFactor): floats, in xmm1..xmm3
void I_vulkan_1_dll_vkCmdSetDepthBias(CPU *c) {
    RnVkState *vk = state_of(c); if (!vk) return;
    float constant = AF(1), slope = AF(3);
    vk->depth_bias_constant = constant; vk->depth_bias_slope = slope;
    vk->depth_bias = constant != 0 || slope != 0;
}

// ---------------- the vegetation LOD lists' counts (patches.txt 140ccb940) ----------------
// n: the four lists' counts as read back from the GPU at p (five words a list, the count second); views: 4096 entries
// of room each. A count over the room is garbage: the lists are taken as empty for the frame, as when nothing was gathered.
void ind_lod_counts(uint64_t p, uint32_t views, uint64_t *n) {
    static _Atomic uint64_t calls, bad; static uint32_t most;
    uint64_t room = (uint64_t)views << 12; bool over = false;
    for (int i = 0; i < 4; i++) { if (n[i] > room) over = true; else if (n[i] > most) most = (uint32_t)n[i]; }
    uint64_t c = ++calls;
    if (c == 1 || c % 3600 == 0) RN_LOG("vegetation lists: %llu read back, %llu with counts over their room (%llu); the most entries in one %u\n",
                                        (unsigned long long)c, (unsigned long long)bad, (unsigned long long)room, most);
    if (!over) return;
    uint64_t b = ++bad;
    if (b <= 20) { const uint32_t *w = (const uint32_t *)p;
        RN_LOG("vegetation lists: t=%.2f counts %lld %lld %lld %lld over their room (%u views): %x %x %x %x %x | %x %x %x %x %x | %x %x %x %x %x | %x %x %x %x %x\n", rn_now() / 1e9,
               (long long)n[0], (long long)n[1], (long long)n[2], (long long)n[3], views, w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15],w[16],w[17],w[18],w[19]); }
    n[0] = n[1] = n[2] = n[3] = 0;
}
// ---------------- a model instance's list, by its object's place in the scene (patches.txt 140894699) ----------------
// view: the frame's view, the scene first; inst: the instance + 0xe0; table: the scene's lists {pointer, count}, as the
// game read it for the whole loop. Returns the count of the instance's list, 0 for an entry that can't be one.
uint32_t ind_instance_list(uint64_t view, uint64_t inst, uint64_t table) {
    static _Atomic uint64_t calls, outside, broken;
    int32_t at = (int32_t)rd32(inst + 0x108); uint64_t scene = rd64(view); int32_t num = (int32_t)rd32(scene + 0x248);
    uint64_t c = ++calls;
    static uint64_t seen;
    if (__atomic_exchange_n(&seen, table, __ATOMIC_RELAXED) != table) {   // a new table: entries that hold a count and no usable pointer are leftovers
        uint32_t used = 0, junk = 0;
        for (int32_t i = 0; i < num; i++) { uint64_t l = rd64(table + 16ull * i); uint32_t k = rd32(table + 16ull * i + 8); used += l || k; junk += k && (l < 0x10000 || l >> 47); }
        RN_LOG("instance lists: table %llx of %d: %u entries not zero, %u of them junk\n", (unsigned long long)table, num, used, junk);
    }
    if (c == 1 || c % 1000000 == 0) RN_LOG("instance lists: %llu read, %llu outside the table (%d), %llu without a pointer\n",
                                           (unsigned long long)c, (unsigned long long)outside, num, (unsigned long long)broken);
    if (at < 0 || at >= num) {
        uint64_t b = ++outside;
        if (b <= 40 || b % 1000 == 0) RN_LOG("instance lists: t=%.2f place %d outside the table (%d), model %llx, instance %llx of %d (%llu so far)\n", rn_now() / 1e9,
                                             at, num, (unsigned long long)rd64(inst + 0xa8), (unsigned long long)(inst - 0xe0), (int)rd32(view + 0x148), (unsigned long long)b);
        return 0;
    }
    uint32_t n = rd32(table + 16ull * (uint32_t)at + 8); uint64_t list = n ? rd64(table + 16ull * (uint32_t)at) : 0;
    if (n && (list < 0x10000 || list >> 47)) {
        uint64_t b = ++broken;
        if (b <= 40) RN_LOG("instance lists: t=%.2f place %d of %d: count %u at %llx; table %llx, now %llx\n", rn_now() / 1e9, at, num, n, (unsigned long long)list,
                            (unsigned long long)table, (unsigned long long)rd64(scene + 0x240));
        return 0;
    }
    return n;
}
// (debugging, patches.txt 140c73b1a) a render model's instance count: the largest so far, and any over 20000
void ind_inst_count(uint32_t n, uint64_t param, uint64_t rsp) {
    static _Atomic uint32_t most; static _Atomic int said; uint32_t was = most;
    if (n > was && n <= 20000 && n > 1000) { most = n; RN_LOG("instances: a model with %u (the most so far), set from %llx\n", n, (unsigned long long)*(uint64_t *)(rsp + 0x48)); }
    if (n <= 20000 || said++ >= 40) return;
    { extern void rn_list_hunt(uint32_t, uint32_t); rn_list_hunt(n, *(const uint32_t *)param); }
    const uint32_t *w = (const uint32_t *)param; char s[400]; int k = 0;
    for (int i = 0; i < 0x30; i++) k += snprintf(s + k, sizeof s - k, "%x ", w[i]);
    RN_LOG("instances: t=%.2f a model with %u, set from %llx: %s\n", rn_now() / 1e9, n, (unsigned long long)*(uint64_t *)(rsp + 0x48), s);
}
