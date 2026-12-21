// Indy's MOTOR (id Tech 7) records graphics through ordinary Vulkan commands: binds, dynamic state and draws on a
// command buffer. rn_vk_indy.m keeps that state per command buffer (RnCmd.vk) and rn_draw.m issues a draw from it
// (rn_vk_draw_indexed), through the same draw() id Tech 8's draw bodies use.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "rn_objects.h"
#include "rn_pipeline.h"

typedef struct RnVkState {
    RnPipeline *graphics;                 // vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_GRAPHICS
    RnPipeline *compute;                  // VK_PIPELINE_BIND_POINT_COMPUTE
    uint64_t graphics_sets[RN_SETS];      // vkCmdBindDescriptorSets: RnSet tokens, by set number
    uint64_t compute_sets[RN_SETS];
    RnBuffer *vb[16];                     // vkCmdBindVertexBuffers, by binding
    uint64_t vb_offset[16];
    RnBuffer *ib;                         // vkCmdBindIndexBuffer
    uint64_t ib_offset;
    bool index32;
    int32_t viewport[4];                  // vkCmdSetViewport: x y w h (whole pixels, as id Tech 8's)
    int32_t scissor[4];                   // vkCmdSetScissor: x y w h
    uint32_t stencil_reference, stencil_compare_mask, stencil_write_mask;
    bool depth_bias;                      // vkCmdSetDepthBias with a non-zero bias
    float depth_bias_constant, depth_bias_slope;
    uint32_t push[64];                    // vkCmdPushConstants: 256 bytes, as many as Vulkan promises
    uint32_t push_dwords;                 // the highest dword pushed, + 1
    bool dyn_raster; int cull; bool ccw;  // vkCmdSetCullModeEXT / vkCmdSetFrontFaceEXT seen (MTLCullMode, winding)
} RnVkState;

// the command buffer's state (made on first use, kept with the command buffer)
RnVkState *rn_vk_state(RnCmd *cmd);
// vkCmdDrawIndexed from that state (rn_draw.m)
void rn_vk_draw_indexed(RnCmd *cmd, RnVkState *vk, uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                        int32_t vertex_offset, uint32_t first_instance);
// vkCmdDispatch (ind NULL) / vkCmdDispatchIndirect from that state (rn_draw.m)
void rn_vk_dispatch(RnCmd *cmd, RnVkState *vk, RnBuffer *ind, uint64_t ind_off, uint32_t gx, uint32_t gy, uint32_t gz);
// vkCmdDrawIndexedIndirect (cnt NULL) / vkCmdDrawIndexedIndirectCount from that state (rn_draw.m)
void rn_vk_draw_indexed_indirect(RnCmd *cmd, RnVkState *vk, RnBuffer *args, uint64_t off, RnBuffer *cnt, uint64_t cnt_off,
                                 uint32_t n, uint32_t stride);
