// Metal 4 (rn_mtl.m). The renderer needs a GPU with Metal 4 (rn_device.m refuses one without):
//   command buffers   long-lived buffers over pooled allocators, committed to the MTL4 queue, handlers run from the
//                     commit feedback.
//   encoders          render and compute encoders only: blits and acceleration structure work are on compute encoders.
//   bindings          through argument tables (one per stage) by GPU address; bytes go through the argument ring;
//                     there is no useResource (everything is in the residency set).
// Metal 4 has no hazard tracking: encoders are ordered by the order fence (rn_debug.m) and the engine's barriers become
// memory barriers.
#pragma once
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>

void rn_mtl_init(void);                // vkCreateDevice: makes the Metal 4 queues
void *rn_mtl_queue4_present(void); void rn_cb_commit_present(void *cb);   // the present copies' queue (rn_swap.m)
void *rn_mtl_queue4(void);             // id<MTL4CommandQueue> (Metal 4)
void rn_mtl_residency(void *set);      // a residency set for the Metal 4 queue

// command buffers: retained handles (an RnCB4 wrapping an id<MTL4CommandBuffer>)
void *rn_cb_new(void);
void rn_cb_done(void *cb, void (^h)(double gpu_start, double gpu_end, NSError *err));   // when it has run, in order added
void rn_cb_commit(void *cb);           // commits and releases the handle
void rn_cb_drop(void *cb);
extern void (*rn_cb_hook)(void *cb, bool committed);   // called as a command buffer is committed / dropped             // never committed: released
void rn_queue_signal(void *event, uint64_t value);   // once everything committed so far has run
void *rn_cb_mtl4(void *cb);            // the id<MTL4CommandBuffer> (Metal 4)
// encoders (+1). kind: RN_ENC_*. at: three argument tables (vertex, fragment, compute) bound to the encoder,
// made on first use (NULL: the calling thread's spare set, for encoders that open and end in one place)
void *rn_cb_encoder(void *cb, int kind, MTLRenderPassDescriptor *rp, void **at);
void **rn_spare_tables(void);
// bindings (stage: RN_VERT, RN_FRAG, RN_COMP)
// (objects are passed unretained: these run several times per draw, on every draw thread)
void rn_bind_buffer(void *enc, void **at, int stage, __unsafe_unretained id<MTLBuffer> b, uint64_t offset, uint32_t index);
void rn_bind_address(void *enc, void **at, int stage, uint64_t address, uint32_t index);
void rn_bind_bytes(void *enc, void **at, int stage, const void *bytes, uint32_t length, uint32_t index);
void rn_bind_texture(void *enc, void **at, int stage, __unsafe_unretained id<MTLTexture> t, uint32_t index);
// a memory barrier inside a compute (or blit) encoder
void rn_enc_barrier(void *enc, int kind);
void rn_enc_after_queue(void *enc);   // after everything committed before (rn_mtl.m)
void rn_after_queue_beside(void *enc, int kind);   // the same, but for acceleration structure builds
void rn_after_structures(void *enc, int kind, bool vertex);   // and then for those
// an object the GPU may still use (command buffers don't retain): released some frames later
void rn_defer_release(void *obj);
// a resident allocation (+1) the GPU may still use: out of the residency set and released some frames later
void rn_defer_retire(void *obj);
