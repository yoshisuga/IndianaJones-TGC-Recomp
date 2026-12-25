// The renderer's objects behind the engine's Vulkan handles (each handle is a pointer to one of these).
#pragma once
#include "rn.h"

typedef struct RnMemory {
    VkDeviceSize size;
    uint32_t type;
    void *buffer;   // shared types: id<MTLBuffer>
    void *heap;     // RN_MEM_PRIVATE: id<MTLHeap> (placement), NULL until something is placed in it (rn_mem_heap_of)
    void *map;      // shared types: [buffer contents]
} RnMemory;
void *rn_mem_heap_of(RnMemory *m);   // the memory's id<MTLHeap>, made if it isn't yet (NULL: shared memory, or none left)

typedef struct RnBuffer {
    VkDeviceSize size;
    VkBufferUsageFlags usage;
    RnMemory *mem;
    void *mtl;              // id<MTLBuffer>: placed in the heap (owned), or the shared allocation's (borrowed)
    VkDeviceSize offset;    // of the data within mtl
    void *gpu_of; uint64_t gpu;   // mtl's gpuAddress, cached for the draw path (recomputed when mtl changes)
    uint64_t heap_off;      // placed in its memory's heap: at this offset
    bool sparse;            // a Metal 4 placement sparse buffer: the engine binds its pages (vkQueueBindSparse)
    bool placed;            // mtl is its own object, placed in mem's heap (mem may be freed before the buffer is destroyed: never read then)
    bool as_only;           // for acceleration structures alone: addresses with no memory behind them (vkBindBufferMemory)
    bool sparse_binding;    // created with VK_BUFFER_CREATE_SPARSE_BINDING_BIT, however it is backed
    uint64_t fake;          // a sparse buffer whose Metal buffer is put off: the address the engine was given for it (rn_addr_real)
    bool unres;             // a sparse buffer backed whole that the engine has bound nothing into yet: not resident (free)
} RnBuffer;
// the sparse buffers there are, and a log line for a use of pages the engine has not bound (rn_resource.m)
extern int rn_nsparse;
void rn_buffer_back(RnBuffer *b);   // rn_resource.m
uint64_t rn_addr_real(uint64_t a);   // rn_resource.m: a device address the engine holds -> the Metal address (0: nothing there yet)
void rn_sparse_bind(const void *binds, uint32_t n);
extern __thread struct RnCmd *rn_sparse_cmd;   // (debugging) the command buffer a checked copy is recorded into
void rn_bind_log(const char *kind, void *obj, void *mem, uint64_t off, uint64_t size);   // (debugging: RT_RN_BIND_LOG, rn_resource.m)   // VkSparseBufferMemoryBindInfo[n], made now; the engine's own call for them does nothing
void rn_sparse_zero_check(void);
void rn_sparse_check_(void *mtl, uint64_t off, uint64_t size, const char *what);
#define rn_sparse_check(mtl, off, size, what) do { if (rn_nsparse) rn_sparse_check_((mtl), (off), (size), (what)); } while (0)

typedef struct RnImage {
    VkImageCreateInfo ci;   // the engine's create info (pNext and queue family list dropped)
    uint32_t format;        // MTLPixelFormat
    void *desc;             // MTLTextureDescriptor (for placing it at bind time)
    void *tex;              // id<MTLTexture>, once bound
    RnMemory *mem;
    VkDeviceSize offset, size, align;
    bool uncounted;         // shares a heap of ours with an image already counted (the memory report)
    bool compressed;        // a render target with lossless compression: cleared when the engine takes it from UNDEFINED
    // a block-compressed image the engine writes through uncompressed views (rn_image.m, block views): a texel per
    // 4x4 block, all its mips, copied into the image after the passes that write it (staging: on the way)
    void *blocks, *staging; uint32_t block_bytes, block_levels; pthread_mutex_t block_mu;
    bool block_alias;       // blocks shares the image's memory (same layout on this GPU): nothing to copy
} RnImage;

typedef struct RnImageView {
    RnImage *image;
    VkImageViewCreateInfo ci;
    void *tex;              // id<MTLTexture>: a texture view, or the image's texture when the view is the whole image
    void *rid_of; uint64_t rid;   // tex's gpuResourceID, cached for the draw path (recomputed when tex changes)
    uint32_t magic;          // RN_VIEW_MAGIC while live (descriptor checks: a set may still name a destroyed view)
    uint32_t block_mips;     // a view of image->blocks: the mips it covers (a bit each), written back when it is stored to
} RnImageView;
#define RN_VIEW_MAGIC 0x56494557u
// Buffers, image views and samplers that descriptor sets name are never given back to malloc: a set (above all the
// engine's bindless tables) may still name one the engine destroyed, as Vulkan allows when no shader reads it, and
// encoding that slot must find an object, not reused memory. A destroyed one is emptied (no Metal object: the slot
// encodes as nothing) and kept for the next object of its kind. (rn_resource.m)
enum { RN_POOL_BUFFER, RN_POOL_VIEW, RN_POOL_SAMPLER, RN_POOLS };
void *rn_pool_get(int kind, size_t size);
void rn_pool_put(int kind, void *obj, size_t size);
// rn_image.m: block views written by a dispatch's storage images (sets), copied into their images at the next
// barrier or encoder end (rn_block_flush; enc: the open compute encoder)
extern _Atomic int rn_block_views;
struct RnCmd; struct RnSet;
void rn_block_mark(struct RnCmd *cmd, struct RnSet **sets, uint32_t nsets);
void rn_block_flush(struct RnCmd *cmd, void *enc);
bool rn_resident_has(void *allocation);   // rn_device.m: the allocation is in the residency set

// a view of the whole image as it is (rn_image_native.m)
uint64_t rn_view_whole(RnImage *im, uint32_t api_format);

typedef struct RnSampler { void *mtl; VkSamplerCreateInfo ci; void *rid_of; uint64_t rid; uint8_t reduce; } RnSampler;   // mtl: id<MTLSamplerState>; reduce: VkSamplerReductionMode (1 min, 2 max)

typedef struct RnCmdPool { uint32_t family; } RnCmdPool;
// An engine command buffer (a render context segment, ctx + 8*(0x88 + frame + 2*segment)): the Metal command buffer
// it records into between the engine opening and closing it (rn_frame.m), and the encoder open on it.
enum { RN_ENC_NONE, RN_ENC_RENDER, RN_ENC_COMPUTE, RN_ENC_BLIT, RN_ENC_ACCEL };
typedef struct RnCmd {
    void *magic; RnCmdPool *pool; uint32_t level;
    void *mtl;          // id<MTLCommandBuffer> while open
    struct RnGpuSpan *span;
    int prof;           // RT_RN_GPUPROF: the open encoder's sample pair (rn_debug.m), -1 none   // rn_frame.m: where its execution falls on the GPU-busy clock (timestamps, rn_query.m)
    void *enc;          // id<MTLCommandEncoder>
    void *pend_rp;      // MTLRenderPassDescriptor of a render pass opened but not started yet (rn_pass.m: started at its
                        // first draw or clear, dropped if it ends with neither); enc_kind is RN_ENC_RENDER meanwhile
    int enc_kind;
    uint32_t rt_w, rt_h;   // the open render pass's size (scissors are clamped to it)
    uint64_t ind_key;      // the open render pass's targets (rn_draw.m: which indirect count draws it issues)
    uint64_t ind_fkey;     // and their formats (the same after the engine remakes its targets at a new size)
    bool ind_trial, ind_used;   // split for its formats alone / it encoded count draws (rn_draw.m)
    uint32_t rt_color[8], rt_depth, rt_stencil, rt_samples;   // and its formats (MTLPixelFormat)
    void *rt_att[10];      // and its attachments' textures (unretained; 8 colors, depth, stencil; parents, not views)
    // the render state last set on the open render encoder (rn_draw.m skips repeats); rs_valid 0: unknown
    struct { bool valid; void *pipe, *dss; uint32_t raster, sref; int32_t vp[4], sc[4]; float bias[2]; } rs;
    // debugging (RT_RN_STAGES, the GPU profile, rn_debug.m): the open encoder's targets (unretained) and what it recorded
    void *dbg_tex[8]; void *dbg_depth; uint32_t dbg_draws, dbg_skipped; uint64_t dbg_ctx; uint8_t dbg_clear;
    // the ray tracing bind point (rn_rt.m): pipeline and descriptor sets
    void *rt_pipe; void *rt_sets[8];
    // Indy's MOTOR: the graphics and compute state its Vulkan commands set (rn_vk_indy.m: RnVkState, made on first use)
    void *vk;
    void *at[3];        // Metal 4: its encoders' argument tables (vertex, fragment, compute; rn_mtl.m)
    // Metal 4 (rn_frame.m): the Metal command buffers it has recorded so far besides mtl, in the order they are
    // committed. A render pass that issues indirect count draws starts a new one (rn_cmd_split), and leaves a place
    // before it for the command buffer whose kernels turn the pass's draw records into indirect command buffers
    // (rn_cmd_pre_enc): those are only known while the pass is recorded, and have to run before it.
    void **segs; uint32_t nsegs, csegs, pre_slot;
    // closed and not yet submitted (rn_frame.m): its Metal command buffers in order, committed when vkQueueSubmit
    // names it; close_seq / close_thread: when and where it was closed (debugging)
    void **closed; uint32_t nclosed, cclosed; uint64_t close_seq; void *close_thread;
    uint64_t submits;   // (debugging) times its Metal command buffers were committed by a submit
    void *stage; uint32_t nstage, cstage;
    void *snap; uint32_t nsnap, csnap;   // (RT_RN_STAGE_SNAP) its copies that read a snapshot taken at the submit (rn_copy.m)   // (debugging, RT_RN_STAGE_CHECK) its copies from CPU-visible buffers (rn_copy.m)
    bool pre_ok;        // the open render pass has such a place
    // what the open encoder has done since its last barrier (rn_copy.m, rn_cmd_barrier): the resources its copies
    // read and wrote, and whether a compute encoder has dispatched. A barrier with nothing before it is not encoded.
    void *blit_read[16], *blit_wrote[16]; uint32_t nblit_read, nblit_wrote; bool comp_dirty;
    // block-compressed images its dispatches wrote through block views, and which mips (rn_image.m rn_block_flush)
    struct { RnImage *im; uint32_t mips; } blk[8]; uint32_t nblk;
    void *pre_enc;      // its compute encoder, once a draw asked for it
    void *pre_at[3];    // and that encoder's argument tables
    // the count draws' second kernels, encoded together when the pass ends: one barrier after all the first ones
    // instead of one per call (rn_draw.m icb_encode, rn_icb_flush)
    struct RnIcbJob *icb_jobs; uint32_t nicb_jobs, cicb_jobs;
    void *key;          // the first Metal command buffer since it was opened: what rn_rt.m knows it by
    struct RnClamp *clamp;   // the dispatch counts checked since the last barrier (rn_clamp.m)
    // work beside acceleration structure builds (rn_debug.m, rn_order_begin_beside)
    bool built;         // it has recorded builds since it was opened: its passes and copies after them wait for them,
                        // its dispatches only if they may write where those builds read:
    void *build_reads[16]; uint32_t nbuild_reads;   // the memory they read (rn_place_of); over 16: anything may be
    bool beside;        // the open encoder does not wait for builds (yet)
} RnCmd;

typedef struct RnSync {
    void *event;                 // id<MTLSharedEvent>
    _Atomic uint64_t next;       // last value handed to a submission
    _Atomic uint64_t target;     // fences: signaled when event >= target (UINT64_MAX: reset, nothing submitted)
    bool fence;
    bool timeline;               // a timeline semaphore: next is its value as last signaled by a submit
    uint32_t magic;              // set while the handle is live (vkDestroyFence / vkDestroySemaphore check it)
} RnSync;

// ---- descriptors (rn_descriptor.m) ----
// A set layout keeps the engine's bindings; a set keeps what the engine wrote into each binding (resource objects),
// to be encoded into an argument buffer when a draw uses it.
typedef struct RnSetLayout {
    uint32_t nbind;
    VkDescriptorSetLayoutBinding *bind;   // sorted by binding number, pImmutableSamplers dropped
    uint32_t *first;                       // per binding: index of its first slot in RnSet.slot
    uint32_t nslot;                        // total descriptors (array elements)
    uint32_t variable_last;                // the last binding has a variable count (descriptor indexing)
    VkDescriptorSetLayoutCreateFlags flags;
} RnSetLayout;
// a pipeline layout: its set layouts and push constant size (draws bind sets by number through it)
typedef struct RnLayout {
    uint32_t nset;
    RnSetLayout *set[8];
    uint32_t push_size;
    VkShaderStageFlags push_stages;
} RnLayout;
typedef struct RnSlot {
    VkDescriptorType type;
    void *obj;               // RnImageView / RnBuffer / buffer view (by type)
    RnSampler *sampler;
    VkDeviceSize offset, range;
} RnSlot;
typedef struct RnSet {
    RnSetLayout *layout;
    struct RnPool *pool;
    uint32_t nslot;
    uint64_t version;        // bumped on every write: argument buffers are re-encoded when it changes
    RnSlot slot[];
} RnSet;

// end the open encoder: rn_debug.m
void rn_enc_end(RnCmd *cmd);
bool rn_cmd_split(RnCmd *cmd); void *rn_cmd_pre_enc(RnCmd *cmd); void rn_cmd_pre_end(RnCmd *cmd);   // rn_frame.m
void *rn_render_enc(RnCmd *cmd);   // rn_pass.m: the open render pass's encoder, started now if it was deferred (NULL: none)
const char *rn_dbg_skip_name(void); int rn_dbg_skip_mode(void); _Bool rn_dbg_skip_match(const char *name); void rn_dbg_skip_poll(void);
_Bool rn_dry(void);   // rn_draw.m: RT_RN_DRY=1, the GPU runs no draws, dispatches or ray tracing (checks only)
_Bool rn_encode_only(void);   // rn_mtl.m: RT_RN_ENCODE_ONLY=1, command buffers are recorded and never committed
void rn_zero_texture(void *tex);
// The GPU-busy clock: the sum of every engine command buffer's execution time, so a timestamp pair measures the GPU
// work between them and not the idle gaps while the CPU was still recording (rn_frame.m, read by rn_query.m)
typedef struct RnGpuSpan {
    _Atomic uint64_t start, end;
    _Atomic int refs;   // Metal command buffers whose handlers still use it
    const char *trail[32]; uint32_t ntrail;   // the last pipelines recorded into the command buffer (said on a GPU error)
} RnGpuSpan;
// a draw / dispatch / trace of pipeline `name` was recorded into cmd (its trail, for GPU error reports)
static inline void rn_trail(struct RnCmd *cmd, const char *name);
// rn_clamp.m: the size check of indirect dispatches (the checked counts' GPU address, 0: none), and its end at a barrier
struct RnBuffer; uint64_t rn_clamp_groups(void *enc, RnCmd *cmd, struct RnBuffer *b, uint64_t off); void rn_clamp_reset(RnCmd *cmd);
// time spent creating Metal objects, per frame (the hitch log in rn_frame.m): t0 = rn_now() before, rn_cost(kind, t0) after
enum { RN_COST_PIPE, RN_COST_CPIPE, RN_COST_TEX, RN_COST_HEAP, RN_COST_N };
extern _Atomic uint64_t rn_cost_ns[RN_COST_N], rn_cost_cnt[RN_COST_N];
static inline uint64_t rn_now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline void rn_cost(int k, uint64_t t0) { rn_cost_ns[k] += rn_now() - t0; rn_cost_cnt[k]++; }
void rn_ring_mark(void *event, uint64_t value);   // rn_draw.m: a frame submit, for the argument ring's overrun guard
void rn_order_begin(void *enc, int kind); void rn_order_end(void *enc, int kind);
// rn_debug.m: work beside acceleration structure builds (RT_RN_RT_OVERLAP=1; without it these order like the two above)
bool rn_beside_on(void);
void rn_order_begin_beside(RnCmd *cmd, void *enc, int kind);      // an encoder that may run beside builds
void rn_order_begin_dispatches(RnCmd *cmd, void *enc);            // the same for dispatches, after builds of cmd's own too:
void rn_order_dispatch_writes(RnCmd *cmd, void *resource);        // the next one may write this MTLBuffer / MTLTexture
void rn_order_build_reads(RnCmd *cmd, void *buffer);              // a build of cmd's reads this MTLBuffer
void *rn_place_of(void *resource);                                // the heap it is in, or itself: resources of two places share no memory
uint64_t rn_order_frame(void);                                    // frames that ended with a guard
void rn_order_structures(RnCmd *cmd, uint32_t stages);            // the open encoder is about to use a structure (bit: RN_VERT..)
void rn_order_begin_builds(void *enc); void rn_order_end_builds(void *enc);   // an encoder of builds
void rn_order_guard(void *blit);                                  // the frame's last encoder: gives its wait some work
void rn_order_settle(void *cb);                                   // an encoder of its own that waits for everything
// Hazard tracking: none (Metal 4 has none, and every resource is made untracked).
// Encoders are ordered by the order fence; inside a compute encoder the engine's pipeline barriers become memory
// barriers (rn_cmd_barrier, rn_frame.m).
// the recording of everything a frame costs (RT_RN_TRACE, rn_trace.m); each does nothing while there is none
void rn_trace_begin(void *cb, uint64_t serial, void *enc, int kind, void *render_pass); void rn_trace_end(void *enc);
void rn_trace_name(void *enc, const char *name); void rn_trace_barrier(void *enc); bool rn_trace_split(void *enc, const char *name);
void rn_trace_cb(uint64_t serial, double created, double committed, double gpu_start, double gpu_end, const char *kinds, int tag);
void rn_trace_frame(int frame); void rn_trace_thread(uint32_t port, const char *name);
void *rn_order_fence_obj(void);   // the order fence (id<MTLFence>), NULL when ordering is off
void rn_dbg_frame_presented(void);
// GPU pass profiler (RT_RN_GPUPROF=1, rn_debug.m)
// rn_debug.m: where a frame's time goes. rn_wait_add: the CPU was blocked that long on the GPU or the display
enum { RN_WAIT_DRAWABLE, RN_WAIT_INFLIGHT, RN_WAIT_FENCE, RN_WAIT_SEMAPHORE, RN_WAIT_QUERY, RN_WAIT_RING, RN_WAIT_N };
void rn_wait_add(int kind, uint64_t ns); void rn_count_add(int what); void rn_count_site(int site); void rn_timeline_add(uint64_t serial, double created, double committed, double start, double end, id kinds, int tag);
void rn_gap_add(double commit, double start, double end, int tag);   /* 0 a commit, 1 a barrier, 2 + kind an encoder */ extern _Atomic uint64_t rn_gpu_busy_ns;
void rn_prof_begin(RnCmd *cmd, void *enc, int kind); void rn_prof_end(RnCmd *cmd, void *enc, int kind);   // Metal 4: an encoder's timestamps
_Bool rn_prof_on(void); void rn_prof_render(void *render_pass_desc, RnCmd *cmd); void *rn_prof_compute_encoder(RnCmd *cmd);
void rn_prof_name(RnCmd *cmd, const char *name); _Bool rn_prof_same(RnCmd *cmd, const char *name); void rn_prof_frame(void);
// texel block of an MTLPixelFormat: width, height, bytes (rn_upload.m)
void rn_block_of(unsigned long mtl_format, uint32_t *bw, uint32_t *bh, uint32_t *bytes);

uint32_t rn_slot_of(const RnSetLayout *l, uint32_t binding, uint32_t element, uint32_t nslot);   // rn_descriptor.m
uint32_t rn_compare(VkCompareOp op);   // MTLCompareFunction (rn_image.m)

static inline void rn_trail(RnCmd *cmd, const char *name) {
    RnGpuSpan *sp = cmd->span;
    if (!sp || (sp->ntrail && sp->trail[(sp->ntrail - 1) % 32] == name)) return;
    sp->trail[sp->ntrail++ % 32] = name;
}

