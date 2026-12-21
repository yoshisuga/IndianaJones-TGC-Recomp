// MetalFX temporal upscaling (rn_metalfx.m), driven by the game's DLSS path (rn_streamline.m).
#pragma once
#include <stdbool.h>
#include <stdint.h>

typedef struct RnCmd RnCmd;
typedef struct RnMfx RnMfx;   // one upscaler: a MetalFX temporal scaler and what it was made for

// One frame's inputs. Textures are id<MTLTexture>; exposure may be NULL.
typedef struct RnMfxFrame {
    void *color, *depth, *motion, *output, *exposure;
    uint32_t content_w, content_h;   // the part of color that holds this frame (dynamic resolution), 0: all of it
    float jitter_x, jitter_y;        // the projection's sub-pixel offset, in render pixels
    float mv_scale_x, mv_scale_y;    // motion vectors to render pixels
    float pre_exposure;              // what the color was multiplied by (1: nothing)
    bool reset;                      // no history: a camera cut
    bool depth_reversed;             // 1 is near
    bool auto_exposure;              // MetalFX works the exposure out itself (exposure is then ignored)
} RnMfxFrame;

bool rn_mfx_supported(void);
float rn_mfx_max_scale(void);   // the largest output / input ratio MetalFX's temporal scaler takes
RnMfx *rn_mfx_new(void);
void rn_mfx_free(RnMfx *f);
// Encodes the upscale into cmd's command buffer, after everything recorded so far; false if it could not.
bool rn_mfx_encode(RnCmd *cmd, RnMfx *f, const RnMfxFrame *in);

// MetalFX frame interpolation: the frame generation behind the game's DLSS Frame Generation (rn_streamline.m gathers
// the game's inputs, rn_swap.m presents the generated frame before the real one).
typedef struct RnMfxGen RnMfxGen;   // one interpolator, its copies of the inputs and its output
typedef struct RnMfxGenFrame {
    void *color;              // this frame without its UI (id<MTLTexture>)
    void *ui;                 // the UI over transparency, or the whole frame with its UI (ui_composited)
    void *depth, *motion;     // at the render size
    bool ui_composited;
    uint32_t content_w, content_h;   // the part of depth and motion that holds this frame, 0: all of it
    float jitter_x, jitter_y, mv_scale_x, mv_scale_y;
    float near_plane, far_plane, fov_degrees, aspect, delta_time;
    bool reset, depth_reversed;
} RnMfxGenFrame;
bool rn_mfx_gen_supported(void);
RnMfxGen *rn_mfx_gen_new(void);
void rn_mfx_gen_free(RnMfxGen *g);
// Encodes into cb (rn_cb_new) the frame between the previous call's and this one's; returns the generated frame
// (id<MTLTexture>, the size and format of like), or NULL if it could not.
void *rn_mfx_gen_encode(void *cb, RnMfxGen *g, const RnMfxGenFrame *in, void *like);
