// id Tech 7's own renderer structures, as the natives read them (Steam build 69dc13e8).
// The native renderer replaces engine functions (RE1 style); these are the fields those functions consume.
// Offsets were read from the engine's code: each one names the function it was taken from.
#pragma once
#include <stdint.h>
#include "rt.h"

// ---- idRenderContextBase (ctx): GL_SetRenderTargets 141c34410, lazy pass begin 141c35c00, GL_Clear 141c31fd0,
//      draw body 141c2d9b0, program commit 141c2f0f0 ----
enum {
    CTX_PROG            = 0x2e0,   // const idDeclRenderProg * of the current draw
    CTX_SET_SCOPE0      = 0x140,   // binding scope objects of the program's scopes (draw body)
    CTX_SET_SCOPE1      = 0x148,
    CTX_SET_SCOPE2      = 0x240,
    CTX_SET_SCOPE3      = 0x248,
    CTX_TARGET_SET      = 0x1d0,   // bound render target set
    CTX_DEPTH_IMAGE     = 0x1d8,   // idImage * (0: none)
    CTX_COLOR_IMAGE     = 0x1e0,   // idImage *[8]
    CTX_COLOR_COUNT     = 0x220,   // int
    CTX_CLEAR_COLOR     = 0x250,   // float[4] per color target, 16 bytes apart
    CTX_CLEAR_DEPTH     = 0x2d0,   // float
    CTX_CLEAR_STENCIL   = 0x2d4,   // uint8
    CTX_PASS_CLEAR      = 0x370,   // uint8[8]: color target i is cleared when the pass opens
    CTX_PASS_KEEP       = 0x378,   // uint8[8]: its contents are kept (idImage flag bit 5)
    CTX_PASS_CLEAR_Z    = 0x380,   // uint8: depth cleared
    CTX_PASS_CLEAR_S    = 0x381,   // uint8: stencil cleared
    CTX_DEPTH_FORMAT    = 0x384,   // engine depth format (0: no depth target)
    CTX_PASS_COLORS     = 0x38c,   // int: color targets in the pass
    CTX_PASS_FORMATS    = 0x390,   // int[8]
    CTX_AREA_W          = 0x3b0,   // render area
    CTX_AREA_H          = 0x3b4,
};

// ---- render target set (GL_SetRenderTargets' second argument) ----
enum {
    RTS_W = 0x0, RTS_H = 0x4, RTS_W_OVERRIDE = 0x8, RTS_H_OVERRIDE = 0xc,   // overrides: -1 = none; >> mip
    RTS_COLOR = 0x10,     // idImage *[8]
    RTS_DEPTH = 0x70,     // idImage *
    RTS_FORMATS = 0x80,   // int[8]
};

// ---- idImage (idImage::AllocImage 141c4a310 copies the 0x50-byte options below to IMG_OPTS) ----
enum {
    IMG_OPTS     = 0x58,    // image options: IMG_OPTS + OPT_*
    IMG_FLAGS    = 0x9c,    // = IMG_OPTS + OPT_USAGE. bit 5: contents kept; bit 8: per-frame copies (IMG_FRAME)
    IMG_FRAME    = 0xe8,    // per-frame block (0x308 bytes): +0x0 current index, +0x108[32] images, +0x208[32] views
    IMG_VIEW     = 0xf0,    // default view (single-copy images)
    IMG_FORMAT   = 0x128,
};
// image options (141c49d50: the engine's description of an image)
enum {
    OPT_TYPE = 0x0,      // 0 2D, 1 3D, 2 cube (layers x6)
    OPT_FORMAT = 0x4,    // engine texture format, 1..55: rn_engine_format()
    OPT_W = 0xc, OPT_H = 0x10, OPT_D = 0x14, OPT_LAYERS = 0x18, OPT_MIPS = 0x1c,
    OPT_KIND = 0x3c,     // 1 color target, 3 depth target, else a texture
    OPT_USAGE = 0x44,    // bit 1, bit 3, bit 4: extra usages (storage, copies); bit 7: shared between queues
};

static inline uint64_t eng_q(uint64_t p, uint32_t off) { return rd64(p + off); }
static inline uint32_t eng_d(uint64_t p, uint32_t off) { return rd32(p + off); }
static inline uint8_t eng_b(uint64_t p, uint32_t off) { return rd8(p + off); }

// MTLPixelFormat for an engine texture format (OPT_FORMAT); 0 = none. depth_d24: the engine's choice for format 12
// (cvar at 0x14667eb28), which Apple GPUs serve as Depth32Float either way.
uint32_t rn_engine_format(uint32_t engine_format);
