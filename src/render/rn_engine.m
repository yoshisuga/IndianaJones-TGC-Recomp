// Engine-level tables for the native renderer (structures in rn_engine.h).
#import <Metal/Metal.h>
#include "rn_engine.h"

// The engine's texture formats (idImage options +0x4), from the switch in 141c49d50 (jump table 0x141c4a048),
// mapped straight to Metal. Formats the engine leaves undefined there stay 0.
static const MTLPixelFormat engine_formats[56] = {
    [1]  = MTLPixelFormatRGBA32Float,
    [2]  = MTLPixelFormatRGBA16Float,
    [3]  = MTLPixelFormatRGBA8Unorm,
    [4]  = MTLPixelFormatRGBA8Unorm,
    [5]  = MTLPixelFormatR8Unorm,
    [6]  = MTLPixelFormatRG8Unorm,
    [7]  = MTLPixelFormatRG8Unorm,
    [8]  = MTLPixelFormatR8Unorm,
    [9]  = MTLPixelFormatR8Unorm,
    [10] = MTLPixelFormatBC1_RGBA,
    [11] = MTLPixelFormatBC3_RGBA,
    [12] = MTLPixelFormatDepth32Float,          // X8_D24 or D32F by cvar: Apple GPUs have no 24-bit depth
    [13] = MTLPixelFormatDepth32Float_Stencil8,
    [14] = MTLPixelFormatR32Float,
    [15] = MTLPixelFormatRG16Float,
    [16] = MTLPixelFormatR16Unorm,
    [17] = MTLPixelFormatRG16Unorm,
    [18] = MTLPixelFormatB5G6R5Unorm,           // R5G6B5_UNORM_PACK16
    [19] = MTLPixelFormatR8Unorm,
    [20] = MTLPixelFormatRG11B10Float,
    [21] = MTLPixelFormatR16Float,
    [22] = MTLPixelFormatBC6H_RGBUfloat,
    [23] = MTLPixelFormatBC7_RGBAUnorm,
    [24] = MTLPixelFormatBC4_RUnorm,
    [25] = MTLPixelFormatBC5_RGUnorm,
    [26] = MTLPixelFormatRG16Float,
    [28] = MTLPixelFormatRG32Float,
    [29] = MTLPixelFormatR32Uint,
    [30] = MTLPixelFormatR16Uint,
    [31] = MTLPixelFormatDepth16Unorm,
    [32] = MTLPixelFormatRGBA8Unorm_sRGB,
    [33] = MTLPixelFormatBC1_RGBA_sRGB,
    [34] = MTLPixelFormatBC3_RGBA_sRGB,
    [35] = MTLPixelFormatBC7_RGBAUnorm_sRGB,
    [36] = MTLPixelFormatBC6H_RGBFloat,
    [53] = MTLPixelFormatDepth32Float,
    [54] = MTLPixelFormatBC1_RGBA,
    [55] = MTLPixelFormatR8Uint,
};
uint32_t rn_engine_format(uint32_t f) { return f < 56 ? (uint32_t)engine_formats[f] : 0; }
