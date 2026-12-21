// VkFormat (as the engine stores it in its images and pipeline state) -> MTLPixelFormat, and what each can do on
// Apple-silicon Macs: BC compression yes; D24 no (the engine is offered D32 and D32_S8); 3-channel formats exist
// only as vertex formats.
#import <Metal/Metal.h>
#include "rn.h"

enum { F_COLOR = 1, F_COLOR_NB, F_INT, F_DEPTH, F_BC, F_SAMPLE };   // capability classes (NB: no storage)
typedef struct { VkFormat vk; MTLPixelFormat mtl; uint8_t cls, bytes, bw, bh; } Fmt;

static const Fmt fmts[] = {
    {VK_FORMAT_R8_UNORM, MTLPixelFormatR8Unorm, F_COLOR, 1, 1, 1},
    {VK_FORMAT_R8_SNORM, MTLPixelFormatR8Snorm, F_COLOR, 1, 1, 1},
    {VK_FORMAT_R8_UINT, MTLPixelFormatR8Uint, F_INT, 1, 1, 1},
    {VK_FORMAT_R8_SINT, MTLPixelFormatR8Sint, F_INT, 1, 1, 1},
    {VK_FORMAT_R8G8_UNORM, MTLPixelFormatRG8Unorm, F_COLOR, 2, 1, 1},
    {VK_FORMAT_R8G8_SNORM, MTLPixelFormatRG8Snorm, F_COLOR, 2, 1, 1},
    {VK_FORMAT_R8G8_UINT, MTLPixelFormatRG8Uint, F_INT, 2, 1, 1},
    {VK_FORMAT_R8G8_SINT, MTLPixelFormatRG8Sint, F_INT, 2, 1, 1},
    {VK_FORMAT_R8G8B8A8_UNORM, MTLPixelFormatRGBA8Unorm, F_COLOR, 4, 1, 1},
    {VK_FORMAT_R8G8B8A8_SNORM, MTLPixelFormatRGBA8Snorm, F_COLOR, 4, 1, 1},
    {VK_FORMAT_R8G8B8A8_UINT, MTLPixelFormatRGBA8Uint, F_INT, 4, 1, 1},
    {VK_FORMAT_R8G8B8A8_SINT, MTLPixelFormatRGBA8Sint, F_INT, 4, 1, 1},
    {VK_FORMAT_R8G8B8A8_SRGB, MTLPixelFormatRGBA8Unorm_sRGB, F_COLOR_NB, 4, 1, 1},
    {VK_FORMAT_B8G8R8A8_UNORM, MTLPixelFormatBGRA8Unorm, F_COLOR, 4, 1, 1},
    {VK_FORMAT_B8G8R8A8_SRGB, MTLPixelFormatBGRA8Unorm_sRGB, F_COLOR_NB, 4, 1, 1},
    {VK_FORMAT_A8B8G8R8_UNORM_PACK32, MTLPixelFormatRGBA8Unorm, F_COLOR, 4, 1, 1},
    {VK_FORMAT_A8B8G8R8_SRGB_PACK32, MTLPixelFormatRGBA8Unorm_sRGB, F_COLOR_NB, 4, 1, 1},
    {VK_FORMAT_A2B10G10R10_UNORM_PACK32, MTLPixelFormatRGB10A2Unorm, F_COLOR, 4, 1, 1},
    {VK_FORMAT_A2B10G10R10_UINT_PACK32, MTLPixelFormatRGB10A2Uint, F_INT, 4, 1, 1},
    {VK_FORMAT_A2R10G10B10_UNORM_PACK32, MTLPixelFormatBGR10A2Unorm, F_COLOR_NB, 4, 1, 1},
    {VK_FORMAT_B10G11R11_UFLOAT_PACK32, MTLPixelFormatRG11B10Float, F_COLOR, 4, 1, 1},
    {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, MTLPixelFormatRGB9E5Float, F_SAMPLE, 4, 1, 1},
    {VK_FORMAT_R16_UNORM, MTLPixelFormatR16Unorm, F_COLOR, 2, 1, 1},
    {VK_FORMAT_R16_SNORM, MTLPixelFormatR16Snorm, F_COLOR, 2, 1, 1},
    {VK_FORMAT_R16_UINT, MTLPixelFormatR16Uint, F_INT, 2, 1, 1},
    {VK_FORMAT_R16_SINT, MTLPixelFormatR16Sint, F_INT, 2, 1, 1},
    {VK_FORMAT_R16_SFLOAT, MTLPixelFormatR16Float, F_COLOR, 2, 1, 1},
    {VK_FORMAT_R16G16_UNORM, MTLPixelFormatRG16Unorm, F_COLOR, 4, 1, 1},
    {VK_FORMAT_R16G16_SNORM, MTLPixelFormatRG16Snorm, F_COLOR, 4, 1, 1},
    {VK_FORMAT_R16G16_UINT, MTLPixelFormatRG16Uint, F_INT, 4, 1, 1},
    {VK_FORMAT_R16G16_SINT, MTLPixelFormatRG16Sint, F_INT, 4, 1, 1},
    {VK_FORMAT_R16G16_SFLOAT, MTLPixelFormatRG16Float, F_COLOR, 4, 1, 1},
    {VK_FORMAT_R16G16B16A16_UNORM, MTLPixelFormatRGBA16Unorm, F_COLOR, 8, 1, 1},
    {VK_FORMAT_R16G16B16A16_SNORM, MTLPixelFormatRGBA16Snorm, F_COLOR, 8, 1, 1},
    {VK_FORMAT_R16G16B16A16_UINT, MTLPixelFormatRGBA16Uint, F_INT, 8, 1, 1},
    {VK_FORMAT_R16G16B16A16_SINT, MTLPixelFormatRGBA16Sint, F_INT, 8, 1, 1},
    {VK_FORMAT_R16G16B16A16_SFLOAT, MTLPixelFormatRGBA16Float, F_COLOR, 8, 1, 1},
    {VK_FORMAT_R32_UINT, MTLPixelFormatR32Uint, F_INT, 4, 1, 1},
    {VK_FORMAT_R32_SINT, MTLPixelFormatR32Sint, F_INT, 4, 1, 1},
    {VK_FORMAT_R32_SFLOAT, MTLPixelFormatR32Float, F_COLOR, 4, 1, 1},
    {VK_FORMAT_R32G32_UINT, MTLPixelFormatRG32Uint, F_INT, 8, 1, 1},
    {VK_FORMAT_R32G32_SINT, MTLPixelFormatRG32Sint, F_INT, 8, 1, 1},
    {VK_FORMAT_R32G32_SFLOAT, MTLPixelFormatRG32Float, F_COLOR, 8, 1, 1},
    {VK_FORMAT_R32G32B32A32_UINT, MTLPixelFormatRGBA32Uint, F_INT, 16, 1, 1},
    {VK_FORMAT_R32G32B32A32_SINT, MTLPixelFormatRGBA32Sint, F_INT, 16, 1, 1},
    {VK_FORMAT_R32G32B32A32_SFLOAT, MTLPixelFormatRGBA32Float, F_COLOR, 16, 1, 1},
    {VK_FORMAT_D16_UNORM, MTLPixelFormatDepth16Unorm, F_DEPTH, 2, 1, 1},
    {VK_FORMAT_D32_SFLOAT, MTLPixelFormatDepth32Float, F_DEPTH, 4, 1, 1},
    {VK_FORMAT_S8_UINT, MTLPixelFormatStencil8, F_DEPTH, 1, 1, 1},
    {VK_FORMAT_D32_SFLOAT_S8_UINT, MTLPixelFormatDepth32Float_Stencil8, F_DEPTH, 8, 1, 1},
    {VK_FORMAT_BC1_RGB_UNORM_BLOCK, MTLPixelFormatBC1_RGBA, F_BC, 8, 4, 4},
    {VK_FORMAT_BC1_RGB_SRGB_BLOCK, MTLPixelFormatBC1_RGBA_sRGB, F_BC, 8, 4, 4},
    {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, MTLPixelFormatBC1_RGBA, F_BC, 8, 4, 4},
    {VK_FORMAT_BC1_RGBA_SRGB_BLOCK, MTLPixelFormatBC1_RGBA_sRGB, F_BC, 8, 4, 4},
    {VK_FORMAT_BC2_UNORM_BLOCK, MTLPixelFormatBC2_RGBA, F_BC, 16, 4, 4},
    {VK_FORMAT_BC2_SRGB_BLOCK, MTLPixelFormatBC2_RGBA_sRGB, F_BC, 16, 4, 4},
    {VK_FORMAT_BC3_UNORM_BLOCK, MTLPixelFormatBC3_RGBA, F_BC, 16, 4, 4},
    {VK_FORMAT_BC3_SRGB_BLOCK, MTLPixelFormatBC3_RGBA_sRGB, F_BC, 16, 4, 4},
    {VK_FORMAT_BC4_UNORM_BLOCK, MTLPixelFormatBC4_RUnorm, F_BC, 8, 4, 4},
    {VK_FORMAT_BC4_SNORM_BLOCK, MTLPixelFormatBC4_RSnorm, F_BC, 8, 4, 4},
    {VK_FORMAT_BC5_UNORM_BLOCK, MTLPixelFormatBC5_RGUnorm, F_BC, 16, 4, 4},
    {VK_FORMAT_BC5_SNORM_BLOCK, MTLPixelFormatBC5_RGSnorm, F_BC, 16, 4, 4},
    {VK_FORMAT_BC6H_UFLOAT_BLOCK, MTLPixelFormatBC6H_RGBUfloat, F_BC, 16, 4, 4},
    {VK_FORMAT_BC6H_SFLOAT_BLOCK, MTLPixelFormatBC6H_RGBFloat, F_BC, 16, 4, 4},
    {VK_FORMAT_BC7_UNORM_BLOCK, MTLPixelFormatBC7_RGBAUnorm, F_BC, 16, 4, 4},
    {VK_FORMAT_BC7_SRGB_BLOCK, MTLPixelFormatBC7_RGBAUnorm_sRGB, F_BC, 16, 4, 4},
};
static const VkFormat vertex_only[] = {   // no MTLPixelFormat; vertex attributes only
    VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT, VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R16G16B16_SFLOAT,
};
#define N(a) (sizeof(a) / sizeof *(a))
static const Fmt *find(VkFormat f) { for (size_t i = 0; i < N(fmts); i++) if (fmts[i].vk == f) return &fmts[i]; return NULL; }

uint32_t rn_mtl_format(VkFormat f) { const Fmt *e = find(f); return e ? (uint32_t)e->mtl : 0; }
uint32_t rn_format_block(VkFormat f, uint32_t *bw, uint32_t *bh) {
    const Fmt *e = find(f);
    if (bw) *bw = e ? e->bw : 1;
    if (bh) *bh = e ? e->bh : 1;
    return e ? e->bytes : 0;
}
VkFormatFeatureFlags rn_format_features(VkFormat f, int optimal) {
    const Fmt *e = find(f);
    if (!e) return 0;
    const VkFormatFeatureFlags sample = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                        VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    const VkFormatFeatureFlags filt = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    const VkFormatFeatureFlags rt = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    // min / max samplers (MTLSamplerDescriptor.reductionMode): the engine turns its own on only if R32_SFLOAT has this
    // in both tilings (140c36855); without them its depth pyramid for occlusion culling is not conservative
    const VkFormatFeatureFlags mm = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
    VkFormatFeatureFlags r = 0;
    switch (e->cls) {
    case F_COLOR:    r = sample | filt | mm | rt | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT; break;
    case F_COLOR_NB: r = sample | filt | mm | rt | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT; break;
    case F_INT:      r = sample | rt | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | (e->bytes == 4 ? VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT : 0); break;
    case F_DEPTH:    r = sample | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | (f != VK_FORMAT_S8_UINT ? filt : 0); break;
    case F_BC: case F_SAMPLE: r = sample | filt; break;
    }
    if (!optimal && (e->cls == F_DEPTH || e->cls == F_BC)) return 0;   // linear: plain color data only
    return r;
}
VkFormatFeatureFlags rn_buffer_format_features(VkFormat f) {
    for (size_t i = 0; i < N(vertex_only); i++) if (vertex_only[i] == f) return VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    const Fmt *e = find(f);
    if (!e || e->cls == F_DEPTH || e->cls == F_BC || e->cls == F_SAMPLE) return 0;
    VkFormatFeatureFlags r = VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT | VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
    if (e->cls == F_COLOR || e->cls == F_INT) r |= VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
    if (e->cls == F_INT && e->bytes == 4) r |= VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
    return r;
}
