// Descriptor set layouts, pools and sets (F_141c82210, F_141c25159 and the other descriptor sites). Sets keep what the
// engine writes into them; the draw milestone encodes a set into an argument buffer (laid out as SPIRV-Cross lays out
// that set for the shaders) when a draw first uses its current version.
#import <Metal/Metal.h>
#include <stdlib.h>
#include "rn.h"
#include "rn_objects.h"

typedef struct { VkStructureType sType; const void *pNext; } Chain;
static const void *find_chain(const void *next, VkStructureType t) {
    for (const Chain *s = next; s; s = s->pNext) if (s->sType == t) return s;
    return NULL;
}

// ---------------- layouts ----------------
static int by_binding(const void *a, const void *b) {
    return (int)((const VkDescriptorSetLayoutBinding *)a)->binding - (int)((const VkDescriptorSetLayoutBinding *)b)->binding;
}
// vkCreateDescriptorSetLayout(device, VkDescriptorSetLayoutCreateInfo*, alloc, *layout)
void I_vulkan_1_dll_vkCreateDescriptorSetLayout(CPU *c) {
    const VkDescriptorSetLayoutCreateInfo *ci = PTR(A1);
    RnSetLayout *l = calloc(1, sizeof *l);
    l->nbind = ci->bindingCount; l->flags = ci->flags;
    l->bind = calloc(l->nbind ? l->nbind : 1, sizeof *l->bind);
    l->first = calloc(l->nbind ? l->nbind : 1, sizeof *l->first);
    memcpy(l->bind, ci->pBindings, l->nbind * sizeof *l->bind);
    // binding flags (descriptor indexing) are given per binding in the engine's order: note the variable-count one
    const VkDescriptorSetLayoutBindingFlagsCreateInfo *bf = find_chain(ci->pNext, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
    uint32_t variable_binding = UINT32_MAX;
    if (bf) for (uint32_t i = 0; i < bf->bindingCount && i < l->nbind; i++)
        if (bf->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) variable_binding = ci->pBindings[i].binding;
    for (uint32_t i = 0; i < l->nbind; i++) l->bind[i].pImmutableSamplers = NULL;   // TODO: immutable samplers, if the engine uses any
    qsort(l->bind, l->nbind, sizeof *l->bind, by_binding);
    for (uint32_t i = 0; i < l->nbind; i++) { l->first[i] = l->nslot; l->nslot += l->bind[i].descriptorCount; }
    l->variable_last = l->nbind && l->bind[l->nbind - 1].binding == variable_binding;
    // the texture tables (2D, cube, volume): the shaders have their sizes built in (tools/shaders.py, TABLE_BASE)
    if (l->nbind >= 3 && l->bind[0].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && l->bind[0].descriptorCount >= 4096 &&
        (l->bind[2].binding != 2 || l->first[1] != 65536 || l->first[2] != 65536 + 4096)) {
        static _Atomic int said; if (said++ < 4) RN_LOG("texture tables: the cubes begin at %u and the volumes at %u, the shaders expect 65536 and 69632 (TABLE_BASE in tools/shaders.py)\n", l->first[1], l->first[2]);
    }
    *(uint64_t *)PTR(A3) = RN_TOKEN(l);
    RET(VK_SUCCESS);
}
void I_vulkan_1_dll_vkDestroyDescriptorSetLayout(CPU *c) { RnSetLayout *l = PTR(A1); if (l) { free(l->bind); free(l->first); free(l); } }
// vkCreatePipelineLayout(device, VkPipelineLayoutCreateInfo*, alloc, *layout): one-off setup, a native as the set
// layouts are (F_140b6cab0 creates them)
void I_vulkan_1_dll_vkCreatePipelineLayout(CPU *c) {
    const VkPipelineLayoutCreateInfo *ci = PTR(A1);
    RnLayout *l = calloc(1, sizeof *l);
    l->nset = MIN(ci->setLayoutCount, 8u);
    for (uint32_t i = 0; i < l->nset; i++) l->set[i] = (RnSetLayout *)(uintptr_t)ci->pSetLayouts[i];
    for (uint32_t i = 0; i < ci->pushConstantRangeCount; i++) {
        const VkPushConstantRange *r = &ci->pPushConstantRanges[i];
        l->push_size = MAX(l->push_size, r->offset + r->size);
        l->push_stages |= r->stageFlags;
    }
    *(uint64_t *)PTR(A3) = RN_TOKEN(l);
    RET(VK_SUCCESS);
}
void I_vulkan_1_dll_vkDestroyPipelineLayout(CPU *c) { free(PTR(A1)); }
// the slot index of (binding, element) in a set of this layout, or UINT32_MAX
uint32_t rn_slot_of(const RnSetLayout *l, uint32_t binding, uint32_t element, uint32_t nslot) {
    if (binding < l->nbind && l->bind[binding].binding == binding) {   // bindings numbered 0..n-1: the usual case
        uint32_t s = l->first[binding] + element;
        return s < nslot ? s : UINT32_MAX;
    }
    for (uint32_t i = 0; i < l->nbind; i++) if (l->bind[i].binding == binding) {
        uint32_t s = l->first[i] + element;
        return s < nslot ? s : UINT32_MAX;
    }
    return UINT32_MAX;
}

// ---------------- pools and sets ----------------
typedef struct RnPool { RnSet **sets; uint32_t n, cap; } RnPool;
// Set versions come from one counter, never reused: caches of encoded sets are keyed by (set address, version), and
// a set freed and allocated again at the same address (the engine recreates its sets when ray tracing is switched)
// must not match the old one's entry (it did with per-set counts from 0: stale bindless tables, wrong UI textures).
static uint64_t set_versions;
static inline uint64_t next_version(void) { return __atomic_add_fetch(&set_versions, 1, __ATOMIC_RELAXED); }
// vkCreateDescriptorPool(device, VkDescriptorPoolCreateInfo*, alloc, *pool)
void I_vulkan_1_dll_vkCreateDescriptorPool(CPU *c) { *(uint64_t *)PTR(A3) = RN_TOKEN(calloc(1, sizeof(RnPool))); RET(VK_SUCCESS); }
static void pool_reset(RnPool *p) { for (uint32_t i = 0; i < p->n; i++) free(p->sets[i]); p->n = 0; }
void I_vulkan_1_dll_vkDestroyDescriptorPool(CPU *c) { RnPool *p = PTR(A1); if (p) { pool_reset(p); free(p->sets); free(p); } }
// vkResetDescriptorPool(device, pool, flags)
void I_vulkan_1_dll_vkResetDescriptorPool(CPU *c) { pool_reset(PTR(A1)); RET(VK_SUCCESS); }
// vkAllocateDescriptorSets(device, VkDescriptorSetAllocateInfo*, VkDescriptorSet*)
void I_vulkan_1_dll_vkAllocateDescriptorSets(CPU *c) {
    const VkDescriptorSetAllocateInfo *ai = PTR(A1);
    uint64_t *out = PTR(A2);
    RnPool *p = (RnPool *)(uintptr_t)ai->descriptorPool;
    const VkDescriptorSetVariableDescriptorCountAllocateInfo *vc =
        find_chain(ai->pNext, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);
    for (uint32_t i = 0; i < ai->descriptorSetCount; i++) {
        RnSetLayout *l = (RnSetLayout *)(uintptr_t)ai->pSetLayouts[i];
        uint32_t n = l->nslot;
        if (l->variable_last && vc && i < vc->descriptorSetCount)   // the last binding holds as many as the engine asks for
            n = l->nslot - l->bind[l->nbind - 1].descriptorCount + vc->pDescriptorCounts[i];
        RnSet *s = calloc(1, sizeof *s + n * sizeof(RnSlot));
        s->layout = l; s->pool = p; s->nslot = n; s->version = next_version();
        for (uint32_t b = 0; b < l->nbind; b++)
            for (uint32_t e = 0; e < l->bind[b].descriptorCount && l->first[b] + e < n; e++) s->slot[l->first[b] + e].type = l->bind[b].descriptorType;
        if (p->n == p->cap) { p->cap = p->cap ? p->cap * 2 : 64; p->sets = realloc(p->sets, p->cap * sizeof *p->sets); }
        p->sets[p->n++] = s;
        out[i] = RN_TOKEN(s);
    }
    RET(VK_SUCCESS);
}
// vkFreeDescriptorSets(device, pool, count, sets)
void I_vulkan_1_dll_vkFreeDescriptorSets(CPU *c) {
    RnPool *p = PTR(A1); const uint64_t *sets = PTR(A3);
    for (uint32_t i = 0; i < (uint32_t)A2; i++) {
        RnSet *s = (RnSet *)(uintptr_t)sets[i];
        if (!s) continue;
        for (uint32_t k = 0; k < p->n; k++) if (p->sets[k] == s) { p->sets[k] = p->sets[--p->n]; break; }
        free(s);
    }
    RET(VK_SUCCESS);
}

// ---------------- updates ----------------
// (debugging) RT_RN_TABLE_TRACE=n: what the engine writes into the first n slots of its bindless texture tables, and
// every 3D image in any slot of them
static void table_trace(RnSet *s, uint32_t slot, const char *how) {
    static int n = -2;
    if (n == -2) { const char *e = getenv("RT_RN_TABLE_TRACE"); n = e ? atoi(e) : -1; }
    if (n < 0 || s->nslot < 4096) return;
    const RnSlot *d = &s->slot[slot];
    if (d->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && d->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) return;
    RnImageView *v = d->obj; RnImage *im = v ? v->image : NULL;
    bool vol = im && im->ci.imageType == VK_IMAGE_TYPE_3D;
    if (slot >= (uint32_t)n && !vol) return;
    static _Atomic int said; if (said++ >= 4000) return;
    id<MTLTexture> t = v ? RN_OBJ(id<MTLTexture>, v->tex) : nil;
    RN_LOG("table %p slot %u (%s): view %p, image %p %ux%ux%u format %d, view type %d, Metal type %lu %lux%lux%lu\n", (void *)s, slot, how, (void *)v, (void *)im,
           im ? im->ci.extent.width : 0, im ? im->ci.extent.height : 0, im ? im->ci.extent.depth : 0, im ? im->ci.format : 0, v ? v->ci.viewType : -1,
           (unsigned long)t.textureType, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.depth);
}
static void write_one(RnSet *s, uint32_t slot, VkDescriptorType t, const VkWriteDescriptorSet *w, uint32_t k) {
    RnSlot *d = &s->slot[slot];
    d->type = t;
    switch (t) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
        d->sampler = (RnSampler *)(uintptr_t)w->pImageInfo[k].sampler; break;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        d->sampler = (RnSampler *)(uintptr_t)w->pImageInfo[k].sampler;
        d->obj = (void *)(uintptr_t)w->pImageInfo[k].imageView; break;
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        d->obj = (void *)(uintptr_t)w->pImageInfo[k].imageView; break;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        d->obj = (void *)(uintptr_t)w->pTexelBufferView[k]; break;
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {   // rn_rt.m: the RnAccel, from the write's pNext
        const VkBaseInStructure *n = w->pNext;
        while (n && n->sType != VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) n = n->pNext;
        const VkWriteDescriptorSetAccelerationStructureKHR *a = (const void *)n;
        d->obj = a && k < a->accelerationStructureCount ? (void *)(uintptr_t)a->pAccelerationStructures[k] : NULL;
        break;
    }
    default:   // uniform / storage buffers, dynamic or not
        d->obj = (void *)(uintptr_t)w->pBufferInfo[k].buffer;
        d->offset = w->pBufferInfo[k].offset; d->range = w->pBufferInfo[k].range;
        if (d->obj) { RnBuffer *sb = d->obj; rn_sparse_check(sb->mtl, sb->offset + d->offset, d->range == VK_WHOLE_SIZE ? sb->size - d->offset : d->range, "a descriptor"); }
        break;
    }
}
// vkUpdateDescriptorSets(device, writeCount, VkWriteDescriptorSet*, copyCount, VkCopyDescriptorSet*)
void I_vulkan_1_dll_vkUpdateDescriptorSets(CPU *c) {
    const VkWriteDescriptorSet *ws = PTR(A2); const VkCopyDescriptorSet *cs = PTR(AN(4));
    for (uint32_t i = 0; i < (uint32_t)A1; i++) {
        const VkWriteDescriptorSet *w = &ws[i];
        RnSet *s = (RnSet *)(uintptr_t)w->dstSet;
        // a write runs on into the following bindings when it is longer than its binding (Vulkan's consecutive-binding
        // rule): slots are contiguous in binding order, so it is one run of slots
        uint32_t slot = rn_slot_of(s->layout, w->dstBinding, w->dstArrayElement, s->nslot);
        for (uint32_t k = 0; k < w->descriptorCount && slot != UINT32_MAX && slot + k < s->nslot; k++)
            { write_one(s, slot + k, w->descriptorType, w, k); table_trace(s, slot + k, "write"); }
        __atomic_store_n(&s->version, next_version(), __ATOMIC_RELEASE);
    }
    for (uint32_t i = 0; i < (uint32_t)A3; i++) {
        const VkCopyDescriptorSet *cp = &cs[i];
        RnSet *src = (RnSet *)(uintptr_t)cp->srcSet, *dst = (RnSet *)(uintptr_t)cp->dstSet;
        uint32_t a = rn_slot_of(src->layout, cp->srcBinding, cp->srcArrayElement, src->nslot);
        uint32_t b = rn_slot_of(dst->layout, cp->dstBinding, cp->dstArrayElement, dst->nslot);
        for (uint32_t k = 0; k < cp->descriptorCount && a != UINT32_MAX && b != UINT32_MAX && a + k < src->nslot && b + k < dst->nslot; k++)
            { dst->slot[b + k] = src->slot[a + k]; table_trace(dst, b + k, "copy"); }
        __atomic_store_n(&dst->version, next_version(), __ATOMIC_RELEASE);
    }
}

// ---------------- the engine's set writer ----------------
// F_140b49820(set, states, layout, values, batch): fills a freshly taken descriptor set and its constant block from a
// render program's parameters, for every draw and dispatch that needs a new set. The engine walks the parameters
// twice, builds a VkWriteDescriptorSet for each and hands the list to vkUpdateDescriptorSets, at once or (batch) a few
// sets later; here each parameter goes straight into our set. It was the most expensive function of the game's CPU time.
//   set    +0x00 the VkDescriptorSet, +0x08 its constant block's range: +0x0c offset, +0x16 flags (bit 0: mapped),
//          +0x18 VkBuffer, +0x50 the buffer's CPU address
//   layout +0x0d the constant block is not bound here, +0x18 parameter types, +0x20 their count, +0x668 a float the
//          constant block starts with, +0x66c the block's size / 16
//   values 16 bytes a parameter: up to four floats, or a pointer to the resource (+8: which view of an image)
// Left out: an image's layout (computed from 'states'), which Metal has no use for.
// RT_NATIVE_OFF=140b49820 goes back to the engine's own code.
// The default image of a parameter type: Dark Ages' F_140b48dc0. Indy's equivalent is not found yet, and nothing reaches
// this until native.txt names rn_set_write for Indy: it stops loudly rather than call a Dark Ages address.
static void F_140b48dc0(CPU *c) {
    (void)c;
    RN_LOG("default_image: Indy's engine function is not mapped yet (src/render/rn_descriptor.m)\n");
    abort();
}
#define G8(a)  (*(const uint8_t *)PTR(a))
#define G16(a) (*(const uint16_t *)PTR(a))
#define G32(a) (*(const uint32_t *)PTR(a))
#define GS32(a) ((int64_t)*(const int32_t *)PTR(a))
#define G64(a) (*(const uint64_t *)PTR(a))
enum { PARM_IMAGE = 0x4000 /* the default image */, PARM_LAST_MIP = 0x8000 /* a constant: the image's mip count - 1 */ };

static uint64_t default_image(CPU *c, uint32_t type) {
    c->rcx = type; c->rsp -= 8;   // (its return address slot)
    F_140b48dc0(c);
    return c->rax;
}
static inline RnSlot *set_slot(RnSet *s, uint32_t binding, VkDescriptorType t) {
    uint32_t i = rn_slot_of(s->layout, binding, 0, s->nslot);
    if (i == UINT32_MAX) return NULL;
    s->slot[i].type = t;
    return &s->slot[i];
}
static inline void set_buffer(RnSet *s, uint32_t binding, VkDescriptorType t, uint64_t buffer, uint64_t offset, uint64_t range) {
    RnSlot *d = set_slot(s, binding, t);
    if (!d) return;
    RnBuffer *b = PTR(buffer);
    d->obj = b; d->offset = offset; d->range = range;
    if (b) rn_sparse_check(b->mtl, b->offset + offset, range == VK_WHOLE_SIZE ? b->size - offset : range, "a descriptor");
}
static inline void put_half(uint8_t *k, uint32_t at, const float *v, int n) {
    for (int i = 0; i < n; i++) { _Float16 h = (_Float16)v[i]; memcpy(k + (at & ~1u) + 2 * i, &h, 2); }
}
static void set_write(CPU *c, uint64_t gset, uint64_t layout, uint64_t values) {
    RnSet *s = PTR(G64(gset));
    const uint32_t *types = PTR(G64(layout + 0x18));
    int32_t n = (int32_t)G32(layout + 0x20);
    uint32_t size = G16(layout + 0x66c);
    uint8_t *k = size && G64(gset + 0x50) ? PTR(G64(gset + 0x50) + GS32(gset + 0xc)) : NULL;
    if (size && !G8(layout + 0xd))
        set_buffer(s, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, G64(gset + 0x18), GS32(gset + 0xc), (uint64_t)size << 4);
    if (k) { const uint32_t mark[3] = { 0xd35cd35c, 0xd35cd35c, 0xd35cd35c }; memcpy(k, mark, 12); memcpy(k + 12, PTR(layout + 0x668), 4); }
    uint32_t at = 16, binding = 1, nflag = 0;
    uint32_t flags[128];      // boolean parameters, a bit each, after the other constants
    for (int32_t i = 0; i < n; i++, values += 16) {
        uint32_t type = types[i], t = type & 0x3fff;
        switch (t) {
        case 0x0: memcpy(k + (at & ~3u), PTR(values), 16); at += 16; break;                              // vec4
        case 0x1: at = (at + 3) & ~3u; memcpy(k + at, PTR(values), 12); at += 12; break;                 // vec3
        case 0x2: at = (at + 3) & ~3u; memcpy(k + at, PTR(values), 8); at += 8; break;                   // vec2
        case 0x3: case 0x8: case 0x9: at = (at + 3) & ~3u; memcpy(k + at, PTR(values), 4); at += 4; break;   // float, int, uint
        case 0x4: put_half(k, at, PTR(values), 4); at += 8; break;                                       // half4 .. half
        case 0x5: put_half(k, at, PTR(values), 3); at += 6; break;
        case 0x6: put_half(k, at, PTR(values), 2); at += 4; break;
        case 0x7: put_half(k, at, PTR(values), 1); at += 2; break;
        case 0xa:                                                                                        // bool
            if (nflag / 32 < 128) {
                if (!(nflag & 31)) flags[nflag / 32] = 0;
                if (*(const float *)PTR(values) != 0.0f) flags[nflag / 32] |= 1u << (nflag & 31);
            }
            nflag++; break;
        case 0xb: case 0xc: case 0xd: case 0xe: case 0xf: case 0x10: case 0x11: {                         // a sampled image
            uint64_t im = type & PARM_IMAGE ? default_image(c, t) : G64(values), desc = G64(im);
            if (type & PARM_LAST_MIP) {
                uint32_t v = (G32(desc + 0x98) - 1) & 0x3fffffff;
                at = (at + 3) & ~3u; memcpy(k + at, &v, 4); at += 4; break;
            }
            uint32_t which = G16(values + 8);
            uint64_t view = im + 0x10;
            if (G32(desc + 0x88) & 0x100)   // a list of views: the one asked for, or the image's current one
                view = G64(view) + 8 * (which & 1 ? (int64_t)(which >> 1) : GS32(G64(desc + 0xe8)));
            RnSlot *d = set_slot(s, binding++, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            if (d) d->obj = PTR(G64(view));
            break; }
        case 0x1d: case 0x1e: case 0x1f: case 0x20: case 0x24: case 0x25: case 0x26: case 0x27: {         // a storage image
            uint64_t im = type & PARM_IMAGE ? default_image(c, t) : G64(values), desc = G64(im), view = im + 0x10;
            if (G32(desc + 0x88) & 0x100) view = G64(view) + 8 * GS32(G64(desc + 0xe8));
            RnSlot *d = set_slot(s, binding++, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            if (d) d->obj = PTR(G64(view));
            break; }
        case 0x15: case 0x16: case 0x17: case 0x18: {                                                    // a sampler
            RnSlot *d = set_slot(s, binding++, VK_DESCRIPTOR_TYPE_SAMPLER);
            if (d) d->sampler = PTR(G64(G64(values)));
            break; }
        case 0x1a: {                                                                                     // a storage buffer
            uint64_t b = G64(values);
            if (b) {
                int64_t off = GS32(b + 8), len = GS32(b + 0xc);
                set_buffer(s, binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, G64(G64(b) + 0x10), off, off || len ? (uint64_t)len : VK_WHOLE_SIZE);
            }
            binding++; break; }
        case 0x1c: {                                                                                     // a uniform buffer
            uint64_t b = G64(values);
            if (b) set_buffer(s, binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, G64(b + 0x10), GS32(b + 4), VK_WHOLE_SIZE);
            binding++; break; }
        case 0x21: case 0x22: {                                                                          // a texel buffer
            RnSlot *d = set_slot(s, binding++, t == 0x21 ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
            if (d) d->obj = PTR(G64(G64(values)));
            break; }
        case 0x28: {                                                                                     // an acceleration structure
            uint64_t a = G8(0x144a86e67ull) ? G64(values) : 0;   // (ray tracing on)
            RnSlot *d = a ? set_slot(s, binding, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) : NULL;
            if (d) d->obj = PTR(G64(a + 0x1b0));
            binding++; break; }
        default: break;
        }
    }
    if (nflag) memcpy(k + ((at + 3) & ~3u), flags, MIN((nflag + 31) / 32, 128u) * 4);
    if (size) *(uint8_t *)PTR(gset + 0x16) &= ~1;
    // (a program that binds nothing has constants at most, and no set)
    if (s) __atomic_store_n(&s->version, next_version(), __ATOMIC_RELEASE);   // one for the whole set
}
void rn_set_write(CPU *c) { set_write(c, A0, A2, A3); }
