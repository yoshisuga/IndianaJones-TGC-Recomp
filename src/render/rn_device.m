// Device bring-up (the engine's renderSystem init, F_141cc350e / F_141cc38fa / F_141cc80e0 / F_141d099ae): the engine
// asks what the GPU can do, then creates its instance, device, queues and window surface. Here the answers come from
// the Metal device and what this renderer implements, and the objects the engine gets back are tokens for the
// renderer's own state (rn_gpu: the MTLDevice and its command queues; RnSurface: the window's CAMetalLayer).
//
// The engine's own requirements (its fatal errors): Vulkan 1.1; the extensions it lists at 0x142eae6d8 that are not
// vendor or ray-tracing ones; 16- and 8-bit storage buffer access; its subgroup operations and stages;
// minStorageBufferOffsetAlignment <= 16.
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include "rn_mtl.h"
#include <unistd.h>
#include "rn.h"

int rn_trace;
RnGpu rn_gpu;
static pthread_once_t gpu_once = PTHREAD_ONCE_INIT;
static void gpu_init(void) {
    rn_trace = getenv("RT_RN_TRACE") != NULL;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) { RN_LOG("no Metal device\n"); return; }
    // The renderer is Metal 4 only (rn_mtl.h). Without it the instance is refused (vkCreateInstance below)
    if (![d supportsFamily:MTLGPUFamilyMetal4]) { RN_LOG("Metal device %s has no Metal 4: the renderer needs it\n", d.name.UTF8String); return; }
    rn_gpu.mtl = RN_RETAIN(d);
    snprintf(rn_gpu.name, sizeof rn_gpu.name, "%s", d.name.UTF8String);
    rn_gpu.working_set = d.recommendedMaxWorkingSetSize;
    {   // RT_RN_VRAM_MB: the memory the engine is told the GPU has, instead of Metal's recommendation. (Telling it less
        // changes nothing by itself: id Tech 8 sizes its texture pool from its video settings: 5.2 GB of heaps at 12,
        // 8 and 6 GB alike.)
        const char *e = getenv("RT_RN_VRAM_MB");
        if (e && atoll(e) > 0) rn_gpu.working_set = (uint64_t)atoll(e) << 20;
    }
    RN_LOG("Metal device %s, memory told to the engine %.1f GiB, BC %d; ray tracing %s, sampler LOD bias %s\n", rn_gpu.name, rn_gpu.working_set / 1073741824.0,
           d.supportsBCTextureCompression, rn_rt_enabled() ? "offered" : "not offered (needs an M3 or later)", rn_lod_bias() ? "on" : "off (needs an M5 or later and macOS 26)");
}
void rn_gpu_init(void) { pthread_once(&gpu_once, gpu_init); }
#define N(a) (sizeof(a) / sizeof *(a))

// ---------------- proc addresses ----------------
// The engine's loaders (F_141cc64c0 for device commands) store the result in their function-pointer globals and give
// up on a null one: each command's entry is its native, or its trap (rn_trap.c).
void I_vulkan_1_dll_vkGetDeviceProcAddr(CPU *c) { RET(A1 ? rn_entry(PTR(A1)) : 0); }
void I_vulkan_1_dll_vkGetInstanceProcAddr(CPU *c) { RET(A1 ? rn_entry(PTR(A1)) : 0); }

// ---------------- extensions ----------------
static const char *const inst_exts[] = {
    "VK_KHR_surface", "VK_KHR_win32_surface", "VK_KHR_get_surface_capabilities2", "VK_KHR_get_physical_device_properties2",
    "VK_EXT_swapchain_colorspace",   // HDR10 (rn_frame.m): the engine wants it before it offers HDR
};
// id Tech 8's list (the extension names in the exe) minus what the renderer does not provide: AMD and NV vendor
// extensions (shader extensions, mesh shaders, ray tracing motion blur / reordering / swept spheres), opacity
// micromaps (no Metal equivalent: alpha-tested geometry is resolved in the shaders), fragment shading rate,
// full-screen exclusive and pipeline executable statistics. Vulkan 1.3 core covers the rest (descriptor indexing,
// timeline semaphores, dynamic rendering, 8/16-bit storage...). The engine stops without VK_EXT_memory_budget.
static const char *const dev_exts[] = {
    "VK_KHR_swapchain", "VK_EXT_shader_subgroup_ballot", "VK_EXT_memory_budget", "VK_EXT_memory_priority",
    "VK_EXT_subgroup_size_control", "VK_EXT_calibrated_timestamps", "VK_KHR_get_memory_requirements2",
    "VK_KHR_synchronization2", "VK_KHR_buffer_device_address",
    "VK_EXT_hdr_metadata",   // vkSetHdrMetadataEXT below: the layer's EDR metadata
    // Indy's MOTOR (id Tech 7) asks for these by name although Vulkan 1.2 / 1.3 made most of them core, and stops at
    // "Missing Vulkan device extension(s)" without them. The features behind them are answered in fill_features_chain.
    "VK_KHR_8bit_storage", "VK_KHR_16bit_storage", "VK_KHR_shader_float16_int8", "VK_EXT_descriptor_indexing",
    "VK_EXT_sampler_filter_minmax", "VK_KHR_spirv_1_4", "VK_KHR_shader_float_controls", "VK_KHR_dynamic_rendering",
    "VK_KHR_draw_indirect_count", "VK_EXT_extended_dynamic_state",
    "VK_EXT_depth_clip_enable",   // MTLDepthClipModeClip / Clamp
    "VK_EXT_robustness2",         // null descriptors: an empty argument buffer slot
};
// the standard two-call enumeration into the engine's VkExtensionProperties array
static uint32_t enum_exts(const char *const *l, uint32_t n, uint64_t pcount, uint64_t out) {
    uint32_t *count = PTR(pcount);
    if (!out) { *count = n; return VK_SUCCESS; }
    uint32_t k = *count < n ? *count : n;
    VkExtensionProperties *p = PTR(out);
    for (uint32_t i = 0; i < k; i++) { memset(&p[i], 0, sizeof *p); snprintf(p[i].extensionName, sizeof p[i].extensionName, "%s", l[i]); p[i].specVersion = 1; }
    *count = k;
    return k < n ? VK_INCOMPLETE : VK_SUCCESS;
}
// vkEnumerateInstanceExtensionProperties(layerName, count, props)
void I_vulkan_1_dll_vkEnumerateInstanceExtensionProperties(CPU *c) { RET(A0 ? VK_ERROR_LAYER_NOT_PRESENT : enum_exts(inst_exts, N(inst_exts), A1, A2)); }
// vkEnumerateDeviceExtensionProperties(physicalDevice, layerName, count, props)
// Ray tracing (Metal acceleration structures; ray queries in the shaders become Metal intersection queries through
// SPIRV-Cross; ray tracing pipelines become compute kernels that trace with intersection queries, as in DOOM Eternal's
// rn_rt.m). id Tech 8 counts these five (the table before 0x140c2f39c) and turns ray tracing, and with it Dynamic GI,
// off unless all are there (0x140c2f456: the flag at 0x144a86e67), along with the acceleration structure vertex
// buffer feature of R16G16B16_SFLOAT.
static const char *const rt_exts[] = {
    "VK_KHR_acceleration_structure", "VK_KHR_ray_tracing_pipeline", "VK_KHR_ray_query",
    "VK_KHR_deferred_host_operations", "VK_KHR_pipeline_library",
};
// The GPU is of Apple family n or later (7: M1, 8: M2, 9: M3 and M4, 10: M5). RT_RN_FAMILY=n makes it answer as a
// family n GPU would, to try the older chips' paths on a newer one.
bool rn_family(int n) {
    static int fam;
    if (!fam) {
        const char *e = getenv("RT_RN_FAMILY");
        if (e && atoi(e) > 0) fam = atoi(e);
        else {
            id<MTLDevice> d = rn_gpu.mtl ? RN_OBJ(id<MTLDevice>, rn_gpu.mtl) : MTLCreateSystemDefaultDevice();
            for (fam = 1; fam < 32 && [d supportsFamily:(MTLGPUFamily)(1001 + fam)]; fam++) {}
        }
    }
    return fam >= n;
}
// rt_game.start_check (src/game.c): the game needs hardware ray tracing (it has no picture without it on Windows
// either), which Apple GPUs have from the M3 on (family 9). An older Mac, or one without Metal 4, is told so and the
// app quits before it loads anything. (RT_RN_FAMILY=8 shows the message on a newer Mac.)
#include "host/dialog.h"
int rn_start_check(void) {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    bool metal4 = d && [d supportsFamily:MTLGPUFamilyMetal4];
    if (metal4 && rn_family(9)) return 1;
    const char *gpu = d ? d.name.UTF8String : "no Metal GPU";
    RN_LOG("this Mac's GPU (%s%s) has no hardware ray tracing: the game needs an M3 or later\n", gpu,
           metal4 ? "" : ", no Metal 4");
    char text[512];
    snprintf(text, sizeof text, "Indiana Jones and the Great Circle needs hardware ray tracing, which Apple silicon has from the M3 on. "
             "This Mac has %s.\n\nIndiana Jones and the Great Circle Recomp runs on Macs with an M3 or later chip.", gpu);
    HostAlert alert = {.style = HOST_ALERT_CRITICAL,
                       .title = "This Mac can't run Indiana Jones and the Great Circle",
                       .text = text,
                       .buttons = (const char *const[]){"Quit"},
                       .button_count = 1,
                       .bring_to_front = 1};
    host_alert(&alert);
    return 0;
}
bool rn_lod_bias(void) { if (@available(macOS 26.0, *)) return rn_family(10); return false; }
// Ray tracing is offered to the engine from the M3 on (Apple9), unless RT_RN_NO_RT: the build inputs are the engine's
// row-major transforms and, on Metal 4, buffer addresses, which the M1 and M2 do not take (Metal Feature Set Tables).
// Without it the engine's own "ray tracing supported" flag stays off and its menu does not offer it.
bool rn_rt_enabled(void) { static int on = -1; if (on < 0) on = getenv("RT_RN_NO_RT") == NULL && rn_family(9); return on; }
void I_vulkan_1_dll_vkEnumerateDeviceExtensionProperties(CPU *c) {
    if (A1) { RET(VK_ERROR_LAYER_NOT_PRESENT); return; }
    static const char *all[64]; static uint32_t n;
    if (!n) {
        for (uint32_t i = 0; i < N(dev_exts); i++) all[n++] = dev_exts[i];
        if (rn_rt_enabled()) for (uint32_t i = 0; i < N(rt_exts); i++) {
            bool dup = false; for (uint32_t k = 0; k < n; k++) dup |= !strcmp(all[k], rt_exts[i]);
            if (!dup) all[n++] = rt_exts[i];
        }
    }
    RET(enum_exts(all, n, A2, A3));
}

// ---------------- instance and physical device ----------------
// vkCreateInstance(createInfo, alloc, *instance): the token is rn_gpu (one GPU, one instance)
void I_vulkan_1_dll_vkCreateInstance(CPU *c) {
    rn_gpu_init();
    const VkInstanceCreateInfo *ci = PTR(A0);
    if (!rn_gpu.mtl) { RET(VK_ERROR_INITIALIZATION_FAILED); return; }
    const VkApplicationInfo *ai = ci->pApplicationInfo;
    RN_LOG("vkCreateInstance: '%s' / '%s', API %u.%u, %u layers, %u extensions\n",
           ai && ai->pApplicationName ? ai->pApplicationName : "", ai && ai->pEngineName ? ai->pEngineName : "",
           ai ? VK_API_VERSION_MAJOR(ai->apiVersion) : 1, ai ? VK_API_VERSION_MINOR(ai->apiVersion) : 0,
           ci->enabledLayerCount, ci->enabledExtensionCount);
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) RN_TRACE("  instance extension %s\n", ci->ppEnabledExtensionNames[i]);
    *(uint64_t *)PTR(A2) = RN_TOKEN(&rn_gpu);
    RET(VK_SUCCESS);
}
void I_vulkan_1_dll_vkDestroyInstance(CPU *c) { }
// vkEnumeratePhysicalDevices(instance, count, devices)
void I_vulkan_1_dll_vkEnumeratePhysicalDevices(CPU *c) {
    uint32_t *count = PTR(A1);
    if (!A2) { *count = 1; RET(VK_SUCCESS); return; }
    if (!*count) { RET(VK_INCOMPLETE); return; }
    *(uint64_t *)PTR(A2) = RN_TOKEN(&rn_gpu); *count = 1;
    RET(VK_SUCCESS);
}

// Apple's GPU driver: the AGX bundle Metal loaded for this GPU (AGXMetalG17X.bundle etc.), version "362.5.1"
static const char *agx_name(void) {
    static char name[64]; static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSBundle *b = [NSBundle bundleForClass:[RN_OBJ(id<MTLDevice>, rn_gpu.mtl) class]];
        NSString *v = [b objectForInfoDictionaryKey:@"CFBundleShortVersionString"];
        snprintf(name, sizeof name, "AGX %s", v.length ? v.UTF8String : "?");
    });
    return name;
}
static uint32_t agx_version(void) {
    unsigned a = 0, b = 0, c = 0; sscanf(agx_name(), "AGX %u.%u.%u", &a, &b, &c);
    return VK_MAKE_VERSION(a, b, c);
}

static void fill_props(VkPhysicalDeviceProperties *p) {
    id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    memset(p, 0, sizeof *p);
    p->apiVersion = VK_API_VERSION_1_3;   // id Tech 8 requires 1.3
    p->driverVersion = agx_version();
    p->vendorID = 0x106B;   // Apple
    p->deviceID = 1;
    p->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    snprintf(p->deviceName, sizeof p->deviceName, "%s", rn_gpu.name);
    memcpy(p->pipelineCacheUUID, "rn-metal-0000001", 16);
    VkPhysicalDeviceLimits *l = &p->limits;
    l->maxImageDimension1D = l->maxImageDimension2D = l->maxImageDimensionCube = 16384;
    l->maxImageDimension3D = 2048;
    l->maxImageArrayLayers = 2048;
    l->maxTexelBufferElements = 1u << 26;
    l->maxUniformBufferRange = 65536;
    l->maxStorageBufferRange = 1u << 30;
    l->maxPushConstantsSize = 256;
    l->maxMemoryAllocationCount = l->maxSamplerAllocationCount = 1u << 20;
    l->bufferImageGranularity = 1;
    l->sparseAddressSpaceSize = 1ull << 40;
    l->maxBoundDescriptorSets = 8;
    l->maxPerStageDescriptorSamplers = 1024;
    l->maxPerStageDescriptorUniformBuffers = l->maxPerStageDescriptorStorageBuffers = l->maxPerStageDescriptorStorageImages = 64;
    l->maxPerStageDescriptorSampledImages = 1u << 20;   // argument buffers (tier 2): id Tech 7's bindless texture table
    l->maxPerStageDescriptorInputAttachments = 8;
    l->maxPerStageResources = 1u << 20;
    l->maxDescriptorSetSamplers = 1024;
    l->maxDescriptorSetUniformBuffers = l->maxDescriptorSetStorageBuffers = l->maxDescriptorSetStorageImages = 128;
    l->maxDescriptorSetUniformBuffersDynamic = l->maxDescriptorSetStorageBuffersDynamic = 16;
    l->maxDescriptorSetSampledImages = 1u << 20;
    l->maxDescriptorSetInputAttachments = 8;
    l->maxVertexInputAttributes = l->maxVertexInputBindings = 31;
    l->maxVertexInputAttributeOffset = 2047; l->maxVertexInputBindingStride = 2048;
    l->maxVertexOutputComponents = l->maxFragmentInputComponents = 124;
    l->maxFragmentOutputAttachments = l->maxColorAttachments = 8;
    l->maxFragmentDualSrcAttachments = 1;
    l->maxFragmentCombinedOutputResources = 64;
    l->maxComputeSharedMemorySize = (uint32_t)d.maxThreadgroupMemoryLength;
    l->maxComputeWorkGroupCount[0] = l->maxComputeWorkGroupCount[1] = l->maxComputeWorkGroupCount[2] = 65535;
    l->maxComputeWorkGroupInvocations = 1024;
    l->maxComputeWorkGroupSize[0] = l->maxComputeWorkGroupSize[1] = 1024; l->maxComputeWorkGroupSize[2] = 64;
    l->subPixelPrecisionBits = l->subTexelPrecisionBits = l->mipmapPrecisionBits = 8;
    l->maxDrawIndexedIndexValue = UINT32_MAX;
    l->maxDrawIndirectCount = 1u << 30;
    l->maxSamplerLodBias = 16; l->maxSamplerAnisotropy = 16;
    l->maxViewports = 16;
    l->maxViewportDimensions[0] = l->maxViewportDimensions[1] = 16384;
    l->viewportBoundsRange[0] = -32768; l->viewportBoundsRange[1] = 32767;
    l->viewportSubPixelBits = 8;
    l->minMemoryMapAlignment = 64;
    l->minTexelBufferOffsetAlignment = l->minUniformBufferOffsetAlignment = l->minStorageBufferOffsetAlignment = 16;
    l->minTexelOffset = l->minTexelGatherOffset = -8; l->maxTexelOffset = l->maxTexelGatherOffset = 7;
    l->minInterpolationOffset = -0.5f; l->maxInterpolationOffset = 0.4375f; l->subPixelInterpolationOffsetBits = 4;
    l->maxFramebufferWidth = l->maxFramebufferHeight = 16384; l->maxFramebufferLayers = 2048;
    l->framebufferColorSampleCounts = l->framebufferDepthSampleCounts = l->framebufferStencilSampleCounts =
    l->framebufferNoAttachmentsSampleCounts = l->sampledImageColorSampleCounts = l->sampledImageIntegerSampleCounts =
    l->sampledImageDepthSampleCounts = l->sampledImageStencilSampleCounts = l->storageImageSampleCounts =
        VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
    l->maxSampleMaskWords = 1;
    l->timestampComputeAndGraphics = VK_TRUE;
    l->timestampPeriod = 1.0f;   // the renderer writes GPU timestamps in nanoseconds
    l->maxClipDistances = l->maxCombinedClipAndCullDistances = 8;
    l->discreteQueuePriorities = 2;
    l->pointSizeRange[0] = 1; l->pointSizeRange[1] = 511; l->pointSizeGranularity = 1;
    l->lineWidthRange[0] = l->lineWidthRange[1] = 1;
    l->standardSampleLocations = VK_TRUE;
    l->optimalBufferCopyOffsetAlignment = l->optimalBufferCopyRowPitchAlignment = 16;
    l->nonCoherentAtomSize = 64;
}
// vkGetPhysicalDeviceProperties(physicalDevice, props)
void I_vulkan_1_dll_vkGetPhysicalDeviceProperties(CPU *c) { fill_props(PTR(A1)); }
// The ray tracing stages run as compute kernels (rn_rt.m), which have SIMD groups, so subgroup operations work in
// them. Indy's MOTOR requires raygen, any-hit, closest-hit and miss here ("required subgroup RT stages").
static VkShaderStageFlags rn_subgroup_rt_stages(void) {
    if (!rn_rt_enabled()) return 0;
    return VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR
         | VK_SHADER_STAGE_MISS_BIT_KHR;
}

typedef struct { VkStructureType sType; void *pNext; } Chain;
static void fill_props_chain(void *next) {
    for (Chain *s = next; s; s = s->pNext) switch (s->sType) {
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR: {
        VkPhysicalDeviceRayTracingPipelinePropertiesKHR *p = (void *)s;
        p->shaderGroupHandleSize = 32; p->maxRayRecursionDepth = 1; p->maxShaderGroupStride = 4096;
        p->shaderGroupBaseAlignment = 64; p->shaderGroupHandleCaptureReplaySize = 32; p->maxRayDispatchInvocationCount = 1u << 30;
        p->shaderGroupHandleAlignment = 32; p->maxRayHitAttributeSize = 32;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR: {
        VkPhysicalDeviceAccelerationStructurePropertiesKHR *p = (void *)s;
        p->maxGeometryCount = 1u << 24; p->maxInstanceCount = 1u << 24; p->maxPrimitiveCount = 1u << 29;
        p->maxPerStageDescriptorAccelerationStructures = p->maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 16;
        p->maxDescriptorSetAccelerationStructures = p->maxDescriptorSetUpdateAfterBindAccelerationStructures = 16;
        p->minAccelerationStructureScratchOffsetAlignment = 256;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: {
        VkPhysicalDeviceDriverProperties *p = (void *)s;
        p->driverID = VK_DRIVER_ID_MOLTENVK;   // nearest registered ID for "on Metal"; nothing vendor-specific follows from it
        snprintf(p->driverName, sizeof p->driverName, "Apple");           // the performance overlay: the line under the API
        snprintf(p->driverInfo, sizeof p->driverInfo, "%s", agx_name());  // and "Driver %s"
        p->conformanceVersion = (VkConformanceVersion){1, 2, 0, 0};
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: {
        VkPhysicalDeviceSubgroupProperties *p = (void *)s;
        p->subgroupSize = 32;   // Apple GPUs: 32-wide SIMD groups (MSL simd_* functions)
        p->supportedStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rn_subgroup_rt_stages();
        p->supportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                 VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                 VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
        p->quadOperationsInAllStages = VK_FALSE;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES: {
        VkPhysicalDeviceDescriptorIndexingProperties *p = (void *)s;
        uint32_t big = 1u << 20;
        p->maxUpdateAfterBindDescriptorsInAllPools = big;
        p->shaderSampledImageArrayNonUniformIndexingNative = p->shaderStorageBufferArrayNonUniformIndexingNative = VK_TRUE;
        p->maxPerStageDescriptorUpdateAfterBindSamplers = 1024;
        p->maxPerStageDescriptorUpdateAfterBindUniformBuffers = p->maxPerStageDescriptorUpdateAfterBindStorageBuffers = 64;
        p->maxPerStageDescriptorUpdateAfterBindSampledImages = big;
        p->maxPerStageDescriptorUpdateAfterBindStorageImages = 64;
        p->maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
        p->maxPerStageUpdateAfterBindResources = big;
        p->maxDescriptorSetUpdateAfterBindSamplers = 1024;
        p->maxDescriptorSetUpdateAfterBindUniformBuffers = p->maxDescriptorSetUpdateAfterBindStorageBuffers = 128;
        p->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = p->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
        p->maxDescriptorSetUpdateAfterBindSampledImages = big;
        p->maxDescriptorSetUpdateAfterBindStorageImages = 128;
        p->maxDescriptorSetUpdateAfterBindInputAttachments = 8;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR:
        ((VkPhysicalDevicePushDescriptorPropertiesKHR *)s)->maxPushDescriptors = 32; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: {
        VkPhysicalDeviceFloatControlsProperties *p = (void *)s;
        p->denormBehaviorIndependence = p->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
        p->shaderSignedZeroInfNanPreserveFloat16 = p->shaderSignedZeroInfNanPreserveFloat32 = VK_TRUE;
        p->shaderRoundingModeRTEFloat16 = p->shaderRoundingModeRTEFloat32 = VK_TRUE;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES:
        ((VkPhysicalDeviceMaintenance3Properties *)s)->maxPerSetDescriptors = 1u << 20;
        ((VkPhysicalDeviceMaintenance3Properties *)s)->maxMemoryAllocationSize = rn_gpu.working_set;
        break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES:
        memcpy(((VkPhysicalDeviceIDProperties *)s)->deviceUUID, "rn-apple-gpu-001", 16);
        memcpy(((VkPhysicalDeviceIDProperties *)s)->driverUUID, "rn-metal-driver1", 16);
        break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: {
        VkPhysicalDeviceVulkan11Properties *p = (void *)s;
        memcpy(p->deviceUUID, "rn-apple-gpu-001", 16);
        memcpy(p->driverUUID, "rn-metal-driver1", 16);
        p->subgroupSize = 32;
        p->subgroupSupportedStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rn_subgroup_rt_stages();
        p->subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
            VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
        p->pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
        p->maxMultiviewViewCount = 8; p->maxMultiviewInstanceIndex = 1u << 27;
        p->maxPerSetDescriptors = 1u << 20;
        p->maxMemoryAllocationSize = rn_gpu.working_set;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: {
        VkPhysicalDeviceVulkan12Properties *p = (void *)s;
        p->driverID = VK_DRIVER_ID_MOLTENVK;
        snprintf(p->driverName, sizeof p->driverName, "Apple");
        snprintf(p->driverInfo, sizeof p->driverInfo, "%s", agx_name());
        p->conformanceVersion = (VkConformanceVersion){1, 3, 0, 0};
        p->denormBehaviorIndependence = p->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
        p->shaderSignedZeroInfNanPreserveFloat16 = p->shaderSignedZeroInfNanPreserveFloat32 = VK_TRUE;
        p->shaderRoundingModeRTEFloat16 = p->shaderRoundingModeRTEFloat32 = VK_TRUE;
        uint32_t big = 1u << 20;
        p->maxUpdateAfterBindDescriptorsInAllPools = big;
        p->shaderSampledImageArrayNonUniformIndexingNative = p->shaderStorageBufferArrayNonUniformIndexingNative = VK_TRUE;
        p->shaderStorageImageArrayNonUniformIndexingNative = p->shaderUniformBufferArrayNonUniformIndexingNative = VK_TRUE;
        p->maxPerStageDescriptorUpdateAfterBindSamplers = 1024;
        p->maxPerStageDescriptorUpdateAfterBindUniformBuffers = p->maxPerStageDescriptorUpdateAfterBindStorageBuffers = big;
        p->maxPerStageDescriptorUpdateAfterBindSampledImages = p->maxPerStageDescriptorUpdateAfterBindStorageImages = big;
        p->maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
        p->maxPerStageUpdateAfterBindResources = big;
        p->maxDescriptorSetUpdateAfterBindSamplers = 1024;
        p->maxDescriptorSetUpdateAfterBindUniformBuffers = p->maxDescriptorSetUpdateAfterBindStorageBuffers = big;
        p->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = p->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
        p->maxDescriptorSetUpdateAfterBindSampledImages = p->maxDescriptorSetUpdateAfterBindStorageImages = big;
        p->maxDescriptorSetUpdateAfterBindInputAttachments = 8;
        p->supportedDepthResolveModes = p->supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        p->independentResolveNone = p->independentResolve = VK_TRUE;
        p->filterMinmaxSingleComponentFormats = VK_TRUE; p->filterMinmaxImageComponentMapping = VK_FALSE;
        p->maxTimelineSemaphoreValueDifference = UINT64_MAX;
        p->framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES: {
        VkPhysicalDeviceVulkan13Properties *p = (void *)s;
        p->minSubgroupSize = p->maxSubgroupSize = 32;
        p->maxComputeWorkgroupSubgroups = 32;
        p->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
        p->maxInlineUniformBlockSize = 4096; p->maxPerStageDescriptorInlineUniformBlocks = 8;
        p->maxDescriptorSetInlineUniformBlocks = 8; p->maxInlineUniformTotalSize = 65536;
        p->storageTexelBufferOffsetAlignmentBytes = p->uniformTexelBufferOffsetAlignmentBytes = 16;
        p->storageTexelBufferOffsetSingleTexelAlignment = p->uniformTexelBufferOffsetSingleTexelAlignment = VK_TRUE;
        p->maxBufferSize = rn_gpu.working_set;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: {
        VkPhysicalDeviceSubgroupSizeControlProperties *p = (void *)s;
        p->minSubgroupSize = p->maxSubgroupSize = 32; p->maxComputeWorkgroupSubgroups = 32;
        p->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES:
        ((VkPhysicalDeviceMaintenance4Properties *)s)->maxBufferSize = rn_gpu.working_set; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES:
        ((VkPhysicalDeviceTimelineSemaphoreProperties *)s)->maxTimelineSemaphoreValueDifference = UINT64_MAX; break;
    default: RN_LOG("properties2: struct type %d left as the engine gave it\n", s->sType); break;
    }
}
// vkGetPhysicalDeviceProperties2(physicalDevice, VkPhysicalDeviceProperties2*)
void I_vulkan_1_dll_vkGetPhysicalDeviceProperties2(CPU *c) {
    VkPhysicalDeviceProperties2 *p = PTR(A1);
    fill_props(&p->properties);
    fill_props_chain(p->pNext);
}

static void fill_features(VkPhysicalDeviceFeatures *f) {
    memset(f, 0, sizeof *f);
    f->fullDrawIndexUint32 = f->imageCubeArray = f->independentBlend = f->sampleRateShading = f->dualSrcBlend = VK_TRUE;
    f->multiDrawIndirect = f->drawIndirectFirstInstance = f->depthClamp = f->depthBiasClamp = f->fillModeNonSolid = VK_TRUE;
    f->samplerAnisotropy = f->textureCompressionBC = f->occlusionQueryPrecise = VK_TRUE;
    f->vertexPipelineStoresAndAtomics = f->fragmentStoresAndAtomics = VK_TRUE;
    f->shaderImageGatherExtended = f->shaderStorageImageExtendedFormats = f->shaderStorageImageWriteWithoutFormat = VK_TRUE;
    f->shaderUniformBufferArrayDynamicIndexing = f->shaderSampledImageArrayDynamicIndexing = VK_TRUE;
    f->shaderStorageBufferArrayDynamicIndexing = f->shaderStorageImageArrayDynamicIndexing = VK_TRUE;
    f->shaderClipDistance = f->shaderInt64 = f->shaderInt16 = f->shaderResourceMinLod = VK_TRUE;
    f->variableMultisampleRate = f->inheritedQueries = VK_TRUE;
    // sparse buffers (rn_resource.m binds their pages); sparse images are not implemented, so not offered
    f->sparseBinding = f->sparseResidencyBuffer = VK_TRUE;
    // not offered: geometry / tessellation shaders, depth bounds, logic ops, wide lines, float64, cull distances,
    // pipeline statistics, sparse image residency
}
static void fill_features_chain(void *next) {
    for (Chain *s = next; s; s = s->pNext) switch (s->sType) {
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
        VkPhysicalDeviceDescriptorIndexingFeatures *f = (void *)s;
        f->shaderSampledImageArrayNonUniformIndexing = f->shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
        f->shaderUniformTexelBufferArrayDynamicIndexing = f->shaderStorageTexelBufferArrayDynamicIndexing = VK_TRUE;
        f->descriptorBindingSampledImageUpdateAfterBind = f->descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
        f->descriptorBindingUpdateUnusedWhilePending = f->descriptorBindingPartiallyBound = VK_TRUE;
        f->descriptorBindingVariableDescriptorCount = f->runtimeDescriptorArray = VK_TRUE;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
        ((VkPhysicalDeviceShaderFloat16Int8Features *)s)->shaderFloat16 = VK_TRUE;
        ((VkPhysicalDeviceShaderFloat16Int8Features *)s)->shaderInt8 = VK_TRUE;
        break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
        VkPhysicalDevice16BitStorageFeatures *f = (void *)s;
        f->storageBuffer16BitAccess = f->uniformAndStorageBuffer16BitAccess = f->storagePushConstant16 = VK_TRUE;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
        VkPhysicalDevice8BitStorageFeatures *f = (void *)s;
        f->storageBuffer8BitAccess = f->uniformAndStorageBuffer8BitAccess = f->storagePushConstant8 = VK_TRUE;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT:
        ((VkPhysicalDeviceMemoryPriorityFeaturesEXT *)s)->memoryPriority = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR:
        ((VkPhysicalDeviceAccelerationStructureFeaturesKHR *)s)->accelerationStructure = rn_rt_enabled(); break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR:
        ((VkPhysicalDeviceRayTracingPipelineFeaturesKHR *)s)->rayTracingPipeline = rn_rt_enabled();
        ((VkPhysicalDeviceRayTracingPipelineFeaturesKHR *)s)->rayTraversalPrimitiveCulling = rn_rt_enabled(); break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
        ((VkPhysicalDeviceBufferDeviceAddressFeatures *)s)->bufferDeviceAddress = VK_TRUE; break;   // required by id Tech 8
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
        VkPhysicalDeviceVulkan11Features *f = (void *)s;
        f->storageBuffer16BitAccess = f->uniformAndStorageBuffer16BitAccess = f->storagePushConstant16 = VK_TRUE;
        f->shaderDrawParameters = VK_TRUE;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
        VkPhysicalDeviceVulkan12Features *f = (void *)s;
        f->drawIndirectCount = f->storageBuffer8BitAccess = f->uniformAndStorageBuffer8BitAccess = VK_TRUE;
        f->storagePushConstant8 = f->shaderFloat16 = f->shaderInt8 = VK_TRUE;
        f->descriptorIndexing = f->shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        f->shaderStorageBufferArrayNonUniformIndexing = f->shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
        f->shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
        f->shaderUniformTexelBufferArrayDynamicIndexing = f->shaderStorageTexelBufferArrayDynamicIndexing = VK_TRUE;
        f->descriptorBindingSampledImageUpdateAfterBind = f->descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
        f->descriptorBindingStorageImageUpdateAfterBind = f->descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
        f->descriptorBindingUniformTexelBufferUpdateAfterBind = f->descriptorBindingStorageTexelBufferUpdateAfterBind = VK_TRUE;
        f->descriptorBindingUpdateUnusedWhilePending = f->descriptorBindingPartiallyBound = VK_TRUE;
        f->descriptorBindingVariableDescriptorCount = f->runtimeDescriptorArray = VK_TRUE;
        f->samplerMirrorClampToEdge = f->scalarBlockLayout = f->imagelessFramebuffer = VK_TRUE;
        f->uniformBufferStandardLayout = f->shaderSubgroupExtendedTypes = f->separateDepthStencilLayouts = VK_TRUE;
        f->hostQueryReset = f->timelineSemaphore = f->bufferDeviceAddress = VK_TRUE;
        f->vulkanMemoryModel = f->vulkanMemoryModelDeviceScope = VK_TRUE;
        f->shaderOutputViewportIndex = f->shaderOutputLayer = f->subgroupBroadcastDynamicId = VK_TRUE;
        f->samplerFilterMinmax = VK_TRUE;   // (MTLSamplerDescriptor.reductionMode, rn_image.m)
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
        VkPhysicalDeviceVulkan13Features *f = (void *)s;
        f->robustImageAccess = f->inlineUniformBlock = f->pipelineCreationCacheControl = VK_TRUE;
        f->shaderDemoteToHelperInvocation = f->shaderTerminateInvocation = VK_TRUE;
        f->subgroupSizeControl = f->computeFullSubgroups = f->synchronization2 = VK_TRUE;
        f->shaderZeroInitializeWorkgroupMemory = f->dynamicRendering = VK_TRUE;
        f->shaderIntegerDotProduct = f->maintenance4 = VK_TRUE;
        break; }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
        ((VkPhysicalDeviceTimelineSemaphoreFeatures *)s)->timelineSemaphore = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
        ((VkPhysicalDeviceSynchronization2Features *)s)->synchronization2 = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES:
        ((VkPhysicalDeviceMaintenance4Features *)s)->maintenance4 = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
        ((VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures *)s)->separateDepthStencilLayouts = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
        ((VkPhysicalDeviceSubgroupSizeControlFeatures *)s)->subgroupSizeControl = VK_TRUE;
        ((VkPhysicalDeviceSubgroupSizeControlFeatures *)s)->computeFullSubgroups = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR:
        ((VkPhysicalDeviceRayQueryFeaturesKHR *)s)->rayQuery = rn_rt_enabled(); break;
    // Indy's MOTOR asks for these four as well
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
        ((VkPhysicalDeviceDynamicRenderingFeatures *)s)->dynamicRendering = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT:
        ((VkPhysicalDeviceExtendedDynamicStateFeaturesEXT *)s)->extendedDynamicState = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT:
        ((VkPhysicalDeviceDepthClipEnableFeaturesEXT *)s)->depthClipEnable = VK_TRUE; break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT:
        // nullDescriptor only: robust buffer access 2 (bounds-checked loads) is not something Metal promises
        ((VkPhysicalDeviceRobustness2FeaturesEXT *)s)->nullDescriptor = VK_TRUE; break;
    default: RN_LOG("features2: struct type %d left as the engine gave it\n", s->sType); break;
    }
}
// vkGetPhysicalDeviceFeatures2(physicalDevice, VkPhysicalDeviceFeatures2*)
void I_vulkan_1_dll_vkGetPhysicalDeviceFeatures2(CPU *c) {
    VkPhysicalDeviceFeatures2 *f = PTR(A1);
    fill_features(&f->features);
    fill_features_chain(f->pNext);
}

// vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, count, props): a family that does everything, and a family
// that only transfers, as desktop GPUs have. The engine's upload staging (0x149a1e988) has two command rings, and it
// only uses the second when a transfer-only family exists (its index, 0x144a86d68, is -1 otherwise). With one ring the
// render thread's uploads and the main thread's share it: a burst of 4,094 buffer updates from the main thread behind
// an upload the render thread had reserved and not yet filled left both threads waiting for a free command for good
// (the intro video froze). Every queue is the same MTLCommandQueue underneath. RT_RN_ONE_FAMILY=1: the one family alone.
static bool one_family(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_ONE_FAMILY") != NULL; return v; }
void I_vulkan_1_dll_vkGetPhysicalDeviceQueueFamilyProperties(CPU *c) {
    uint32_t *count = PTR(A1), n = one_family() ? 1 : 2;
    if (!A2) { *count = n; return; }
    VkQueueFamilyProperties *q = PTR(A2);
    if (*count < n) n = *count;
    for (uint32_t i = 0; i < n; i++) {
        // sparse binding on the family that does everything: vkQueueBindSparse binds buffer pages (rn_resource.m,
        // Metal 4 placement sparse buffers). Indy's MOTOR will not create a device without a family that has it.
        q[i].queueFlags = i ? VK_QUEUE_TRANSFER_BIT
                            : VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
        q[i].queueCount = i ? 1 : RN_QUEUES - 1;
        q[i].timestampValidBits = 64;
        q[i].minImageTransferGranularity = (VkExtent3D){1, 1, 1};
    }
    *count = n;
}
// vkGetPhysicalDeviceMemoryProperties(physicalDevice, props)
void I_vulkan_1_dll_vkGetPhysicalDeviceMemoryProperties(CPU *c) {
    VkPhysicalDeviceMemoryProperties *m = PTR(A1);
    memset(m, 0, sizeof *m);
    m->memoryHeapCount = 1;
    m->memoryHeaps[0] = (VkMemoryHeap){rn_gpu.working_set, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    m->memoryTypeCount = RN_MEM_TYPES;
    m->memoryTypes[RN_MEM_PRIVATE] = (VkMemoryType){VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
    m->memoryTypes[RN_MEM_SHARED] = (VkMemoryType){VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0};
    m->memoryTypes[RN_MEM_CACHED] = (VkMemoryType){VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0};
}
// vkGetPhysicalDeviceMemoryProperties2(physicalDevice, VkPhysicalDeviceMemoryProperties2*): the same types, and the
// budget id Tech 8 requires (VK_EXT_memory_budget): the GPU's working set, and what Metal has allocated of it
void I_vulkan_1_dll_vkGetPhysicalDeviceMemoryProperties2(CPU *c) {
    VkPhysicalDeviceMemoryProperties2 *p = PTR(A1);
    I_vulkan_1_dll_vkGetPhysicalDeviceMemoryProperties(&(CPU){ .rcx = A0, .rdx = G(&p->memoryProperties) });
    for (Chain *s = p->pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT *b = (void *)s;
            memset(b->heapBudget, 0, sizeof b->heapBudget); memset(b->heapUsage, 0, sizeof b->heapUsage);
            b->heapBudget[0] = rn_gpu.working_set;
            b->heapUsage[0] = RN_OBJ(id<MTLDevice>, rn_gpu.mtl).currentAllocatedSize;
        }
}
void I_vulkan_1_dll_vkGetPhysicalDeviceMemoryProperties2KHR(CPU *c) { I_vulkan_1_dll_vkGetPhysicalDeviceMemoryProperties2(c); }
// vkGetPhysicalDeviceFormatProperties(physicalDevice, format, props)
void I_vulkan_1_dll_vkGetPhysicalDeviceFormatProperties(CPU *c) {
    VkFormat f = (VkFormat)(uint32_t)A1;
    VkFormatProperties *p = PTR(A2);
    p->linearTilingFeatures = rn_format_features(f, 0);
    p->optimalTilingFeatures = rn_format_features(f, 1);
    p->bufferFeatures = rn_buffer_format_features(f);
    if (rn_rt_enabled() && (f == 91 || f == 97 || f == 103 || f == 106 || f == 83))
        p->bufferFeatures |= 0x20000000; // VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR
}
void I_vulkan_1_dll_vkGetPhysicalDeviceFormatProperties2KHR(CPU *c) {
    VkFormat f = (VkFormat)(uint32_t)A1;
    VkFormatProperties *p = &((VkFormatProperties2 *)PTR(A2))->formatProperties;
    p->linearTilingFeatures = rn_format_features(f, 0);
    p->optimalTilingFeatures = rn_format_features(f, 1);
    p->bufferFeatures = rn_buffer_format_features(f);
    if (rn_rt_enabled() && (f == 91 || f == 97 || f == 103 || f == 106 || f == 83))
        p->bufferFeatures |= 0x20000000; // VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR
}

// ---------------- the window ----------------
extern uint64_t rt_last_surface_hwnd;          // rn_host.c: gamepad and scripted input go to this window
void *rt_window_metal_layer(uint64_t hwnd);    // framework window.c: the HWND's CAMetalLayer
// VkWin32SurfaceCreateInfoKHR (vulkan_win32.h needs windows.h): sType +0, pNext +8, flags +16, hinstance +24, hwnd +32
typedef struct { VkStructureType sType; const void *pNext; VkFlags flags; void *hinstance, *hwnd; } Win32SurfaceInfo;
// vkCreateWin32SurfaceKHR(instance, VkWin32SurfaceCreateInfoKHR*, alloc, *surface)
void I_vulkan_1_dll_vkCreateWin32SurfaceKHR(CPU *c) {
    const Win32SurfaceInfo *ci = PTR(A1);
    uint64_t hwnd = (uint64_t)(uintptr_t)ci->hwnd;
    void *layer = rt_window_metal_layer(hwnd);
    if (!layer) { RN_LOG("vkCreateWin32SurfaceKHR: no CAMetalLayer for HWND 0x%llx\n", (unsigned long long)hwnd); RET(VK_ERROR_INITIALIZATION_FAILED); return; }
    RnSurface *s = calloc(1, sizeof *s);
    s->hwnd = hwnd; s->layer = layer;
    ((__bridge CAMetalLayer *)layer).device = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    rt_last_surface_hwnd = hwnd;
    *(uint64_t *)PTR(A3) = RN_TOKEN(s);
    RN_LOG("surface: HWND 0x%llx -> CAMetalLayer\n", (unsigned long long)hwnd);
    RET(VK_SUCCESS);
}
// vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, family, surface, *supported)
void I_vulkan_1_dll_vkGetPhysicalDeviceSurfaceSupportKHR(CPU *c) { *(VkBool32 *)PTR(A3) = VK_TRUE; RET(VK_SUCCESS); }
static void surface_caps(const RnSurface *s, VkSurfaceCapabilitiesKHR *p) {
    (void)s;
    memset(p, 0, sizeof *p);
    p->minImageCount = 2; p->maxImageCount = 3;
    // "the swap chain decides": the engine then makes it its own render size (it requires currentExtent to equal the
    // window size otherwise, 140c9fb47); Core Animation scales the layer's drawable to the window
    p->currentExtent = (VkExtent2D){0xffffffffu, 0xffffffffu};
    p->minImageExtent = (VkExtent2D){1, 1};
    p->maxImageExtent = (VkExtent2D){16384, 16384};
    p->maxImageArrayLayers = 1;
    p->supportedTransforms = p->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    p->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    p->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
}
// vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, *caps)
void I_vulkan_1_dll_vkGetPhysicalDeviceSurfaceCapabilitiesKHR(CPU *c) { surface_caps(PTR(A1), PTR(A2)); RET(VK_SUCCESS); }
// vkGetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, VkPhysicalDeviceSurfaceInfo2KHR*, VkSurfaceCapabilities2KHR*)
void I_vulkan_1_dll_vkGetPhysicalDeviceSurfaceCapabilities2KHR(CPU *c) {
    const VkPhysicalDeviceSurfaceInfo2KHR *si = PTR(A1);
    surface_caps((const RnSurface *)(uintptr_t)si->surface, &((VkSurfaceCapabilities2KHR *)PTR(A2))->surfaceCapabilities);
    RET(VK_SUCCESS);
}
// vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, count, formats)
void I_vulkan_1_dll_vkGetPhysicalDeviceSurfaceFormatsKHR(CPU *c) {
    static const VkSurfaceFormatKHR fmts[] = {
        {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
        {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT},
    };
    uint32_t *count = PTR(A2), n = N(fmts);
    if (!A3) { *count = n; RET(VK_SUCCESS); return; }
    uint32_t k = *count < n ? *count : n;
    memcpy(PTR(A3), fmts, k * sizeof *fmts); *count = k;
    RET(k < n ? VK_INCOMPLETE : VK_SUCCESS);
}
// vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, count, modes): vsync, no vsync, adaptive
void I_vulkan_1_dll_vkGetPhysicalDeviceSurfacePresentModesKHR(CPU *c) {
    static const VkPresentModeKHR modes[] = {VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_FIFO_RELAXED_KHR};
    uint32_t *count = PTR(A2), n = N(modes);
    if (!A3) { *count = n; RET(VK_SUCCESS); return; }
    uint32_t k = *count < n ? *count : n;
    memcpy(PTR(A3), modes, k * sizeof *modes); *count = k;
    RET(k < n ? VK_INCOMPLETE : VK_SUCCESS);
}

// ---------------- device and queues ----------------
// vkCreateDevice(physicalDevice, VkDeviceCreateInfo*, alloc, *device): one MTLCommandQueue per queue the engine asks for
// test runs: RT_RN_EXIT_AFTER=<seconds> ends the process that long after the device is made (the game's own exit,
// not a kill from outside that may not land)
static void *exit_after(void *arg) {
    sleep((unsigned)(uintptr_t)arg);
    RN_LOG("RT_RN_EXIT_AFTER: %u s, exiting\n", (unsigned)(uintptr_t)arg);
    _exit(0);
}
void I_vulkan_1_dll_vkCreateDevice(CPU *c) {
    const VkDeviceCreateInfo *ci = PTR(A1);
    {
        static int started; const char *ea = getenv("RT_RN_EXIT_AFTER");
        if (ea && atoi(ea) > 0 && !started++) { pthread_t t; pthread_create(&t, NULL, exit_after, (void *)(uintptr_t)atoi(ea)); pthread_detach(t); }
    }
    id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    uint32_t nq = 0;
    for (uint32_t i = 0; i < ci->queueCreateInfoCount; i++) nq += ci->pQueueCreateInfos[i].queueCount;
    for (uint32_t i = 0; i < RN_QUEUES; i++) if (!rn_gpu.queues[i].mtl) {
        id<MTLCommandQueue> q = [d newCommandQueueWithMaxCommandBufferCount:256];
        q.label = [NSString stringWithFormat:@"engine queue %u", i];
        rn_gpu.queues[i].mtl = RN_RETAIN(q); rn_gpu.queues[i].index = i;
    }
    rn_mtl_init();
    RN_LOG("vkCreateDevice: %u queues, %u extensions\n", nq, ci->enabledExtensionCount);
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) RN_LOG("  device extension %s\n", ci->ppEnabledExtensionNames[i]);
    rn_gpu.device_created = true;
    *(uint64_t *)PTR(A3) = RN_TOKEN(&rn_gpu);
    RET(VK_SUCCESS);
}
void I_vulkan_1_dll_vkDestroyDevice(CPU *c) { }
// vkGetDeviceQueue(device, family, index, *queue)
void I_vulkan_1_dll_vkGetDeviceQueue(CPU *c) {
    uint32_t i = A1 ? RN_QUEUES - 1 : (uint32_t)A2;   // the transfer-only family's one queue is the last
    *(uint64_t *)PTR(A3) = i < RN_QUEUES ? RN_TOKEN(&rn_gpu.queues[i]) : 0;
}

// ---------------- residency ----------------
// Every texture, heap and buffer the renderer allocates is in a residency set attached to the engine's queues, so a
// shader can reach any of them through an argument buffer (the engine's bindless texture table has tens of thousands)
// without a useResource per draw. Changes are committed once per command buffer opened (rn_resident_commit).
//
// There are RESIDENT_SETS of them, filled evenly, because of how macOS's GPU driver (IOGPUFamily) prepares a set that
// isn't ready: it asks the kernel for the set's whole size, also when most of it is in memory already. With everything
// in one set of 6 to 8 GB that comes to more than a 16 GB Mac may hold, so the driver throws out all that is idle, the
// set with it, and the next command buffer starts over. It stays that way until the game quits: every command buffer
// waits 1 to 3 ms for its start ("FAILED To Free" in the system log, some 1,800 a second). A set of 0.5 GB always fits.
// A queue takes 32 sets; the display layer's is one of them. RT_RN_ONE_SET=1 goes back to a single one.
enum { RESIDENT_SETS = 16 };
static id<MTLResidencySet> resident[RESIDENT_SETS];
static uint64_t resident_size[RESIDENT_SETS];   // bytes in each
static bool resident_changed[RESIDENT_SETS];    // since its last commit
static int resident_sets;                       // in use (0: not made yet)
static CFMutableDictionaryRef resident_in;      // allocation -> its size (a multiple of 16) | its set
static pthread_mutex_t resident_mu = PTHREAD_MUTEX_INITIALIZER;
static bool resident_dirty;
static void resident_init(void) {
    if (resident_sets) return;
    const char *one = getenv("RT_RN_ONE_SET");
    int want = one && *one == '1' ? 1 : RESIDENT_SETS;
    resident_in = CFDictionaryCreateMutable(NULL, 0, NULL, NULL);   // (plain pointers: the sets hold the allocations)
    rn_mtl_init();   // (the device's queues exist by now)
    for (int k = 0; k < want; k++) {
        MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
        d.label = [NSString stringWithFormat:@"engine resources %d", k];
        d.initialCapacity = 16384 / want;
        NSError *err = nil;
        id<MTLResidencySet> set = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newResidencySetWithDescriptor:d error:&err];
        if (!set) { RN_LOG("residency set: %s\n", err.localizedDescription.UTF8String); break; }
        for (int i = 0; i < RN_QUEUES; i++) if (rn_gpu.queues[i].mtl) [RN_OBJ(id<MTLCommandQueue>, rn_gpu.queues[i].mtl) addResidencySet:set];
        rn_mtl_residency((__bridge void *)set);
        resident[resident_sets++] = set;
    }
    RN_LOG("residency sets: %d\n", resident_sets);
}
void rn_resident(void *allocation, bool add) {
    if (!allocation) return;
    pthread_mutex_lock(&resident_mu);
    resident_init();
    if (!resident_sets) { pthread_mutex_unlock(&resident_mu); return; }
    id<MTLAllocation> a = RN_OBJ(id<MTLAllocation>, allocation);
    const void *at = NULL;
    bool known = CFDictionaryGetValueIfPresent(resident_in, allocation, &at);
    int k = (int)((uintptr_t)at & 15);
    if (add) {
        if (!known) {
            for (int i = k = 0; i < resident_sets; i++) if (resident_size[i] < resident_size[k]) k = i;
            uint64_t size = a.allocatedSize & ~15ull;
            resident_size[k] += size;
            CFDictionarySetValue(resident_in, allocation, (const void *)(uintptr_t)(size | (uint64_t)k));
        }
        [resident[k] addAllocation:a];
    } else if (known) {
        [resident[k] removeAllocation:a];
        resident_size[k] -= (uintptr_t)at & ~15ull;
        CFDictionaryRemoveValue(resident_in, allocation);
    }
    if (add || known) resident_changed[k] = resident_dirty = true;
    pthread_mutex_unlock(&resident_mu);
}
bool rn_resident_has(void *allocation) {
    if (!allocation) return false;
    pthread_mutex_lock(&resident_mu);
    resident_init();
    bool has = CFDictionaryContainsKey(resident_in, allocation);
    pthread_mutex_unlock(&resident_mu);
    return has;
}
void rn_resident_commit(void) {
    if (!resident_dirty) return;
    pthread_mutex_lock(&resident_mu);
    if (resident_dirty) {
        for (int k = 0; k < resident_sets; k++) if (resident_changed[k]) { [resident[k] commit]; resident_changed[k] = false; }
        resident_dirty = false;
    }
    pthread_mutex_unlock(&resident_mu);
}
// the largest set and all of them together, in bytes (the log's memory lines, rn_debug.m)
int rn_resident_stats(uint64_t *largest, uint64_t *all) {
    pthread_mutex_lock(&resident_mu);
    *largest = *all = 0;
    for (int k = 0; k < resident_sets; k++) { *all += resident_size[k]; if (resident_size[k] > *largest) *largest = resident_size[k]; }
    int n = resident_sets;
    pthread_mutex_unlock(&resident_mu);
    return n;
}

// vkSetHdrMetadataEXT(device, count, swapchains, metadata): the mastering luminance, for the layer's EDR metadata
// (applied at the next swap chain recreate, rn_frame.m)
extern float rn_hdr_max_nits, rn_hdr_min_nits;
void I_vulkan_1_dll_vkSetHdrMetadataEXT(CPU *c) {
    const VkHdrMetadataEXT *m = PTR(A3);
    if (A1 && m && m->maxLuminance > 0) { rn_hdr_max_nits = m->maxLuminance; rn_hdr_min_nits = m->minLuminance; }
}
