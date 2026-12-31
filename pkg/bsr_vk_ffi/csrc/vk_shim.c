#define _GNU_SOURCE
// Minimal dynamic Vulkan compute shim for BloodSR Lab.
// Loads libvulkan.so via dlopen() and resolves all Vulkan entry points dynamically:
// zero link-time dependency on libvulkan, zero shader compiler bundled.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "vk_shim.h"
#include "smoke_spv.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>

#ifdef __ANDROID__
#define VULKAN_LIB_NAME "libvulkan.so"
#elif defined(__APPLE__)
#define VULKAN_LIB_NAME "libMoltenVK.dylib"
#else
#define VULKAN_LIB_NAME "libvulkan.so.1"
#endif

static int32_t g_last_error = BSR_VK_OK;

static void set_error(int32_t e) { g_last_error = e; }
int32_t bsr_vk_last_error(void) { return g_last_error; }

struct BsrVkContext {
    void* libvulkan;
    PFN_vkGetInstanceProcAddr gipa;
    VkInstance instance;
    VkPhysicalDevice physical;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkPipelineLayout pipeline_layout;
    VkPipelineCache pipeline_cache;
    VkQueryPool timestamp_pool;
    uint32_t timestamp_valid_bits;
    float timestamp_period;
    uint32_t min_imported_host_align;
    uint8_t has_timestamps;
    uint8_t sync2_use_khr;
    BsrVkDeviceCaps caps;

    // Instance-level entry points
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice CreateDevice;
    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkDestroyInstance DestroyInstance;

    // Device-level entry points
    PFN_vkGetDeviceQueue GetDeviceQueue;
    PFN_vkCreateCommandPool CreateCommandPool;
    PFN_vkDestroyCommandPool DestroyCommandPool;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers FreeCommandBuffers;
    PFN_vkResetCommandBuffer ResetCommandBuffer;
    PFN_vkBeginCommandBuffer BeginCommandBuffer;
    PFN_vkEndCommandBuffer EndCommandBuffer;
    PFN_vkCreateFence CreateFence;
    PFN_vkDestroyFence DestroyFence;
    PFN_vkWaitForFences WaitForFences;
    PFN_vkResetFences ResetFences;
    PFN_vkCreateBuffer CreateBuffer;
    PFN_vkDestroyBuffer DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkBindBufferMemory BindBufferMemory;
    PFN_vkMapMemory MapMemory;
    PFN_vkUnmapMemory UnmapMemory;
    PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress;
    PFN_vkCreateShaderModule CreateShaderModule;
    PFN_vkDestroyShaderModule DestroyShaderModule;
    PFN_vkCreatePipelineLayout CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout;
    PFN_vkCreatePipelineCache CreatePipelineCache;
    PFN_vkDestroyPipelineCache DestroyPipelineCache;
    PFN_vkGetPipelineCacheData GetPipelineCacheData;
    PFN_vkCreateComputePipelines CreateComputePipelines;
    PFN_vkDestroyPipeline DestroyPipeline;
    PFN_vkCmdBindPipeline CmdBindPipeline;
    PFN_vkCmdPushConstants CmdPushConstants;
    PFN_vkCmdDispatch CmdDispatch;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
    PFN_vkQueueSubmit QueueSubmit;
    PFN_vkQueueWaitIdle QueueWaitIdle;
    PFN_vkCmdPipelineBarrier2 CmdPipelineBarrier2;
    PFN_vkQueueSubmit2 QueueSubmit2;
    PFN_vkCreateQueryPool CreateQueryPool;
    PFN_vkDestroyQueryPool DestroyQueryPool;
    PFN_vkCmdResetQueryPool CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp;
    PFN_vkGetQueryPoolResults GetQueryPoolResults;
    PFN_vkGetMemoryHostPointerPropertiesEXT GetMemoryHostPointerPropertiesEXT;
};

struct BsrVkBuffer {
    uint64_t byte_size;
    uint64_t bda;
    void* mapped_ptr;
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint8_t is_coherent;
    uint8_t host_visible;
    uint8_t mapped;
    uint8_t imported;
    void* host_owned;
    void* mmap_base;
    size_t mmap_len;
};

struct BsrVkPipeline {
    VkPipeline pipeline;
};

static int device_has_extension(BsrVkContext* ctx, VkPhysicalDevice phys, const char* name) {
    uint32_t count = 0;
    if (ctx->EnumerateDeviceExtensionProperties(phys, NULL, &count, NULL) != VK_SUCCESS) return 0;
    if (count == 0) return 0;
    VkExtensionProperties* exts = (VkExtensionProperties*)malloc(sizeof(VkExtensionProperties) * count);
    if (!exts) return 0;
    int found = 0;
    if (ctx->EnumerateDeviceExtensionProperties(phys, NULL, &count, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; i++) {
            if (strcmp(exts[i].extensionName, name) == 0) { found = 1; break; }
        }
    }
    free(exts);
    return found;
}

static int find_compute_queue_family(BsrVkContext* ctx, VkPhysicalDevice phys, uint32_t* out_family) {
    uint32_t count = 0;
    ctx->GetPhysicalDeviceQueueFamilyProperties(phys, &count, NULL);
    if (count == 0) return 0;
    VkQueueFamilyProperties* fams = (VkQueueFamilyProperties*)malloc(sizeof(VkQueueFamilyProperties) * count);
    if (!fams) return 0;
    ctx->GetPhysicalDeviceQueueFamilyProperties(phys, &count, fams);
    int found = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (fams[i].queueCount > 0 && (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            *out_family = i;
            found = 1;
            break;
        }
    }
    free(fams);
    return found;
}

// Returns selected memory type index, or -1. Prefers DEVICE_LOCAL|HOST_VISIBLE coherent when host_visible.
static int select_memory_type(BsrVkContext* ctx, uint32_t type_bits, int host_visible, uint8_t* out_coherent) {
    int best = -1;
    int best_score = -1;
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; i++) {
        if (!(type_bits & (1u << i))) continue;
        VkMemoryPropertyFlags f = ctx->mem_props.memoryTypes[i].propertyFlags;
        int is_host = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        int is_dev = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        int is_coh = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        if (host_visible && !is_host) continue;
        int score = 0;
        if (host_visible) {
            if (is_dev) score += 4;
            if (is_coh) score += 2;
            if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) score += 1;
        } else {
            if (is_dev) score += 4;
            if (!is_host) score += 1;
        }
        if (score > best_score) {
            best_score = score;
            best = (int)i;
            if (out_coherent) *out_coherent = (uint8_t)(is_coh ? 1 : 0);
        }
    }
    return best;
}

BsrVkContext* bsr_vk_create(int32_t enable_validation, BsrVkDeviceCaps* out_caps) {
    (void)enable_validation;
    set_error(BSR_VK_OK);
    if (!out_caps) { set_error(BSR_VK_ERR_INVALID_ARG); return NULL; }

    void* lib = dlopen(VULKAN_LIB_NAME, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
#ifdef __ANDROID__
        lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
    }
    if (!lib) { set_error(BSR_VK_ERR_DLOPEN); return NULL; }

    BsrVkContext* ctx = (BsrVkContext*)calloc(1, sizeof(BsrVkContext));
    if (!ctx) { dlclose(lib); set_error(BSR_VK_ERR_OOM); return NULL; }
    ctx->libvulkan = lib;
    ctx->gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    if (!ctx->gipa) { set_error(BSR_VK_ERR_DLOPEN); bsr_vk_destroy(ctx); return NULL; }

    // Choose instance API version (1.3 preferred, fall back to 1.1/1.2).
    uint32_t inst_ver = VK_API_VERSION_1_1;
    PFN_vkEnumerateInstanceVersion eiv = (PFN_vkEnumerateInstanceVersion)ctx->gipa(NULL, "vkEnumerateInstanceVersion");
    if (eiv) {
        uint32_t supported = 0;
        if (eiv(&supported) == VK_SUCCESS && supported != 0) inst_ver = supported;
    }
    if (inst_ver < VK_API_VERSION_1_1) { set_error(BSR_VK_ERR_MISSING_FEATURE); bsr_vk_destroy(ctx); return NULL; }
    if (inst_ver > VK_API_VERSION_1_3) inst_ver = VK_API_VERSION_1_3;

    PFN_vkCreateInstance create_instance = (PFN_vkCreateInstance)ctx->gipa(NULL, "vkCreateInstance");
    if (!create_instance) { set_error(BSR_VK_ERR_DLOPEN); bsr_vk_destroy(ctx); return NULL; }

    VkApplicationInfo app_info;
    memset(&app_info, 0, sizeof(app_info));
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "BloodSR";
    app_info.applicationVersion = 1;
    app_info.pEngineName = "BloodSR";
    app_info.engineVersion = 1;
    app_info.apiVersion = inst_ver;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app_info;

    VkResult vr = create_instance(&ici, NULL, &ctx->instance);
    if (vr != VK_SUCCESS) { set_error(BSR_VK_ERR_NO_DEVICE); bsr_vk_destroy(ctx); return NULL; }

#define LOAD_INST(field, name, required) do { \
        ctx->field = (PFN_##name)ctx->gipa(ctx->instance, #name); \
        if ((required) && !ctx->field) { set_error(BSR_VK_ERR_MISSING_FEATURE); bsr_vk_destroy(ctx); return NULL; } \
    } while (0)
    LOAD_INST(EnumeratePhysicalDevices, vkEnumeratePhysicalDevices, 1);
    LOAD_INST(GetPhysicalDeviceProperties2, vkGetPhysicalDeviceProperties2, 1);
    LOAD_INST(GetPhysicalDeviceFeatures2, vkGetPhysicalDeviceFeatures2, 1);
    LOAD_INST(GetPhysicalDeviceQueueFamilyProperties, vkGetPhysicalDeviceQueueFamilyProperties, 1);
    LOAD_INST(GetPhysicalDeviceMemoryProperties, vkGetPhysicalDeviceMemoryProperties, 1);
    LOAD_INST(EnumerateDeviceExtensionProperties, vkEnumerateDeviceExtensionProperties, 1);
    LOAD_INST(CreateDevice, vkCreateDevice, 1);
    LOAD_INST(DestroyInstance, vkDestroyInstance, 1);
#undef LOAD_INST

    PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)ctx->gipa(ctx->instance, "vkGetDeviceProcAddr");
    if (!gdpa) { set_error(BSR_VK_ERR_MISSING_FEATURE); bsr_vk_destroy(ctx); return NULL; }

    uint32_t dev_count = 0;
    if (ctx->EnumeratePhysicalDevices(ctx->instance, &dev_count, NULL) != VK_SUCCESS || dev_count == 0) {
        set_error(BSR_VK_ERR_NO_DEVICE); bsr_vk_destroy(ctx); return NULL;
    }
    VkPhysicalDevice* phys_list = (VkPhysicalDevice*)malloc(sizeof(VkPhysicalDevice) * dev_count);
    if (!phys_list) { set_error(BSR_VK_ERR_OOM); bsr_vk_destroy(ctx); return NULL; }
    if (ctx->EnumeratePhysicalDevices(ctx->instance, &dev_count, phys_list) != VK_SUCCESS || dev_count == 0) {
        free(phys_list); set_error(BSR_VK_ERR_NO_DEVICE); bsr_vk_destroy(ctx); return NULL;
    }

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    uint32_t chosen_family = 0;
    int best_score = -1;
    for (uint32_t d = 0; d < dev_count; d++) {
        VkPhysicalDevice phys = phys_list[d];
        VkPhysicalDeviceProperties2 props2;
        memset(&props2, 0, sizeof(props2));
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        ctx->GetPhysicalDeviceProperties2(phys, &props2);
        if (props2.properties.apiVersion < VK_API_VERSION_1_1) continue;
        uint32_t fam = 0;
        if (!find_compute_queue_family(ctx, phys, &fam)) continue;

        VkPhysicalDeviceFeatures2 f2;
        VkPhysicalDevice16BitStorageFeatures s16;
        VkPhysicalDeviceShaderFloat16Int8Features f16;
        VkPhysicalDeviceBufferDeviceAddressFeatures bda_f;
        VkPhysicalDeviceSynchronization2Features sync2_f;
        memset(&f2, 0, sizeof(f2));
        memset(&s16, 0, sizeof(s16));
        memset(&f16, 0, sizeof(f16));
        memset(&bda_f, 0, sizeof(bda_f));
        memset(&sync2_f, 0, sizeof(sync2_f));
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        bda_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        sync2_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        f2.pNext = &s16;
        s16.pNext = &f16;
        f16.pNext = &bda_f;
        bda_f.pNext = &sync2_f;
        ctx->GetPhysicalDeviceFeatures2(phys, &f2);

        int score = 0;
        if (f16.shaderFloat16) score += 4;
        if (s16.storageBuffer16BitAccess) score += 4;
        if (bda_f.bufferDeviceAddress) score += 4;
        if (sync2_f.synchronization2) score += 2;
        if (f2.features.shaderInt64) score += 2;
        if (score > best_score) {
            best_score = score;
            chosen = phys;
            chosen_family = fam;
        }
    }
    free(phys_list);
    if (!chosen) { set_error(BSR_VK_ERR_NO_DEVICE); bsr_vk_destroy(ctx); return NULL; }
    ctx->physical = chosen;
    ctx->queue_family = chosen_family;

    // Extended properties (device name + limits + subgroup size)
    VkPhysicalDeviceSubgroupProperties subgroup_props;
    memset(&subgroup_props, 0, sizeof(subgroup_props));
    subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2;
    memset(&props2, 0, sizeof(props2));
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup_props;
    ctx->GetPhysicalDeviceProperties2(chosen, &props2);
    ctx->props = props2.properties;
    ctx->GetPhysicalDeviceMemoryProperties(chosen, &ctx->mem_props);

    // Query features
    VkPhysicalDeviceFeatures2 f2;
    VkPhysicalDevice16BitStorageFeatures s16;
    VkPhysicalDeviceShaderFloat16Int8Features f16;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_f;
    VkPhysicalDeviceSynchronization2Features sync2_f;
    memset(&f2, 0, sizeof(f2));
    memset(&s16, 0, sizeof(s16));
    memset(&f16, 0, sizeof(f16));
    memset(&bda_f, 0, sizeof(bda_f));
    memset(&sync2_f, 0, sizeof(sync2_f));
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    bda_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    sync2_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    f2.pNext = &s16;
    s16.pNext = &f16;
    f16.pNext = &bda_f;
    bda_f.pNext = &sync2_f;
    ctx->GetPhysicalDeviceFeatures2(chosen, &f2);

    int ext_f16 = device_has_extension(ctx, chosen, "VK_KHR_shader_float16_int8");
    int ext_16bit = device_has_extension(ctx, chosen, "VK_KHR_16bit_storage");
    int ext_bda = device_has_extension(ctx, chosen, "VK_KHR_buffer_device_address");
    int ext_sync2 = device_has_extension(ctx, chosen, "VK_KHR_synchronization2");
    int ext_extmem = device_has_extension(ctx, chosen, "VK_EXT_external_memory_host");
    uint32_t api = props2.properties.apiVersion;

    ctx->min_imported_host_align = 64;
    if (ext_extmem) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT extmem_props;
        memset(&extmem_props, 0, sizeof(extmem_props));
        extmem_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 ep2;
        memset(&ep2, 0, sizeof(ep2));
        ep2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        ep2.pNext = &extmem_props;
        ctx->GetPhysicalDeviceProperties2(chosen, &ep2);
        if (extmem_props.minImportedHostPointerAlignment > 0) {
            ctx->min_imported_host_align = (uint32_t)extmem_props.minImportedHostPointerAlignment;
        }
    }

    // Timestamp support on the selected compute queue.
    ctx->timestamp_period = ctx->props.limits.timestampPeriod;
    ctx->timestamp_valid_bits = 0;
    {
        uint32_t qcount = 0;
        ctx->GetPhysicalDeviceQueueFamilyProperties(chosen, &qcount, NULL);
        if (qcount > chosen_family) {
            VkQueueFamilyProperties* qf = (VkQueueFamilyProperties*)malloc(sizeof(VkQueueFamilyProperties) * qcount);
            if (qf) {
                ctx->GetPhysicalDeviceQueueFamilyProperties(chosen, &qcount, qf);
                ctx->timestamp_valid_bits = qf[chosen_family].timestampValidBits;
                if (ctx->props.limits.timestampPeriod > 0.0f && ctx->timestamp_valid_bits > 0 &&
                    ctx->props.limits.timestampComputeAndGraphics) {
                    ctx->has_timestamps = 1;
                }
                free(qf);
            }
        }
    }

    memset(&ctx->caps, 0, sizeof(ctx->caps));
    ctx->caps.api_version = api;
    ctx->caps.vendor_id = props2.properties.vendorID;
    ctx->caps.device_id = props2.properties.deviceID;
    ctx->caps.compute_queue_family = chosen_family;
    ctx->caps.min_storage_buffer_offset_align = props2.properties.limits.minStorageBufferOffsetAlignment;
    ctx->caps.max_push_constants_size = props2.properties.limits.maxPushConstantsSize;
    ctx->caps.max_compute_shared_memory_size = props2.properties.limits.maxComputeSharedMemorySize;
    ctx->caps.max_compute_workgroup_invocations = props2.properties.limits.maxComputeWorkGroupInvocations;
    ctx->caps.subgroup_size = subgroup_props.subgroupSize;
    ctx->caps.has_fp16_arith = (uint8_t)((f16.shaderFloat16 && (ext_f16 || api >= VK_API_VERSION_1_2)) ? 1 : 0);
    ctx->caps.has_fp16_storage = (uint8_t)((s16.storageBuffer16BitAccess && (ext_16bit || api >= VK_API_VERSION_1_1)) ? 1 : 0);
    ctx->caps.has_bda = (uint8_t)((bda_f.bufferDeviceAddress && (ext_bda || api >= VK_API_VERSION_1_2)) ? 1 : 0);
    ctx->caps.has_sync2 = (uint8_t)((sync2_f.synchronization2 && (ext_sync2 || api >= VK_API_VERSION_1_3)) ? 1 : 0);
    ctx->caps.has_external_mem_host = (uint8_t)(ext_extmem ? 1 : 0);
    ctx->caps.has_int64 = (uint8_t)(f2.features.shaderInt64 ? 1 : 0);
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; i++) {
        VkMemoryPropertyFlags mf = ctx->mem_props.memoryTypes[i].propertyFlags;
        if ((mf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (mf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            ctx->caps.has_uma_device_local = 1;
            ctx->caps.uma_heap_index = ctx->mem_props.memoryTypes[i].heapIndex;
            if (mf & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) break;
        }
    }

    // Build device feature chain for enabled features.
    VkPhysicalDeviceFeatures2 df2;
    VkPhysicalDevice16BitStorageFeatures ds16;
    VkPhysicalDeviceShaderFloat16Int8Features df16;
    VkPhysicalDeviceBufferDeviceAddressFeatures dbda;
    VkPhysicalDeviceSynchronization2Features dsync2;
    memset(&df2, 0, sizeof(df2));
    memset(&ds16, 0, sizeof(ds16));
    memset(&df16, 0, sizeof(df16));
    memset(&dbda, 0, sizeof(dbda));
    memset(&dsync2, 0, sizeof(dsync2));
    df2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    ds16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    df16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    dbda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    dsync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    df2.features.shaderInt64 = ctx->caps.has_int64 ? VK_TRUE : VK_FALSE;
    ds16.storageBuffer16BitAccess = VK_TRUE; // required for embedded 16-bit storage shaders
    df16.shaderFloat16 = VK_TRUE;
    dbda.bufferDeviceAddress = VK_TRUE;
    dsync2.synchronization2 = VK_TRUE;

    // Chain supported feature structs in reverse order onto df2.pNext.
    void* feature_chain = NULL;
    if (ctx->caps.has_sync2) { dsync2.pNext = feature_chain; feature_chain = &dsync2; }
    if (ctx->caps.has_bda) { dbda.pNext = feature_chain; feature_chain = &dbda; }
    if (ctx->caps.has_fp16_arith) { df16.pNext = feature_chain; feature_chain = &df16; }
    if (ctx->caps.has_fp16_storage) { ds16.pNext = feature_chain; feature_chain = &ds16; }
    df2.pNext = feature_chain;

    const char* dev_exts[5];
    uint32_t dev_ext_count = 0;
    if (ext_f16) dev_exts[dev_ext_count++] = "VK_KHR_shader_float16_int8";
    if (ext_16bit) dev_exts[dev_ext_count++] = "VK_KHR_16bit_storage";
    if (ext_bda) dev_exts[dev_ext_count++] = "VK_KHR_buffer_device_address";
    if (ext_sync2) dev_exts[dev_ext_count++] = "VK_KHR_synchronization2";
    if (ext_extmem) dev_exts[dev_ext_count++] = "VK_EXT_external_memory_host";

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = chosen_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &df2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = dev_ext_count;
    dci.ppEnabledExtensionNames = dev_ext_count ? dev_exts : NULL;

    vr = ctx->CreateDevice(chosen, &dci, NULL, &ctx->device);
    if (vr != VK_SUCCESS) {
        // Retry without optional extensions (some loaders reject enabling promoted extensions).
        dci.enabledExtensionCount = 0;
        dci.ppEnabledExtensionNames = NULL;
        vr = ctx->CreateDevice(chosen, &dci, NULL, &ctx->device);
    }
    if (vr != VK_SUCCESS) { set_error(BSR_VK_ERR_NO_DEVICE); bsr_vk_destroy(ctx); return NULL; }

#define LOAD_DEV(field, name, required) do { \
        ctx->field = (PFN_##name)gdpa(ctx->device, #name); \
        if ((required) && !ctx->field) { set_error(BSR_VK_ERR_MISSING_FEATURE); bsr_vk_destroy(ctx); return NULL; } \
    } while (0)
    LOAD_DEV(GetDeviceQueue, vkGetDeviceQueue, 1);
    LOAD_DEV(DestroyDevice, vkDestroyDevice, 1);
    LOAD_DEV(CreateCommandPool, vkCreateCommandPool, 1);
    LOAD_DEV(DestroyCommandPool, vkDestroyCommandPool, 1);
    LOAD_DEV(AllocateCommandBuffers, vkAllocateCommandBuffers, 1);
    LOAD_DEV(FreeCommandBuffers, vkFreeCommandBuffers, 1);
    LOAD_DEV(ResetCommandBuffer, vkResetCommandBuffer, 1);
    LOAD_DEV(BeginCommandBuffer, vkBeginCommandBuffer, 1);
    LOAD_DEV(EndCommandBuffer, vkEndCommandBuffer, 1);
    LOAD_DEV(CreateFence, vkCreateFence, 1);
    LOAD_DEV(DestroyFence, vkDestroyFence, 1);
    LOAD_DEV(WaitForFences, vkWaitForFences, 1);
    LOAD_DEV(ResetFences, vkResetFences, 1);
    LOAD_DEV(CreateBuffer, vkCreateBuffer, 1);
    LOAD_DEV(DestroyBuffer, vkDestroyBuffer, 1);
    LOAD_DEV(GetBufferMemoryRequirements, vkGetBufferMemoryRequirements, 1);
    LOAD_DEV(AllocateMemory, vkAllocateMemory, 1);
    LOAD_DEV(FreeMemory, vkFreeMemory, 1);
    LOAD_DEV(BindBufferMemory, vkBindBufferMemory, 1);
    LOAD_DEV(MapMemory, vkMapMemory, 1);
    LOAD_DEV(UnmapMemory, vkUnmapMemory, 1);
    LOAD_DEV(FlushMappedMemoryRanges, vkFlushMappedMemoryRanges, 1);
    LOAD_DEV(InvalidateMappedMemoryRanges, vkInvalidateMappedMemoryRanges, 1);
    LOAD_DEV(CreateShaderModule, vkCreateShaderModule, 1);
    LOAD_DEV(DestroyShaderModule, vkDestroyShaderModule, 1);
    LOAD_DEV(CreatePipelineLayout, vkCreatePipelineLayout, 1);
    LOAD_DEV(DestroyPipelineLayout, vkDestroyPipelineLayout, 1);
    LOAD_DEV(CreatePipelineCache, vkCreatePipelineCache, 1);
    LOAD_DEV(DestroyPipelineCache, vkDestroyPipelineCache, 1);
    LOAD_DEV(GetPipelineCacheData, vkGetPipelineCacheData, 1);
    LOAD_DEV(CreateComputePipelines, vkCreateComputePipelines, 1);
    LOAD_DEV(DestroyPipeline, vkDestroyPipeline, 1);
    LOAD_DEV(CmdBindPipeline, vkCmdBindPipeline, 1);
    LOAD_DEV(CmdPushConstants, vkCmdPushConstants, 1);
    LOAD_DEV(CmdDispatch, vkCmdDispatch, 1);
    LOAD_DEV(CmdPipelineBarrier, vkCmdPipelineBarrier, 1);
    LOAD_DEV(QueueSubmit, vkQueueSubmit, 1);
    LOAD_DEV(QueueWaitIdle, vkQueueWaitIdle, 1);
    LOAD_DEV(CreateQueryPool, vkCreateQueryPool, 0);
    LOAD_DEV(DestroyQueryPool, vkDestroyQueryPool, 0);
    LOAD_DEV(CmdResetQueryPool, vkCmdResetQueryPool, 0);
    LOAD_DEV(CmdWriteTimestamp, vkCmdWriteTimestamp, 0);
    LOAD_DEV(GetQueryPoolResults, vkGetQueryPoolResults, 0);
#undef LOAD_DEV
    ctx->GetMemoryHostPointerPropertiesEXT = (PFN_vkGetMemoryHostPointerPropertiesEXT)gdpa(ctx->device, "vkGetMemoryHostPointerPropertiesEXT");
    if (ext_extmem && !ctx->GetMemoryHostPointerPropertiesEXT) {
        ctx->caps.has_external_mem_host = 0;
    }
    if (ctx->has_timestamps && (!ctx->CreateQueryPool || !ctx->DestroyQueryPool || !ctx->CmdResetQueryPool ||
                                !ctx->CmdWriteTimestamp || !ctx->GetQueryPoolResults)) {
        ctx->has_timestamps = 0;
    }
    ctx->GetBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)gdpa(ctx->device, "vkGetBufferDeviceAddress");
    if (!ctx->GetBufferDeviceAddress) {
        ctx->GetBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)gdpa(ctx->device, "vkGetBufferDeviceAddressKHR");
    }
    if (ctx->caps.has_bda && !ctx->GetBufferDeviceAddress) {
        set_error(BSR_VK_ERR_MISSING_FEATURE); bsr_vk_destroy(ctx); return NULL;
    }
    if (ctx->caps.has_sync2) {
        ctx->CmdPipelineBarrier2 = (PFN_vkCmdPipelineBarrier2)gdpa(ctx->device, "vkCmdPipelineBarrier2");
        ctx->QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(ctx->device, "vkQueueSubmit2");
        if (!ctx->CmdPipelineBarrier2 || !ctx->QueueSubmit2) {
            ctx->CmdPipelineBarrier2 = (PFN_vkCmdPipelineBarrier2)gdpa(ctx->device, "vkCmdPipelineBarrier2KHR");
            ctx->QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(ctx->device, "vkQueueSubmit2KHR");
            ctx->sync2_use_khr = 1;
        }
        if (!ctx->CmdPipelineBarrier2 || !ctx->QueueSubmit2) {
            ctx->caps.has_sync2 = 0;
            ctx->CmdPipelineBarrier2 = NULL;
            ctx->QueueSubmit2 = NULL;
        }
    }

    ctx->GetDeviceQueue(ctx->device, chosen_family, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = chosen_family;
    if (ctx->CreateCommandPool(ctx->device, &cpci, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        set_error(BSR_VK_ERR_OOM); bsr_vk_destroy(ctx); return NULL;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (ctx->AllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd) != VK_SUCCESS) {
        set_error(BSR_VK_ERR_OOM); bsr_vk_destroy(ctx); return NULL;
    }

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (ctx->CreateFence(ctx->device, &fci, NULL, &ctx->fence) != VK_SUCCESS) {
        set_error(BSR_VK_ERR_OOM); bsr_vk_destroy(ctx); return NULL;
    }

    VkPushConstantRange pcr;
    memset(&pcr, 0, sizeof(pcr));
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(BsrPushConstants);
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (ctx->CreatePipelineLayout(ctx->device, &plci, NULL, &ctx->pipeline_layout) != VK_SUCCESS) {
        set_error(BSR_VK_ERR_OOM); bsr_vk_destroy(ctx); return NULL;
    }

    VkPipelineCacheCreateInfo pcci;
    memset(&pcci, 0, sizeof(pcci));
    pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (ctx->CreatePipelineCache(ctx->device, &pcci, NULL, &ctx->pipeline_cache) != VK_SUCCESS) {
        set_error(BSR_VK_ERR_OOM); bsr_vk_destroy(ctx); return NULL;
    }

    if (ctx->has_timestamps) {
        VkQueryPoolCreateInfo qpci;
        memset(&qpci, 0, sizeof(qpci));
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 256;
        if (ctx->CreateQueryPool(ctx->device, &qpci, NULL, &ctx->timestamp_pool) != VK_SUCCESS) {
            ctx->timestamp_pool = VK_NULL_HANDLE;
            ctx->has_timestamps = 0;
        }
    }

    *out_caps = ctx->caps;
    return ctx;
}

void bsr_vk_destroy(BsrVkContext* ctx) {
    if (!ctx) return;
    if (ctx->device) {
        if (ctx->timestamp_pool && ctx->DestroyQueryPool) ctx->DestroyQueryPool(ctx->device, ctx->timestamp_pool, NULL);
        if (ctx->pipeline_cache && ctx->DestroyPipelineCache) ctx->DestroyPipelineCache(ctx->device, ctx->pipeline_cache, NULL);
        if (ctx->pipeline_layout && ctx->DestroyPipelineLayout) ctx->DestroyPipelineLayout(ctx->device, ctx->pipeline_layout, NULL);
        if (ctx->fence && ctx->DestroyFence) ctx->DestroyFence(ctx->device, ctx->fence, NULL);
        if (ctx->cmd_pool && ctx->DestroyCommandPool) ctx->DestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        if (ctx->DestroyDevice) ctx->DestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance && ctx->DestroyInstance) ctx->DestroyInstance(ctx->instance, NULL);
    if (ctx->libvulkan) dlclose(ctx->libvulkan);
    free(ctx);
}

uint32_t bsr_vk_device_name(const BsrVkContext* ctx, char* out, size_t out_cap) {
    if (!ctx || !out || out_cap == 0) return 0;
    size_t n = strlen(ctx->props.deviceName);
    if (n >= out_cap) n = out_cap - 1;
    memcpy(out, ctx->props.deviceName, n);
    out[n] = '\0';
    return (uint32_t)n;
}

uint32_t bsr_vk_has_timestamps(const BsrVkContext* ctx) {
    return (ctx && ctx->caps.has_bda && ctx->has_timestamps) ? 1u : 0u;
}

uint32_t bsr_vk_external_mem_alignment(const BsrVkContext* ctx) {
    if (!ctx || !ctx->caps.has_external_mem_host) return 0u;
    return ctx->min_imported_host_align ? ctx->min_imported_host_align : 1u;
}

BsrVkBuffer* bsr_vk_buffer_create(BsrVkContext* ctx, uint64_t byte_size, uint32_t host_visible) {
    set_error(BSR_VK_OK);
    if (!ctx || !ctx->device || byte_size == 0) { set_error(BSR_VK_ERR_INVALID_ARG); return NULL; }
    BsrVkBuffer* buf = (BsrVkBuffer*)calloc(1, sizeof(BsrVkBuffer));
    if (!buf) { set_error(BSR_VK_ERR_OOM); return NULL; }
    buf->byte_size = byte_size;
    buf->host_visible = host_visible ? 1 : 0;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = (VkDeviceSize)byte_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (ctx->caps.has_bda) bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->CreateBuffer(ctx->device, &bci, NULL, &buf->buffer) != VK_SUCCESS) {
        set_error(BSR_VK_ERR_OOM); free(buf); return NULL;
    }
    VkMemoryRequirements req;
    ctx->GetBufferMemoryRequirements(ctx->device, buf->buffer, &req);
    int mti = select_memory_type(ctx, req.memoryTypeBits, host_visible ? 1 : 0, &buf->is_coherent);
    if (mti < 0) {
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf); set_error(BSR_VK_ERR_MISSING_FEATURE); return NULL;
    }
    VkMemoryAllocateFlagsInfo mafi;
    memset(&mafi, 0, sizeof(mafi));
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    mafi.deviceMask = 1;
    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)mti;
    if (ctx->caps.has_bda) mai.pNext = &mafi;
    if (ctx->AllocateMemory(ctx->device, &mai, NULL, &buf->memory) != VK_SUCCESS) {
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
    }
    if (ctx->BindBufferMemory(ctx->device, buf->buffer, buf->memory, 0) != VK_SUCCESS) {
        ctx->FreeMemory(ctx->device, buf->memory, NULL);
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
    }
    if (host_visible) {
        if (ctx->MapMemory(ctx->device, buf->memory, 0, VK_WHOLE_SIZE, 0, &buf->mapped_ptr) != VK_SUCCESS) {
            ctx->FreeMemory(ctx->device, buf->memory, NULL);
            ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
            free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
        }
        buf->mapped = 1;
    }
    if (ctx->caps.has_bda && ctx->GetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo info;
        memset(&info, 0, sizeof(info));
        info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        info.buffer = buf->buffer;
        buf->bda = ctx->GetBufferDeviceAddress(ctx->device, &info);
    }
    return buf;
}

BsrVkBuffer* bsr_vk_buffer_create_import(BsrVkContext* ctx, const uint8_t* data, size_t len) {
    set_error(BSR_VK_OK);
    if (!ctx || !ctx->device || !data || len == 0) { set_error(BSR_VK_ERR_INVALID_ARG); return NULL; }
    if (!ctx->caps.has_external_mem_host || !ctx->GetMemoryHostPointerPropertiesEXT) {
        set_error(BSR_VK_ERR_MISSING_FEATURE); return NULL;
    }
    uint64_t align = ctx->min_imported_host_align ? ctx->min_imported_host_align : 64;
    if (align < sizeof(void*)) align = sizeof(void*);
    uint64_t alloc_size = ((len + align - 1) / align) * align;
    if (alloc_size < len) { set_error(BSR_VK_ERR_INVALID_ARG); return NULL; }
    void* host = NULL;
    if (posix_memalign(&host, (size_t)align, (size_t)alloc_size) != 0 || !host) {
        set_error(BSR_VK_ERR_OOM); return NULL;
    }
    memset(host, 0, (size_t)alloc_size);
    memcpy(host, data, len);

    VkMemoryHostPointerPropertiesEXT hprops;
    memset(&hprops, 0, sizeof(hprops));
    hprops.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (ctx->GetMemoryHostPointerPropertiesEXT(ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                                host, &hprops) != VK_SUCCESS) {
        free(host); set_error(BSR_VK_ERR_MISSING_FEATURE); return NULL;
    }

    BsrVkBuffer* buf = (BsrVkBuffer*)calloc(1, sizeof(BsrVkBuffer));
    if (!buf) { free(host); set_error(BSR_VK_ERR_OOM); return NULL; }
    buf->byte_size = (uint64_t)len;
    buf->imported = 1;
    buf->host_owned = host;
    buf->host_visible = 1;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = (VkDeviceSize)len;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (ctx->caps.has_bda) bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->CreateBuffer(ctx->device, &bci, NULL, &buf->buffer) != VK_SUCCESS) {
        free(host); free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
    }
    VkMemoryRequirements req;
    ctx->GetBufferMemoryRequirements(ctx->device, buf->buffer, &req);
    uint32_t bits = req.memoryTypeBits & hprops.memoryTypeBits;
    int mti = select_memory_type(ctx, bits, 1, &buf->is_coherent);
    if (mti < 0) mti = select_memory_type(ctx, bits, 0, &buf->is_coherent);
    if (mti < 0) {
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(host); free(buf); set_error(BSR_VK_ERR_MISSING_FEATURE); return NULL;
    }

    VkImportMemoryHostPointerInfoEXT import_info;
    memset(&import_info, 0, sizeof(import_info));
    import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import_info.pHostPointer = host;

    VkMemoryAllocateFlagsInfo mafi;
    memset(&mafi, 0, sizeof(mafi));
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    mafi.deviceMask = 1;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)mti;
    if (ctx->caps.has_bda) {
        mafi.pNext = &import_info;
        mai.pNext = &mafi;
    } else {
        mai.pNext = &import_info;
    }
    if (ctx->AllocateMemory(ctx->device, &mai, NULL, &buf->memory) != VK_SUCCESS) {
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(host); free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
    }
    if (ctx->BindBufferMemory(ctx->device, buf->buffer, buf->memory, 0) != VK_SUCCESS) {
        ctx->FreeMemory(ctx->device, buf->memory, NULL);
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(host); free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
    }
    if (ctx->caps.has_bda && ctx->GetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo info;
        memset(&info, 0, sizeof(info));
        info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        info.buffer = buf->buffer;
        buf->bda = ctx->GetBufferDeviceAddress(ctx->device, &info);
    }
    return buf;
}

BsrVkBuffer* bsr_vk_buffer_import_file(
    BsrVkContext* ctx,
    const uint8_t* path,
    size_t path_len,
    uint64_t offset,
    uint64_t len
) {
    set_error(BSR_VK_OK);
    if (!ctx || !ctx->device || !path || path_len == 0 || path_len > 4095 || len == 0) {
        set_error(BSR_VK_ERR_INVALID_ARG); return NULL;
    }
    if (!ctx->caps.has_external_mem_host || !ctx->GetMemoryHostPointerPropertiesEXT) {
        set_error(BSR_VK_ERR_MISSING_FEATURE); return NULL;
    }
    char pathbuf[4096];
    memcpy(pathbuf, path, path_len);
    pathbuf[path_len] = '\0';
    int fd = open(pathbuf, O_RDONLY);
    if (fd < 0) { set_error(BSR_VK_ERR_INVALID_ARG); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || offset > (uint64_t)st.st_size || len > (uint64_t)st.st_size - offset) {
        close(fd); set_error(BSR_VK_ERR_INVALID_ARG); return NULL;
    }

    BsrVkBuffer* buf = (BsrVkBuffer*)calloc(1, sizeof(BsrVkBuffer));
    if (!buf) { close(fd); set_error(BSR_VK_ERR_OOM); return NULL; }
    buf->byte_size = len;
    buf->imported = 1;
    buf->host_visible = 1;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = (VkDeviceSize)len;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (ctx->caps.has_bda) bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->CreateBuffer(ctx->device, &bci, NULL, &buf->buffer) != VK_SUCCESS) {
        close(fd); free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
    }
    VkMemoryRequirements req;
    ctx->GetBufferMemoryRequirements(ctx->device, buf->buffer, &req);

    uint64_t align = ctx->min_imported_host_align ? ctx->min_imported_host_align : 64;
    if (align < sizeof(void*)) align = sizeof(void*);

    // Runtime host-page check before attempting VK_EXT_external_memory_host file mmap.
    // .bsr v1 aligns Zone 1 offset and size to 16 KiB; a 4 KiB or 16 KiB kernel page
    // divides that alignment, while larger/odd page sizes must use the aligned pread path.
    long page_l = sysconf(_SC_PAGESIZE);
    uint64_t page = (page_l > 0) ? (uint64_t)page_l : 0ull;
    int page_valid = (page >= 4096ull) && ((page & (page - 1ull)) == 0ull);
    uint64_t need = len;
    if (req.size > need) need = req.size;

    void* host = NULL;
    void* map_base = NULL;
    size_t map_len = 0;
    int used_mmap = 0;

    // Preferred zero-copy path: mmap the weight slab directly from the .bsr file when the
    // runtime page size, file offset/size, and returned address all satisfy alignment.
    if (page_valid && (offset % page) == 0 && (len % page) == 0 &&
        align <= page && (page % align) == 0) {
        uint64_t map_bytes = ((need + page - 1) / page) * page;
        if (offset <= (uint64_t)st.st_size && map_bytes <= (uint64_t)st.st_size - offset) {
            void* m = mmap(NULL, (size_t)map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, (off_t)offset);
            if (m != MAP_FAILED) {
                host = m; map_base = m; map_len = (size_t)map_bytes; used_mmap = 1;
            }
        }
    }
    if (!used_mmap) {
        uint64_t alloc_size = ((need + align - 1) / align) * align;
        void* h = NULL;
        if (posix_memalign(&h, (size_t)align, (size_t)alloc_size) != 0 || !h) {
            ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
            close(fd); free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
        }
        memset(h, 0, (size_t)alloc_size);
        uint64_t done = 0;
        while (done < len) {
            size_t chunk = (size_t)((len - done) > (1ull << 30) ? (1ull << 30) : (len - done));
            ssize_t got = pread(fd, (uint8_t*)h + done, chunk, (off_t)(offset + done));
            if (got <= 0) {
                free(h);
                ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
                close(fd); free(buf); set_error(BSR_VK_ERR_INVALID_ARG); return NULL;
            }
            done += (uint64_t)got;
        }
        host = h;
        buf->host_owned = h;
    }
    close(fd);

    VkMemoryHostPointerPropertiesEXT hprops;
    memset(&hprops, 0, sizeof(hprops));
    hprops.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (ctx->GetMemoryHostPointerPropertiesEXT(ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                                host, &hprops) != VK_SUCCESS) {
        if (used_mmap) munmap(map_base, map_len); else free(host);
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf); set_error(BSR_VK_ERR_MISSING_FEATURE); return NULL;
    }
    uint32_t bits = req.memoryTypeBits & hprops.memoryTypeBits;
    int mti = select_memory_type(ctx, bits, 1, &buf->is_coherent);
    if (mti < 0) mti = select_memory_type(ctx, bits, 0, &buf->is_coherent);
    if (mti < 0) {
        if (used_mmap) munmap(map_base, map_len); else free(host);
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf); set_error(BSR_VK_ERR_MISSING_FEATURE); return NULL;
    }

    VkImportMemoryHostPointerInfoEXT import_info;
    memset(&import_info, 0, sizeof(import_info));
    import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import_info.pHostPointer = host;

    VkMemoryAllocateFlagsInfo mafi;
    memset(&mafi, 0, sizeof(mafi));
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    mafi.deviceMask = 1;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)mti;
    if (ctx->caps.has_bda) {
        mafi.pNext = &import_info;
        mai.pNext = &mafi;
    } else {
        mai.pNext = &import_info;
    }
    if (ctx->AllocateMemory(ctx->device, &mai, NULL, &buf->memory) != VK_SUCCESS) {
        if (used_mmap) munmap(map_base, map_len); else free(host);
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
    }
    if (ctx->BindBufferMemory(ctx->device, buf->buffer, buf->memory, 0) != VK_SUCCESS) {
        ctx->FreeMemory(ctx->device, buf->memory, NULL);
        if (used_mmap) munmap(map_base, map_len); else free(host);
        ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf); set_error(BSR_VK_ERR_OOM); return NULL;
    }
    if (used_mmap) {
        buf->mmap_base = map_base;
        buf->mmap_len = map_len;
    }
    if (ctx->caps.has_bda && ctx->GetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo info;
        memset(&info, 0, sizeof(info));
        info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        info.buffer = buf->buffer;
        buf->bda = ctx->GetBufferDeviceAddress(ctx->device, &info);
    }
    return buf;
}

uint32_t bsr_vk_buffer_is_mmap(const BsrVkBuffer* buf) {
    return (buf && buf->mmap_base && buf->mmap_len) ? 1u : 0u;
}

void bsr_vk_buffer_destroy(BsrVkContext* ctx, BsrVkBuffer* buf) {
    if (!buf) return;
    if (ctx && ctx->device) {
        if (buf->mapped && buf->mapped_ptr && ctx->UnmapMemory) ctx->UnmapMemory(ctx->device, buf->memory);
        if (ctx->DestroyBuffer) ctx->DestroyBuffer(ctx->device, buf->buffer, NULL);
        if (ctx->FreeMemory) ctx->FreeMemory(ctx->device, buf->memory, NULL);
    }
    if (buf->mmap_base && buf->mmap_len) munmap(buf->mmap_base, buf->mmap_len);
    if (buf->host_owned) free(buf->host_owned);
    free(buf);
}

uint64_t bsr_vk_buffer_bda(const BsrVkBuffer* buf) { return buf ? buf->bda : 0; }
void* bsr_vk_buffer_map_ptr(const BsrVkBuffer* buf) { return buf ? buf->mapped_ptr : NULL; }

int32_t bsr_vk_buffer_write(BsrVkContext* ctx, BsrVkBuffer* buf, uint64_t offset, const uint8_t* data, size_t len) {
    if (!ctx || !buf || !buf->mapped_ptr || !data) return BSR_VK_ERR_INVALID_ARG;
    if (offset > buf->byte_size || len > buf->byte_size - offset) return BSR_VK_ERR_INVALID_ARG;
    memcpy((uint8_t*)buf->mapped_ptr + offset, data, len);
    if (!buf->is_coherent) return bsr_vk_buffer_flush(ctx, buf, offset, len);
    return BSR_VK_OK;
}

int32_t bsr_vk_buffer_read(BsrVkContext* ctx, BsrVkBuffer* buf, uint64_t offset, uint8_t* data, size_t len) {
    if (!ctx || !buf || !buf->mapped_ptr || !data) return BSR_VK_ERR_INVALID_ARG;
    if (offset > buf->byte_size || len > buf->byte_size - offset) return BSR_VK_ERR_INVALID_ARG;
    if (!buf->is_coherent) {
        int32_t r = bsr_vk_buffer_invalidate(ctx, buf, offset, len);
        if (r != BSR_VK_OK) return r;
    }
    memcpy(data, (uint8_t*)buf->mapped_ptr + offset, len);
    return BSR_VK_OK;
}

int32_t bsr_vk_buffer_flush(BsrVkContext* ctx, BsrVkBuffer* buf, uint64_t offset, uint64_t size) {
    if (!ctx || !buf) return BSR_VK_ERR_INVALID_ARG;
    if (!buf->mapped_ptr || buf->is_coherent) return BSR_VK_OK;
    if (offset > buf->byte_size || size > buf->byte_size - offset) return BSR_VK_ERR_INVALID_ARG;
    if (size == 0) return BSR_VK_OK;
    VkMappedMemoryRange r;
    memset(&r, 0, sizeof(r));
    r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    r.memory = buf->memory;
    r.offset = 0;
    r.size = VK_WHOLE_SIZE;
    return ctx->FlushMappedMemoryRanges(ctx->device, 1, &r) == VK_SUCCESS ? BSR_VK_OK : BSR_VK_ERR_SUBMIT;
}

int32_t bsr_vk_buffer_invalidate(BsrVkContext* ctx, BsrVkBuffer* buf, uint64_t offset, uint64_t size) {
    if (!ctx || !buf) return BSR_VK_ERR_INVALID_ARG;
    if (!buf->mapped_ptr || buf->is_coherent) return BSR_VK_OK;
    if (offset > buf->byte_size || size > buf->byte_size - offset) return BSR_VK_ERR_INVALID_ARG;
    if (size == 0) return BSR_VK_OK;
    VkMappedMemoryRange r;
    memset(&r, 0, sizeof(r));
    r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    r.memory = buf->memory;
    r.offset = 0;
    r.size = VK_WHOLE_SIZE;
    return ctx->InvalidateMappedMemoryRanges(ctx->device, 1, &r) == VK_SUCCESS ? BSR_VK_OK : BSR_VK_ERR_SUBMIT;
}

int32_t bsr_vk_pipeline_cache_load(BsrVkContext* ctx, const uint8_t* data, size_t size) {
    if (!ctx || !data || size == 0) return BSR_VK_ERR_INVALID_ARG;
    VkPipelineCacheCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    ci.initialDataSize = size;
    ci.pInitialData = data;
    VkPipelineCache new_cache = VK_NULL_HANDLE;
    if (ctx->CreatePipelineCache(ctx->device, &ci, NULL, &new_cache) != VK_SUCCESS) {
        return BSR_VK_ERR_SHADER;
    }
    if (ctx->pipeline_cache) ctx->DestroyPipelineCache(ctx->device, ctx->pipeline_cache, NULL);
    ctx->pipeline_cache = new_cache;
    return BSR_VK_OK;
}

int32_t bsr_vk_pipeline_cache_save(BsrVkContext* ctx, uint8_t* out_data, size_t out_cap, uint32_t* inout_size) {
    if (!ctx || !inout_size) return BSR_VK_ERR_INVALID_ARG;
    size_t needed = 0;
    VkResult vr = ctx->GetPipelineCacheData(ctx->device, ctx->pipeline_cache, &needed, NULL);
    if (vr != VK_SUCCESS) {
        return BSR_VK_ERR_SUBMIT;
    }
    if (!out_data || out_cap < needed || *inout_size < needed) {
        *inout_size = (uint32_t)needed;
        return BSR_VK_ERR_INVALID_ARG;
    }
    size_t sz = out_cap;
    vr = ctx->GetPipelineCacheData(ctx->device, ctx->pipeline_cache, &sz, out_data);
    if (vr != VK_SUCCESS) {
        return BSR_VK_ERR_SUBMIT;
    }
    *inout_size = (uint32_t)sz;
    return BSR_VK_OK;
}

static int32_t create_pipeline_raw(
    BsrVkContext* ctx,
    const uint32_t* spirv_words,
    size_t word_count,
    const BsrSpecConstants* spec,
    BsrVkPipeline** out_pipe
) {
    if (!ctx || !spirv_words || word_count < 5 || !out_pipe) return BSR_VK_ERR_INVALID_ARG;
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = word_count * sizeof(uint32_t);
    smci.pCode = spirv_words;
    VkShaderModule module = VK_NULL_HANDLE;
    VkResult vr = ctx->CreateShaderModule(ctx->device, &smci, NULL, &module);
    if (vr != VK_SUCCESS) { set_error(BSR_VK_ERR_SHADER); return BSR_VK_ERR_SHADER; }

    VkSpecializationMapEntry entries[5];
    VkSpecializationInfo spec_info;
    memset(&spec_info, 0, sizeof(spec_info));
    for (uint32_t i = 0; i < 5; i++) {
        entries[i].constantID = i;
        entries[i].offset = i * sizeof(uint32_t);
        entries[i].size = sizeof(uint32_t);
    }
    if (spec) {
        spec_info.mapEntryCount = 5;
        spec_info.pMapEntries = entries;
        spec_info.dataSize = sizeof(BsrSpecConstants);
        spec_info.pData = spec;
    }

    VkPipelineShaderStageCreateInfo stage;
    memset(&stage, 0, sizeof(stage));
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";
    stage.pSpecializationInfo = spec ? &spec_info : NULL;

    VkComputePipelineCreateInfo pci;
    memset(&pci, 0, sizeof(pci));
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.stage = stage;
    pci.layout = ctx->pipeline_layout;

    VkPipeline vkpipe = VK_NULL_HANDLE;
    vr = ctx->CreateComputePipelines(ctx->device, ctx->pipeline_cache, 1, &pci, NULL, &vkpipe);
    ctx->DestroyShaderModule(ctx->device, module, NULL);
    if (vr != VK_SUCCESS) {
        set_error(BSR_VK_ERR_SHADER);
        return BSR_VK_ERR_SHADER;
    }
    BsrVkPipeline* pipe = (BsrVkPipeline*)calloc(1, sizeof(BsrVkPipeline));
    if (!pipe) { ctx->DestroyPipeline(ctx->device, vkpipe, NULL); set_error(BSR_VK_ERR_OOM); return BSR_VK_ERR_OOM; }
    pipe->pipeline = vkpipe;
    *out_pipe = pipe;
    return BSR_VK_OK;
}

BsrVkPipeline* bsr_vk_pipeline_create(
    BsrVkContext* ctx,
    const uint32_t* spirv_words,
    size_t spirv_word_count,
    const BsrSpecConstants* spec
) {
    set_error(BSR_VK_OK);
    BsrVkPipeline* pipe = NULL;
    int32_t r = create_pipeline_raw(ctx, spirv_words, spirv_word_count, spec, &pipe);
    if (r != BSR_VK_OK) return NULL;
    return pipe;
}

void bsr_vk_pipeline_destroy(BsrVkContext* ctx, BsrVkPipeline* pipe) {
    if (!pipe) return;
    if (ctx && ctx->device && pipe->pipeline && ctx->DestroyPipeline) {
        ctx->DestroyPipeline(ctx->device, pipe->pipeline, NULL);
    }
    free(pipe);
}

static void emit_compute_barrier(BsrVkContext* ctx, VkCommandBuffer cmd) {
    if (ctx->caps.has_sync2 && ctx->CmdPipelineBarrier2) {
        VkMemoryBarrier2 mb2;
        memset(&mb2, 0, sizeof(mb2));
        mb2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb2.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        mb2.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb2.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        VkDependencyInfo dep;
        memset(&dep, 0, sizeof(dep));
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb2;
        ctx->CmdPipelineBarrier2(cmd, &dep);
    } else {
        VkMemoryBarrier mb;
        memset(&mb, 0, sizeof(mb));
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        ctx->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
}

static int32_t execute_schedule_impl(
    BsrVkContext* ctx,
    const BsrDispatchOp* ops,
    size_t num_ops,
    uint64_t* out_gpu_ns,
    uint64_t* out_op_ns,
    size_t out_op_cap,
    int profile
) {
    set_error(BSR_VK_OK);
    if (out_gpu_ns) *out_gpu_ns = 0;
    if (out_op_ns && out_op_cap > 0) {
        for (size_t i = 0; i < out_op_cap; i++) out_op_ns[i] = 0;
    }
    if (!ctx || (!ops && num_ops > 0)) { set_error(BSR_VK_ERR_INVALID_ARG); return BSR_VK_ERR_INVALID_ARG; }
    if (num_ops == 0) return BSR_VK_OK;

    int do_profile = profile && out_gpu_ns && out_op_ns && out_op_cap >= num_ops &&
                     ctx->has_timestamps && ctx->timestamp_pool && ctx->CmdResetQueryPool &&
                     ctx->CmdWriteTimestamp && ctx->GetQueryPoolResults && (num_ops + 1 <= 256);
    uint64_t raw_ticks[257];

    if (ctx->ResetCommandBuffer(ctx->cmd, 0) != VK_SUCCESS) { set_error(BSR_VK_ERR_SUBMIT); return BSR_VK_ERR_SUBMIT; }
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (ctx->BeginCommandBuffer(ctx->cmd, &bi) != VK_SUCCESS) { set_error(BSR_VK_ERR_SUBMIT); return BSR_VK_ERR_SUBMIT; }

    if (do_profile) {
        ctx->CmdResetQueryPool(ctx->cmd, ctx->timestamp_pool, 0, (uint32_t)(num_ops + 1));
        ctx->CmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->timestamp_pool, 0);
    }

    for (size_t i = 0; i < num_ops; i++) {
        const BsrDispatchOp* op = &ops[i];
        BsrVkPipeline* pipe = (BsrVkPipeline*)(uintptr_t)op->pipeline;
        if (!pipe || !pipe->pipeline) {
            ctx->EndCommandBuffer(ctx->cmd);
            set_error(BSR_VK_ERR_INVALID_ARG);
            return BSR_VK_ERR_INVALID_ARG;
        }
        if (op->barrier_before) emit_compute_barrier(ctx, ctx->cmd);
        ctx->CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
        ctx->CmdPushConstants(ctx->cmd, ctx->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                              sizeof(BsrPushConstants), &op->pc);
        ctx->CmdDispatch(ctx->cmd, op->group_x, op->group_y, op->group_z);
        if (do_profile) {
            ctx->CmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                   ctx->timestamp_pool, (uint32_t)(i + 1));
        }
    }

    if (ctx->EndCommandBuffer(ctx->cmd) != VK_SUCCESS) { set_error(BSR_VK_ERR_SUBMIT); return BSR_VK_ERR_SUBMIT; }

    if (ctx->ResetFences(ctx->device, 1, &ctx->fence) != VK_SUCCESS) { set_error(BSR_VK_ERR_SUBMIT); return BSR_VK_ERR_SUBMIT; }
    VkResult vr;
    if (ctx->caps.has_sync2 && ctx->QueueSubmit2) {
        VkCommandBufferSubmitInfo cbsi;
        memset(&cbsi, 0, sizeof(cbsi));
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = ctx->cmd;
        VkSubmitInfo2 si2;
        memset(&si2, 0, sizeof(si2));
        si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si2.commandBufferInfoCount = 1;
        si2.pCommandBufferInfos = &cbsi;
        vr = ctx->QueueSubmit2(ctx->queue, 1, &si2, ctx->fence);
    } else {
        VkSubmitInfo si;
        memset(&si, 0, sizeof(si));
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx->cmd;
        vr = ctx->QueueSubmit(ctx->queue, 1, &si, ctx->fence);
    }
    if (vr != VK_SUCCESS) { set_error(BSR_VK_ERR_SUBMIT); return BSR_VK_ERR_SUBMIT; }
    vr = ctx->WaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
    if (vr != VK_SUCCESS) { set_error(BSR_VK_ERR_SUBMIT); return BSR_VK_ERR_SUBMIT; }

    if (do_profile) {
        size_t count = num_ops + 1;
        VkResult qr = ctx->GetQueryPoolResults(ctx->device, ctx->timestamp_pool, 0, (uint32_t)count,
                                               count * sizeof(uint64_t), raw_ticks, sizeof(uint64_t),
                                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (qr == VK_SUCCESS) {
            uint64_t mask = (ctx->timestamp_valid_bits >= 64) ? ~0ull : ((1ull << ctx->timestamp_valid_bits) - 1ull);
            uint64_t total = 0;
            for (size_t i = 0; i < num_ops; i++) {
                uint64_t delta = (raw_ticks[i + 1] - raw_ticks[i]) & mask;
                uint64_t ns = (uint64_t)((double)delta * (double)ctx->timestamp_period + 0.5);
                out_op_ns[i] = ns;
                total += ns;
            }
            *out_gpu_ns = total;
        }
    }
    return BSR_VK_OK;
}

int32_t bsr_vk_execute_schedule(
    BsrVkContext* ctx,
    const BsrDispatchOp* ops,
    size_t num_ops,
    uint64_t* out_gpu_ns
) {
    return execute_schedule_impl(ctx, ops, num_ops, out_gpu_ns, NULL, 0, 0);
}

int32_t bsr_vk_execute_schedule_profile(
    BsrVkContext* ctx,
    const BsrDispatchOp* ops,
    size_t num_ops,
    uint64_t* out_gpu_ns,
    uint64_t* out_op_ns,
    size_t out_op_cap
) {
    return execute_schedule_impl(ctx, ops, num_ops, out_gpu_ns, out_op_ns, out_op_cap, 1);
}

int32_t bsr_vk_smoke_test(BsrVkContext* ctx, uint32_t* out_sum) {
    set_error(BSR_VK_OK);
    if (!ctx || !out_sum) { set_error(BSR_VK_ERR_INVALID_ARG); return BSR_VK_ERR_INVALID_ARG; }
    if (!ctx->caps.has_bda) { set_error(BSR_VK_ERR_MISSING_FEATURE); return BSR_VK_ERR_MISSING_FEATURE; }

    const uint64_t count = 256;
    const uint64_t bytes = count * sizeof(uint32_t);
    BsrVkBuffer* buf = bsr_vk_buffer_create(ctx, bytes, 1);
    if (!buf) return bsr_vk_last_error();
    BsrVkPipeline* pipe = NULL;
    int32_t r = create_pipeline_raw(ctx, BSR_SMOKE_SPV, BSR_SMOKE_SPV_WORDS, NULL, &pipe);
    if (r != BSR_VK_OK) {
        bsr_vk_buffer_destroy(ctx, buf);
        return r;
    }
    BsrDispatchOp op;
    memset(&op, 0, sizeof(op));
    op.pipeline = (uint64_t)(uintptr_t)pipe;
    op.pc.dst_ptr = buf->bda;
    op.pc.width = (uint32_t)count;
    op.pc.height = 1;
    op.group_x = (uint32_t)((count + 63) / 64);
    op.group_y = 1;
    op.group_z = 1;
    uint64_t ns = 0;
    r = bsr_vk_execute_schedule(ctx, &op, 1, &ns);
    if (r == BSR_VK_OK) {
        r = bsr_vk_buffer_invalidate(ctx, buf, 0, bytes);
    }
    uint32_t* vals = (uint32_t*)buf->mapped_ptr;
    uint32_t sum = 0;
    if (r == BSR_VK_OK) {
        if (!vals) {
            r = BSR_VK_ERR_VERIFY;
        } else {
            for (uint32_t i = 0; i < (uint32_t)count; i++) {
                if (vals[i] != i * 3u + 1u) {
                    r = BSR_VK_ERR_VERIFY;
                    break;
                }
                sum += vals[i];
            }
        }
    }
    bsr_vk_pipeline_destroy(ctx, pipe);
    bsr_vk_buffer_destroy(ctx, buf);
    if (r != BSR_VK_OK) { set_error(r); return r; }
    *out_sum = sum;
    return BSR_VK_OK;
}
