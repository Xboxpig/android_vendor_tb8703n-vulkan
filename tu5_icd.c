/*
 * tu5_icd.c — TB8703N-M207 custom minimal Vulkan ICD for Adreno 506 (a5xx).
 *
 * Upstream turnip refuses gen5 (tu_physical_device_init() only accepts
 * fd_dev_gen 6/7; m158a recorded that as a hard fact).  This is a bespoke
 * a5xx ICD that talks straight to the mainline drm/msm submit uAPI — the
 * SAME kernel path the proven Freedreno GLES stack (m96/m130a, 18000-frame
 * zero-fault soak) already exercises on this device.  Scope is a minimal
 * viable bring-up per USER_OVERRIDE_LIVE.md (2026-08-18) item 2:
 *
 *   m207a  ICD loads under the Android hwvulkan HAL ABI, vkCreateInstance ok
 *   m207b  vkEnumeratePhysicalDevices -> FD506, real CHIP_ID from GET_PARAM
 *   m207c  queue + command buffer -> MSM_GEM_SUBMIT lands on silicon, the
 *          CP executes a CP_MEM_WRITE, the fence retires, sentinel reads back
 *   m207d  present path (later; needs VK_ANDROID_native_buffer + gralloc)
 *
 * This exposes the standard Android ICD entry symbol `HMI`
 * (HAL_MODULE_INFO_SYM) so frameworks/native/vulkan/libvulkan loads it
 * exactly like any vendor Vulkan driver.  Everything the loader marks as an
 * unconditionally-required proc (driver_gen.cpp) is implemented; optional
 * KHR/ANDROID extensions are simply not advertised, so their required-ext
 * procs are never demanded.
 */

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/system_properties.h>
#include <time.h>
#include <unistd.h>

#include <drm/drm.h>
#include <drm/msm_drm.h>

#include <hardware/hwvulkan.h>
#include <vulkan/vulkan.h>
/* m217 (SPEC-VULKAN-01 m2xx-wsi): the loader-internal Android WSI extension.
 * The struct carries buffer_handle_t of the gralloc (minigbm cros_gralloc)
 * buffer; data[0] is the dmabuf fd we PRIME-import. */
#include <vulkan/vk_android_native_buffer.h>

/* a5xx register + PM4 opcode definitions (Mesa generated headers,
 * external/mesa3d/tb8703n-generated/...; MIT).  Same definitions the proven
 * on-device Freedreno GLES stack was built from.  The headers' inline
 * emitters reference two tiny Mesa util helpers; provide local shims. */
static inline uint32_t fui(float f) {
    union {
        float f;
        uint32_t u;
    } v = {.f = f};
    return v.u;
}
static inline uint16_t _mesa_float_to_half(float f) {
    /* minimal round-to-nearest float->fp16; only referenced by header
     * inlines this ICD never calls */
    uint32_t u = fui(f);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}
#include "adreno_common.xml.h"
#include "adreno_pm4.xml.h"
#include "a5xx.xml.h"

#define TU5_VENDOR_ID 0x5143u /* Qualcomm */
#define TU5_DUMMY_HANDLE 0x7b57b500u /* tagged non-NULL non-dispatchable */

/* ---- logging ------------------------------------------------------------ */
static void tu5_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "TB8703N-M207/icd: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

/* ---- a5xx PM4 packet helpers (mirrors freedreno_pm4.h) ------------------
 * Opcode values (CP_MEM_WRITE, CP_BLIT, …) come from adreno_pm4.xml.h. */
#define CP_TYPE7_PKT 0x70000000u

static inline unsigned tu5_odd_parity(unsigned val) {
    val ^= val >> 16;
    val ^= val >> 8;
    val ^= val >> 4;
    val &= 0xf;
    return (~0x6996u >> val) & 1u;
}
static inline uint32_t tu5_pkt7(uint8_t opcode, uint16_t cnt) {
    return CP_TYPE7_PKT | cnt | (tu5_odd_parity(cnt) << 15) |
           ((opcode & 0x7f) << 16) | (tu5_odd_parity(opcode) << 23);
}
#define CP_TYPE4_PKT 0x40000000u
static inline uint32_t tu5_pkt4(uint32_t regindx, uint16_t cnt) {
    return CP_TYPE4_PKT | cnt | (tu5_odd_parity(cnt) << 7) |
           ((regindx & 0x3ffff) << 8) | (tu5_odd_parity(regindx) << 27);
}

/* ---- dispatchable object headers ---------------------------------------- */
/* Every Vulkan dispatchable handle must begin with hwvulkan_dispatch_t whose
 * `magic` is HWVULKAN_DISPATCH_MAGIC on return; the loader overwrites vtbl. */

typedef struct tu5_instance {
    hwvulkan_dispatch_t dispatch;
} tu5_instance;

typedef struct tu5_phys_device {
    hwvulkan_dispatch_t dispatch;
    tu5_instance *instance;
    uint32_t chip_id;     /* MSM_PARAM_CHIP_ID */
    uint32_t gpu_id;      /* derived: 506 */
    uint64_t gmem_size;
    uint64_t va_start;
    uint64_t va_size;
} tu5_phys_device;

typedef struct tu5_device {
    hwvulkan_dispatch_t dispatch;
    tu5_phys_device *pdev;
    int fd;               /* /dev/dri/renderD128 */
    uint32_t queue_id;    /* SUBMITQUEUE_NEW */
    uint32_t last_fence;  /* m217: seqno of most recent submit (present drain) */
} tu5_device;

typedef struct tu5_queue {
    hwvulkan_dispatch_t dispatch;
    tu5_device *dev;
} tu5_queue;

/* a5xx BO wrapper */
typedef struct tu5_bo {
    uint32_t handle;
    uint64_t iova;
    uint64_t size;
    void *map;
} tu5_bo;

#define TU5_MAX_BOS 64
#define TU5_CS_SIZE 32768u /* bytes; 8192 dwords of recording space */

typedef struct tu5_cmdbuf {
    hwvulkan_dispatch_t dispatch;
    tu5_device *dev;
    tu5_bo cmd;           /* cmdstream BO */
    tu5_bo data;          /* sentinel target BO */
    tu5_bo res;           /* m217: shader+vertex staging (lazily allocated) */
    uint32_t *cs;         /* base of cmd.map */
    uint32_t dwords;      /* recorded dword count */
    uint32_t last_fence;  /* fence seqno from the most recent submit */
    int setup_2d;         /* 2D-engine setup block already recorded */
    int oom;              /* recording overflow — submit will fail */
    /* m217: renderpass recording state (set by CmdBeginRenderPass) */
    struct tu5_image *rt;
    int have_clear;
    uint8_t clear_rgba[4];
    uint32_t nbos;        /* BO reference table for MSM_GEM_SUBMIT */
    struct drm_msm_gem_submit_bo bos[TU5_MAX_BOS];
} tu5_cmdbuf;

/* ---- m208b: real memory / buffer / image / fence objects ---------------- */
typedef struct tu5_memory {
    tu5_bo bo;
    tu5_device *dev;
} tu5_memory;

typedef struct tu5_buffer {
    VkDeviceSize size;
    tu5_memory *mem;
    VkDeviceSize off;
} tu5_buffer;

typedef struct tu5_image {
    uint32_t w, h;
    uint32_t pitch;   /* bytes, 256-aligned (fd5 linear pitch rule, cpp=4) */
    VkFormat fmt;     /* RGBA8/BGRA8 family only in this bring-up */
    uint64_t size;
    tu5_memory *mem;
    VkDeviceSize off;
    /* m217: gralloc/ANB dmabuf import (VkNativeBufferANDROID).  Imported
     * images own their GEM handle (PRIME_FD_TO_HANDLE) instead of a
     * tu5_memory binding.  GPU-02 discipline: the handle is held for the
     * whole VkImage lifetime — iova cache lifetime == object lifetime. */
    int imported;
    uint32_t gem_handle;
    uint64_t iova;
} tu5_image;

/* m217: real (thin) view/framebuffer objects so the standard renderpass API
 * shape can carry the render target from the app/swapchain to CmdDraw. */
typedef struct tu5_image_view {
    tu5_image *img;
} tu5_image_view;

typedef struct tu5_framebuffer {
    tu5_image *img;
    uint32_t w, h;
} tu5_framebuffer;

static int tu5_image_target(const tu5_image *im, uint64_t *iova,
                            uint32_t *handle);

typedef struct tu5_fence {
    uint32_t seqno;
    int submitted;
    tu5_device *dev;
} tu5_fence;

/* Single static physical device — this port targets exactly one A506. */
static tu5_phys_device g_pdev;
static int g_pdev_ready = 0;

/* ---- drm/msm helpers ---------------------------------------------------- */
static int msm_get_param(int fd, uint32_t param, uint64_t *out) {
    struct drm_msm_param req = {.pipe = MSM_PIPE_3D0, .param = param};
    int r = ioctl(fd, DRM_IOCTL_MSM_GET_PARAM, &req);
    if (r) return -errno;
    *out = req.value;
    return 0;
}

static int msm_bo_new(int fd, uint64_t size, uint32_t flags, tu5_bo *bo) {
    memset(bo, 0, sizeof(*bo));
    struct drm_msm_gem_new gn = {.size = size, .flags = flags};
    if (ioctl(fd, DRM_IOCTL_MSM_GEM_NEW, &gn)) return -errno;
    bo->handle = gn.handle;
    bo->size = size;

    struct drm_msm_gem_info gi = {.handle = gn.handle, .info = MSM_INFO_GET_IOVA};
    if (ioctl(fd, DRM_IOCTL_MSM_GEM_INFO, &gi)) return -errno;
    bo->iova = gi.value;

    struct drm_msm_gem_info go = {.handle = gn.handle, .info = MSM_INFO_GET_OFFSET};
    if (ioctl(fd, DRM_IOCTL_MSM_GEM_INFO, &go)) return -errno;

    void *map = mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, go.value);
    if (map == MAP_FAILED) return -errno;
    bo->map = map;
    return 0;
}

static void msm_bo_del(int fd, tu5_bo *bo) {
    if (bo->map) munmap(bo->map, bo->size);
    if (bo->handle) {
        struct drm_gem_close c = {.handle = bo->handle};
        ioctl(fd, DRM_IOCTL_GEM_CLOSE, &c);
    }
    memset(bo, 0, sizeof(*bo));
}

/* Open the msm render node and populate g_pdev once. */
static int tu5_probe_gpu(void) {
    if (g_pdev_ready) return 0;
    int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        tu5_log("open renderD128 failed: %s", strerror(errno));
        return -errno;
    }
    uint64_t chip = 0, gmem = 0, va_start = 0, va_size = 0;
    if (msm_get_param(fd, MSM_PARAM_CHIP_ID, &chip)) {
        tu5_log("GET_PARAM CHIP_ID failed: %s", strerror(errno));
        close(fd);
        return -EINVAL;
    }
    msm_get_param(fd, MSM_PARAM_GMEM_SIZE, &gmem);
    msm_get_param(fd, MSM_PARAM_VA_START, &va_start);
    msm_get_param(fd, MSM_PARAM_VA_SIZE, &va_size);

    memset(&g_pdev, 0, sizeof(g_pdev));
    g_pdev.dispatch.magic = HWVULKAN_DISPATCH_MAGIC;
    g_pdev.chip_id = (uint32_t)chip;
    /* chip_id byte layout: [core][major][minor][patch]; a5xx A506 = 05 00 06 */
    unsigned core = (chip >> 24) & 0xff, major = (chip >> 16) & 0xff,
             minor = (chip >> 8) & 0xff;
    g_pdev.gpu_id = core * 100 + major * 10 + minor; /* 506 */
    g_pdev.gmem_size = gmem;
    g_pdev.va_start = va_start;
    g_pdev.va_size = va_size;
    g_pdev_ready = 1;
    tu5_log("probe: chip_id=0x%08x -> A%u gmem=%lluKiB va=[0x%llx +0x%llx)",
            g_pdev.chip_id, g_pdev.gpu_id, (unsigned long long)(gmem / 1024),
            (unsigned long long)va_start, (unsigned long long)va_size);
    close(fd); /* per-device fd is opened again in CreateDevice */
    return 0;
}

/* ---- forward decls for the proc table ----------------------------------- */
static PFN_vkVoidFunction tu5_GetInstanceProcAddr(VkInstance, const char *);
static PFN_vkVoidFunction tu5_GetDeviceProcAddr(VkDevice, const char *);
static VkResult tu5_wait_seqno(tu5_device *dev, uint32_t seqno,
                               uint64_t timeout_ns);

/* ---- instance-level -----------------------------------------------------  */
static VkResult tu5_EnumerateInstanceExtensionProperties(
    const char *layer, uint32_t *count, VkExtensionProperties *props) {
    (void)layer;
    (void)props;
    *count = 0; /* no instance extensions advertised in this bring-up */
    return VK_SUCCESS;
}

static VkResult tu5_CreateInstance(const VkInstanceCreateInfo *info,
                                   const VkAllocationCallbacks *alloc,
                                   VkInstance *out) {
    (void)info;
    (void)alloc;
    tu5_instance *inst = calloc(1, sizeof(*inst));
    if (!inst) return VK_ERROR_OUT_OF_HOST_MEMORY;
    inst->dispatch.magic = HWVULKAN_DISPATCH_MAGIC;
    if (tu5_probe_gpu()) {
        free(inst);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    g_pdev.instance = inst;
    *out = (VkInstance)inst;
    tu5_log("vkCreateInstance ok");
    return VK_SUCCESS;
}

static void tu5_DestroyInstance(VkInstance instance,
                                const VkAllocationCallbacks *alloc) {
    (void)alloc;
    free(instance);
}

static VkResult tu5_EnumeratePhysicalDevices(VkInstance instance,
                                             uint32_t *count,
                                             VkPhysicalDevice *devs) {
    (void)instance;
    if (!devs) {
        *count = 1;
        return VK_SUCCESS;
    }
    if (*count < 1) return VK_INCOMPLETE;
    devs[0] = (VkPhysicalDevice)&g_pdev;
    *count = 1;
    return VK_SUCCESS;
}

static void tu5_GetPhysicalDeviceProperties(VkPhysicalDevice pd,
                                            VkPhysicalDeviceProperties *p) {
    tu5_phys_device *dev = (tu5_phys_device *)pd;
    memset(p, 0, sizeof(*p));
    p->apiVersion = VK_MAKE_VERSION(1, 1, 0);
    p->driverVersion = 207; /* M207 */
    p->vendorID = TU5_VENDOR_ID;
    p->deviceID = dev->chip_id;
    p->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    snprintf(p->deviceName, sizeof(p->deviceName),
             "TB8703N FD506 (Adreno %u, a5xx) [M207 custom ICD]", dev->gpu_id);
    /* Minimal but self-consistent limits for a bring-up device. */
    p->limits.maxImageDimension2D = 4096;
    p->limits.maxComputeWorkGroupInvocations = 1024;
    p->limits.maxMemoryAllocationCount = 4096;
    p->limits.bufferImageGranularity = 1;
    p->limits.minMemoryMapAlignment = 4096;
    p->limits.minUniformBufferOffsetAlignment = 64;
    p->limits.minStorageBufferOffsetAlignment = 4;
    p->limits.maxComputeWorkGroupCount[0] = 65535;
    p->limits.maxComputeWorkGroupCount[1] = 65535;
    p->limits.maxComputeWorkGroupCount[2] = 65535;
    p->limits.maxComputeWorkGroupSize[0] = 1024;
    p->limits.maxComputeWorkGroupSize[1] = 1024;
    p->limits.maxComputeWorkGroupSize[2] = 64;
}

static void tu5_GetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice pd, uint32_t *count, VkQueueFamilyProperties *props) {
    (void)pd;
    if (!props) {
        *count = 1;
        return;
    }
    if (*count < 1) return;
    memset(&props[0], 0, sizeof(props[0]));
    props[0].queueFlags =
        VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    props[0].queueCount = 1;
    props[0].timestampValidBits = 48;
    props[0].minImageTransferGranularity = (VkExtent3D){1, 1, 1};
    *count = 1;
}

static void tu5_GetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties *m) {
    (void)pd;
    memset(m, 0, sizeof(*m));
    m->memoryHeapCount = 1;
    m->memoryHeaps[0].size = 512ull * 1024 * 1024;
    m->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    m->memoryTypeCount = 1;
    m->memoryTypes[0].heapIndex = 0;
    m->memoryTypes[0].propertyFlags =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
}

static void tu5_GetPhysicalDeviceFeatures(VkPhysicalDevice pd,
                                          VkPhysicalDeviceFeatures *f) {
    (void)pd;
    memset(f, 0, sizeof(*f));
}

static void tu5_GetPhysicalDeviceFormatProperties(
    VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties *props) {
    (void)pd;
    (void)fmt;
    memset(props, 0, sizeof(*props));
}

static VkResult tu5_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice pd, const char *layer, uint32_t *count,
    VkExtensionProperties *props) {
    (void)pd;
    (void)layer;
    /* m217: VK_ANDROID_native_buffer makes the real loader expose
     * VK_KHR_swapchain to apps and route swapchain images through our
     * gralloc import + Acquire/QueueSignalRelease hooks.  specVersion 7:
     * the pre-usage2 contract — the loader then falls back to the plain
     * vkGetSwapchainGrallocUsageANDROID getter this ICD implements. */
    static const VkExtensionProperties exts[] = {
        {VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME, 7},
    };
    const uint32_t n = sizeof(exts) / sizeof(exts[0]);
    if (!props) {
        *count = n;
        return VK_SUCCESS;
    }
    uint32_t copy = (*count < n) ? *count : n;
    memcpy(props, exts, copy * sizeof(exts[0]));
    *count = copy;
    return copy < n ? VK_INCOMPLETE : VK_SUCCESS;
}

/* ---- device-level ------------------------------------------------------- */
static VkResult tu5_CreateDevice(VkPhysicalDevice pd,
                                 const VkDeviceCreateInfo *info,
                                 const VkAllocationCallbacks *alloc,
                                 VkDevice *out) {
    (void)info;
    (void)alloc;
    tu5_phys_device *phys = (tu5_phys_device *)pd;
    tu5_device *dev = calloc(1, sizeof(*dev));
    if (!dev) return VK_ERROR_OUT_OF_HOST_MEMORY;
    dev->dispatch.magic = HWVULKAN_DISPATCH_MAGIC;
    dev->pdev = phys;
    dev->fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (dev->fd < 0) {
        free(dev);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    struct drm_msm_submitqueue sq = {.flags = 0, .prio = 0};
    if (ioctl(dev->fd, DRM_IOCTL_MSM_SUBMITQUEUE_NEW, &sq)) {
        tu5_log("SUBMITQUEUE_NEW failed: %s", strerror(errno));
        close(dev->fd);
        free(dev);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    dev->queue_id = sq.id;
    *out = (VkDevice)dev;
    tu5_log("vkCreateDevice ok (fd=%d queue_id=%u)", dev->fd, dev->queue_id);
    return VK_SUCCESS;
}

static void tu5_DestroyDevice(VkDevice device,
                              const VkAllocationCallbacks *alloc) {
    (void)alloc;
    tu5_device *dev = (tu5_device *)device;
    if (!dev) return;
    /* SUBMITQUEUE_CLOSE takes the id by value (__u32), not a struct. */
    ioctl(dev->fd, DRM_IOCTL_MSM_SUBMITQUEUE_CLOSE, &dev->queue_id);
    close(dev->fd);
    free(dev);
}

static tu5_queue g_queue; /* single queue, family 0, index 0 */
static void tu5_GetDeviceQueue(VkDevice device, uint32_t family, uint32_t idx,
                               VkQueue *out) {
    (void)family;
    (void)idx;
    g_queue.dispatch.magic = HWVULKAN_DISPATCH_MAGIC;
    g_queue.dev = (tu5_device *)device;
    *out = (VkQueue)&g_queue;
}

static VkResult tu5_AllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo *info,
    VkCommandBuffer *out) {
    tu5_device *dev = (tu5_device *)device;
    for (uint32_t i = 0; i < info->commandBufferCount; i++) {
        tu5_cmdbuf *cb = calloc(1, sizeof(*cb));
        if (!cb) return VK_ERROR_OUT_OF_HOST_MEMORY;
        cb->dispatch.magic = HWVULKAN_DISPATCH_MAGIC;
        cb->dev = dev;
        out[i] = (VkCommandBuffer)cb;
    }
    return VK_SUCCESS;
}

static VkResult tu5_BeginCommandBuffer(VkCommandBuffer cb_,
                                       const VkCommandBufferBeginInfo *info) {
    (void)info;
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    tu5_device *dev = cb->dev;
    if (!cb->cmd.map && msm_bo_new(dev->fd, TU5_CS_SIZE, MSM_BO_WC, &cb->cmd))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!cb->data.map && msm_bo_new(dev->fd, 4096, MSM_BO_WC, &cb->data))
        return VK_ERROR_INITIALIZATION_FAILED;
    cb->cs = (uint32_t *)cb->cmd.map;
    cb->dwords = 0;
    cb->setup_2d = 0;
    cb->oom = 0;
    cb->rt = NULL;
    cb->have_clear = 0;
    cb->nbos = 2;
    cb->bos[0] = (struct drm_msm_gem_submit_bo){
        .flags = MSM_SUBMIT_BO_READ, .handle = cb->cmd.handle,
        .presumed = cb->cmd.iova};
    cb->bos[1] = (struct drm_msm_gem_submit_bo){
        .flags = MSM_SUBMIT_BO_WRITE, .handle = cb->data.handle,
        .presumed = cb->data.iova};
    return VK_SUCCESS;
}

/* Track a BO reference for this recording (dedup by handle, OR flags). */
static void tu5_cb_use_handle(tu5_cmdbuf *cb, uint32_t handle, uint64_t iova,
                              uint32_t flags) {
    for (uint32_t i = 0; i < cb->nbos; i++) {
        if (cb->bos[i].handle == handle) {
            cb->bos[i].flags |= flags;
            return;
        }
    }
    if (cb->nbos == TU5_MAX_BOS) {
        cb->oom = 1;
        return;
    }
    cb->bos[cb->nbos++] = (struct drm_msm_gem_submit_bo){
        .flags = flags, .handle = handle, .presumed = iova};
}

static void tu5_cb_use_bo(tu5_cmdbuf *cb, const tu5_bo *bo, uint32_t flags) {
    tu5_cb_use_handle(cb, bo->handle, bo->iova, flags);
}

/* Reserve `n` dwords of recording space. */
static uint32_t *tu5_cs_reserve(tu5_cmdbuf *cb, uint32_t n) {
    if (cb->dwords + n > TU5_CS_SIZE / 4 - 16) {
        cb->oom = 1;
        return NULL;
    }
    uint32_t *p = cb->cs + cb->dwords;
    cb->dwords += n;
    return p;
}

/* Vendor recording command: append a CP_MEM_WRITE of `value` into the
 * command buffer's sentinel BO.  Proves user-authored a5xx cmdstream reaches
 * and is executed by the CP. */
typedef void (*PFN_tu5CmdWriteSentinel)(VkCommandBuffer, uint32_t);
static void tu5_CmdWriteSentinel(VkCommandBuffer cb_, uint32_t value) {
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    uint32_t *p = tu5_cs_reserve(cb, 4);
    if (!p) return;
    *p++ = tu5_pkt7(CP_MEM_WRITE, 3);
    *p++ = (uint32_t)(cb->data.iova & 0xffffffffu);
    *p++ = (uint32_t)(cb->data.iova >> 32);
    *p++ = value;
    ((volatile uint32_t *)cb->data.map)[0] = 0; /* clear target */
}

static void tu5_emit_2d_epilogue(tu5_cmdbuf *cb);

static VkResult tu5_EndCommandBuffer(VkCommandBuffer cb_) {
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    if (cb->setup_2d) tu5_emit_2d_epilogue(cb);
    return cb->oom ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}

/* ---- m208b: a5xx 2D blitter emission (reference: fd5_blitter.c) ---------- */

static void tu5_cs_pkt4(tu5_cmdbuf *cb, uint32_t reg, const uint32_t *vals,
                        uint32_t n) {
    uint32_t *p = tu5_cs_reserve(cb, n + 1);
    if (!p) return;
    *p++ = tu5_pkt4(reg, (uint16_t)n);
    for (uint32_t i = 0; i < n; i++) *p++ = vals[i];
}
static void tu5_cs_pkt4_1(tu5_cmdbuf *cb, uint32_t reg, uint32_t val) {
    tu5_cs_pkt4(cb, reg, &val, 1);
}
static void tu5_cs_pkt7(tu5_cmdbuf *cb, uint8_t op, const uint32_t *vals,
                        uint32_t n) {
    uint32_t *p = tu5_cs_reserve(cb, n + 1);
    if (!p) return;
    *p++ = tu5_pkt7(op, (uint16_t)n);
    for (uint32_t i = 0; i < n; i++) *p++ = vals[i];
}

/* m208c: full nondraw-batch context prologue, ported from Mesa's fd5 gallium
 * driver (fd5_emit_sysmem_prep -> fd5_emit_restore + the nondraw tail).
 * m208b showed the RB 2D pipe stalls (fence never retires) when CP_BLIT runs
 * on a bare context; fd5 always brackets nondraw/blit batches with this
 * state — most critically RB_CCU_CNTL bypass (0x10000000) so RB writes drain
 * through the CCU, plus the *_MODE_CNTL / *_DBG_ECO_CNTL defaults, cache
 * invalidate, LRZ flush and CCU color invalidate.  A506: gpu_id != 540
 * branch, num_sp_cores == 1 (freedreno_devices.py) -> POWER_CNTL = 0. */
static void tu5_emit_2d_prologue(tu5_cmdbuf *cb) {
    static const uint32_t zeros[6] = {0, 0, 0, 0, 0, 0};

    /* fd5_set_render_mode(BYPASS) — long (5-dword) form */
    uint32_t rm[5] = {CP_SET_RENDER_MODE_0_MODE(BYPASS), 0, 0, 0, 0};
    tu5_cs_pkt7(cb, CP_SET_RENDER_MODE, rm, 5);

    /* fd5_cache_flush: UCHE cache invalidate + WFI */
    uint32_t uche[5] = {0, 0, 0, 0, 0x00000012};
    tu5_cs_pkt4(cb, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, uche, 5);
    tu5_cs_pkt7(cb, CP_WAIT_FOR_IDLE, NULL, 0);

    /* fd5_emit_restore register block */
    tu5_cs_pkt4_1(cb, REG_A5XX_HLSQ_UPDATE_CNTL, 0x000fffff);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_RESTART_INDEX, 0xffffffff);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_RASTER_CNTL, 0x00000012);
    uint32_t pt[2] = {A5XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
                          A5XX_GRAS_SU_POINT_MINMAX_MAX(4092.0f),
                      A5XX_GRAS_SU_POINT_SIZE(0.5f)};
    tu5_cs_pkt4(cb, REG_A5XX_GRAS_SU_POINT_MINMAX, pt, 2);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SU_CONSERVATIVE_RAS_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_VS_CONFIG_MAX_CONST, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_FS_CONFIG_MAX_CONST, 0);
    tu5_cs_pkt4(cb, REG_A5XX_UNKNOWN_E292, zeros, 2);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_MODE_CNTL, 0x00000044);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_DBG_ECO_CNTL, 0x00100000);
    tu5_cs_pkt4_1(cb, REG_A5XX_VFD_MODE_CNTL, 0x00000000);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_MODE_CNTL, 0x0000001f);
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_MODE_CNTL, 0x0000001e);
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_DBG_ECO_CNTL, 0x40000800); /* !a540 */
    tu5_cs_pkt4_1(cb, REG_A5XX_TPL1_MODE_CNTL, 0x00000544);
    uint32_t hto[2] = {0x00000080, 0};
    tu5_cs_pkt4(cb, REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, hto, 2);
    tu5_cs_pkt4_1(cb, REG_A5XX_VPC_DBG_ECO_CNTL, 0x00000400);
    tu5_cs_pkt4_1(cb, REG_A5XX_HLSQ_MODE_CNTL, 0x00000001);
    tu5_cs_pkt4_1(cb, REG_A5XX_VPC_MODE_CNTL, 0x00000000);
    uint32_t ds[3] = {CP_SET_DRAW_STATE__0_COUNT(0) |
                          CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                          CP_SET_DRAW_STATE__0_GROUP_ID(0),
                      CP_SET_DRAW_STATE__1_ADDR_LO(0),
                      CP_SET_DRAW_STATE__2_ADDR_HI(0)};
    tu5_cs_pkt7(cb, CP_SET_DRAW_STATE, ds, 3);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SU_CONSERVATIVE_RAS_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SC_BIN_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SC_BIN_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_VPC_FS_PRIMITIVEID_CNTL, 0x000000ff);
    tu5_cs_pkt4_1(cb, REG_A5XX_VPC_SO_OVERRIDE,
                  A5XX_VPC_SO_OVERRIDE_SO_DISABLE);
    tu5_cs_pkt4(cb, REG_A5XX_VPC_SO_BUFFER_BASE_LO(0), zeros, 3);
    tu5_cs_pkt4(cb, REG_A5XX_VPC_SO_FLUSH_BASE_LO(0), zeros, 2);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_GS_PARAM, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_HS_PARAM, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_TPL1_TP_FS_ROTATION_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_UNKNOWN_E004, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SU_LAYERED, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_VPC_SO_BUF_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_VPC_SO_BUFFER_OFFSET(0), 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_GS_LAYERED, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_UNKNOWN_E5AB, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_UNKNOWN_E5C2, 0);
    tu5_cs_pkt4(cb, REG_A5XX_VPC_SO_BUFFER_BASE_LO(1), zeros, 3);
    tu5_cs_pkt4(cb, REG_A5XX_VPC_SO_BUFFER_OFFSET(1), zeros, 6);
    tu5_cs_pkt4(cb, REG_A5XX_VPC_SO_BUFFER_OFFSET(2), zeros, 6);
    tu5_cs_pkt4(cb, REG_A5XX_VPC_SO_BUFFER_OFFSET(3), zeros, 3);
    tu5_cs_pkt4_1(cb, REG_A5XX_UNKNOWN_E5DB, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_HS_CTRL_REG0, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_GS_CTRL_REG0, 0);
    tu5_cs_pkt4(cb, REG_A5XX_TPL1_VS_TEX_COUNT, zeros, 4);
    tu5_cs_pkt4(cb, REG_A5XX_TPL1_FS_TEX_COUNT, zeros, 2);
    tu5_cs_pkt4(cb, REG_A5XX_UNKNOWN_E7C0, zeros, 3);
    tu5_cs_pkt4(cb, REG_A5XX_UNKNOWN_E7C5, zeros, 3);
    tu5_cs_pkt4(cb, REG_A5XX_UNKNOWN_E7CA, zeros, 3);
    tu5_cs_pkt4(cb, REG_A5XX_UNKNOWN_E7CF, zeros, 3);
    tu5_cs_pkt4(cb, REG_A5XX_UNKNOWN_E7D4, zeros, 3);
    tu5_cs_pkt4(cb, REG_A5XX_UNKNOWN_E7D9, zeros, 3);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_CLEAR_CNTL, 0);

    /* fd5_emit_lrz_flush */
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_LRZ_CNTL, A5XX_GRAS_LRZ_CNTL_ENABLE);
    uint32_t lrz = CP_EVENT_WRITE_0_EVENT(LRZ_FLUSH);
    tu5_cs_pkt7(cb, CP_EVENT_WRITE, &lrz, 1);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_LRZ_CNTL, 0);

    /* fd5_emit_sysmem_prep nondraw tail */
    uint32_t zero = 0;
    tu5_cs_pkt7(cb, CP_SKIP_IB2_ENABLE_GLOBAL, &zero, 1);
    uint32_t ccui = CP_EVENT_WRITE_0_EVENT(PC_CCU_INVALIDATE_COLOR);
    tu5_cs_pkt7(cb, CP_EVENT_WRITE, &ccui, 1);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_POWER_CNTL, 0);  /* num_sp_cores - 1 */
    tu5_cs_pkt4_1(cb, REG_A5XX_VFD_POWER_CNTL, 0);
    tu5_cs_pkt7(cb, CP_WAIT_FOR_IDLE, NULL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_CCU_CNTL, 0x10000000); /* CCU bypass */
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);
}

/* m208c: nondraw-batch epilogue (fd5_emit_sysmem_fini): flush the CCU so 2D
 * RB writes land in memory and the pipe drains/retires.  The timestamp
 * events write into the cmdbuf's data BO (already in the submit BO list
 * with WRITE), offset 0x40 to stay clear of the sentinel word. */
#define TU5_CCU_TS_OFFSET 0x40
static void tu5_emit_2d_epilogue(tu5_cmdbuf *cb) {
    uint32_t zero = 0;
    tu5_cs_pkt7(cb, CP_SKIP_IB2_ENABLE_GLOBAL, &zero, 1);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_LRZ_CNTL, A5XX_GRAS_LRZ_CNTL_ENABLE);
    uint32_t lrz = CP_EVENT_WRITE_0_EVENT(LRZ_FLUSH);
    tu5_cs_pkt7(cb, CP_EVENT_WRITE, &lrz, 1);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_LRZ_CNTL, 0);
    uint64_t ts = cb->data.iova + TU5_CCU_TS_OFFSET;
    uint32_t evc[4] = {CP_EVENT_WRITE_0_EVENT(PC_CCU_FLUSH_COLOR_TS),
                       (uint32_t)(ts & 0xffffffffu), (uint32_t)(ts >> 32), 0};
    tu5_cs_pkt7(cb, CP_EVENT_WRITE, evc, 4);
    uint32_t evd[4] = {CP_EVENT_WRITE_0_EVENT(PC_CCU_FLUSH_DEPTH_TS),
                       (uint32_t)(ts & 0xffffffffu), (uint32_t)(ts >> 32), 0};
    tu5_cs_pkt7(cb, CP_EVENT_WRITE, evd, 4);
}

/* One-time 2D-engine state per recording (fd5_blitter.c emit_setup()). */
static void tu5_emit_2d_setup(tu5_cmdbuf *cb) {
    if (cb->setup_2d) return;
    cb->setup_2d = 1;
    tu5_emit_2d_prologue(cb);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_RENDER_CNTL, 0x00000008);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_2D_BLIT_CNTL, 0x86000000);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_2D_BLIT_CNTL, 0x86000000);
    tu5_cs_pkt4_1(cb, REG_A5XX_UNKNOWN_2184, 0x00000009);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_MODE_CNTL, 0x00000004);
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_MODE_CNTL, 0x0000000c);
    tu5_cs_pkt4_1(cb, REG_A5XX_TPL1_MODE_CNTL, 0x00000344);
    tu5_cs_pkt4_1(cb, REG_A5XX_HLSQ_MODE_CNTL, 0x00000002);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_CL_CNTL, 0x00000181);
}

/* Emit RB_2D_{SRC,DST}_INFO..: INFO, LO, HI, SIZE, + 5 zero dwords. */
static void tu5_emit_2d_surf(tu5_cmdbuf *cb, uint32_t base_reg, uint32_t info,
                             uint64_t iova, uint32_t pitch,
                             uint32_t array_pitch) {
    uint32_t vals[9] = {
        info,
        (uint32_t)(iova & 0xffffffffu),
        (uint32_t)(iova >> 32),
        A5XX_RB_2D_SRC_SIZE_PITCH(pitch) |
            A5XX_RB_2D_SRC_SIZE_ARRAY_PITCH(array_pitch),
        0, 0, 0, 0, 0,
    };
    tu5_cs_pkt4(cb, base_reg, vals, 9);
}

#define TU5_2D_INFO_RGBA8                                          \
    (A5XX_RB_2D_SRC_INFO_COLOR_FORMAT(RB5_R8G8B8A8_UNORM) |        \
     A5XX_RB_2D_SRC_INFO_TILE_MODE(TILE5_LINEAR) |                 \
     A5XX_RB_2D_SRC_INFO_COLOR_SWAP(WZYX))

/* COPY blit: linear RGBA8 rect (sx1,sy1)-(sx2,sy2) -> (dx1,dy1)-(dx2,dy2). */
static void tu5_emit_2d_copy(tu5_cmdbuf *cb, uint64_t src_iova,
                             uint32_t src_pitch, uint32_t src_apitch,
                             uint64_t dst_iova, uint32_t dst_pitch,
                             uint32_t dst_apitch, uint32_t sx1, uint32_t sy1,
                             uint32_t sx2, uint32_t sy2, uint32_t dx1,
                             uint32_t dy1, uint32_t dx2, uint32_t dy2) {
    tu5_emit_2d_setup(cb);
    uint32_t mode = CP_SET_RENDER_MODE_0_MODE(BLIT2D);
    tu5_cs_pkt7(cb, CP_SET_RENDER_MODE, &mode, 1);

    tu5_emit_2d_surf(cb, REG_A5XX_RB_2D_SRC_INFO, TU5_2D_INFO_RGBA8, src_iova,
                     src_pitch, src_apitch);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_2D_SRC_INFO, TU5_2D_INFO_RGBA8);
    tu5_emit_2d_surf(cb, REG_A5XX_RB_2D_DST_INFO, TU5_2D_INFO_RGBA8, dst_iova,
                     dst_pitch, dst_apitch);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_2D_DST_INFO, TU5_2D_INFO_RGBA8);

    uint32_t blit[5] = {
        CP_BLIT_0_OP(BLIT_OP_COPY),
        CP_BLIT_1_SRC_X1(sx1) | CP_BLIT_1_SRC_Y1(sy1),
        CP_BLIT_2_SRC_X2(sx2) | CP_BLIT_2_SRC_Y2(sy2),
        CP_BLIT_3_DST_X1(dx1) | CP_BLIT_3_DST_Y1(dy1),
        CP_BLIT_4_DST_X2(dx2) | CP_BLIT_4_DST_Y2(dy2),
    };
    tu5_cs_pkt7(cb, CP_BLIT, blit, 5);
    mode = CP_SET_RENDER_MODE_0_MODE(END2D);
    tu5_cs_pkt7(cb, CP_SET_RENDER_MODE, &mode, 1);
    tu5_cs_pkt7(cb, CP_WAIT_FOR_IDLE, NULL, 0);
}

/* FILL blit: candidate a5xx solid-color path.  a5xx RB_2D_BLIT_CNTL bits are
 * undocumented in rnndb; on a6xx SOLID_COLOR is bit 7 of the same-named reg
 * and the color goes to RB_2D_SRC_SOLID_C0..C3 (one channel per dword, 8-bit
 * unorm values).  We mirror that on the a5xx registers (SOLID_DW0..3 at
 * 0x2101) and verify on silicon; if it misbehaves the property
 * vendor.tu5.fill=copy selects the deterministic seed-row + doubling COPY
 * fallback. */
static void tu5_emit_2d_fill(tu5_cmdbuf *cb, uint64_t dst_iova,
                             uint32_t dst_pitch, uint32_t dst_apitch,
                             uint32_t x1, uint32_t y1, uint32_t x2,
                             uint32_t y2, const uint8_t rgba[4]) {
    tu5_emit_2d_setup(cb);
    uint32_t mode = CP_SET_RENDER_MODE_0_MODE(BLIT2D);
    tu5_cs_pkt7(cb, CP_SET_RENDER_MODE, &mode, 1);

    tu5_cs_pkt4_1(cb, REG_A5XX_RB_2D_BLIT_CNTL, 0x86000080);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_2D_BLIT_CNTL, 0x86000080);
    /* a5xx FILL packs the whole destination pixel into DW0 (verified on
     * silicon: writing {R,G,B,A} to DW0..3 produced only DW0's byte).  Pack
     * RGBA8 little-endian and replicate across DW0..3 for wider formats. */
    uint32_t packed = (uint32_t)rgba[0] | ((uint32_t)rgba[1] << 8) |
                      ((uint32_t)rgba[2] << 16) | ((uint32_t)rgba[3] << 24);
    uint32_t solid[4] = {packed, packed, packed, packed};
    tu5_cs_pkt4(cb, REG_A5XX_RB_2D_SRC_SOLID_DW0, solid, 4);

    tu5_emit_2d_surf(cb, REG_A5XX_RB_2D_DST_INFO, TU5_2D_INFO_RGBA8, dst_iova,
                     dst_pitch, dst_apitch);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_2D_DST_INFO, TU5_2D_INFO_RGBA8);

    uint32_t blit[5] = {
        CP_BLIT_0_OP(BLIT_OP_FILL),
        CP_BLIT_1_SRC_X1(x1) | CP_BLIT_1_SRC_Y1(y1),
        CP_BLIT_2_SRC_X2(x2) | CP_BLIT_2_SRC_Y2(y2),
        CP_BLIT_3_DST_X1(x1) | CP_BLIT_3_DST_Y1(y1),
        CP_BLIT_4_DST_X2(x2) | CP_BLIT_4_DST_Y2(y2),
    };
    tu5_log("2D FILL dst_iova=0x%llx pitch=%u rect=%u,%u..%u,%u packed=0x%08x",
            (unsigned long long)dst_iova, dst_pitch, x1, y1, x2, y2, packed);
    tu5_cs_pkt7(cb, CP_BLIT, blit, 5);
    mode = CP_SET_RENDER_MODE_0_MODE(END2D);
    tu5_cs_pkt7(cb, CP_SET_RENDER_MODE, &mode, 1);
    /* restore non-solid blit cntl for subsequent copies */
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_2D_BLIT_CNTL, 0x86000000);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_2D_BLIT_CNTL, 0x86000000);
    tu5_cs_pkt7(cb, CP_WAIT_FOR_IDLE, NULL, 0);
}

static VkResult tu5_QueueSubmit(VkQueue queue_, uint32_t count,
                                const VkSubmitInfo *submits, VkFence fence) {
    tu5_queue *q = (tu5_queue *)queue_;
    tu5_device *dev = q->dev;
    uint32_t last_seqno = 0;
    for (uint32_t s = 0; s < count; s++) {
        for (uint32_t c = 0; c < submits[s].commandBufferCount; c++) {
            tu5_cmdbuf *cb = (tu5_cmdbuf *)submits[s].pCommandBuffers[c];
            if (cb->oom) {
                tu5_log("QueueSubmit: cmdbuf overflowed recording space");
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
            if (!cb->dwords) continue;
            struct drm_msm_gem_submit_cmd cmd = {
                .type = MSM_SUBMIT_CMD_BUF,
                .submit_idx = 0, /* bos[0] is the cmd BO */
                .submit_offset = 0,
                .size = cb->dwords * 4,
                .nr_relocs = 0,
                .relocs = 0,
            };
            struct drm_msm_gem_submit req = {
                .flags = MSM_PIPE_3D0 | MSM_SUBMIT_NO_IMPLICIT,
                .nr_bos = cb->nbos,
                .nr_cmds = 1,
                .bos = (uintptr_t)cb->bos,
                .cmds = (uintptr_t)&cmd,
                .queueid = dev->queue_id,
            };
            if (ioctl(dev->fd, DRM_IOCTL_MSM_GEM_SUBMIT, &req)) {
                tu5_log("GEM_SUBMIT failed: %s", strerror(errno));
                return VK_ERROR_DEVICE_LOST;
            }
            cb->last_fence = req.fence;
            dev->last_fence = req.fence; /* m217: present-drain bookkeeping */
            last_seqno = req.fence;
            tu5_log("GEM_SUBMIT ok fence=%u (%u dwords, %u bos)", req.fence,
                    cb->dwords, cb->nbos);
        }
    }
    if (fence != VK_NULL_HANDLE) {
        tu5_fence *f = (tu5_fence *)(uintptr_t)fence;
        if ((uint64_t)(uintptr_t)f != TU5_DUMMY_HANDLE) {
            f->seqno = last_seqno;
            f->submitted = 1;
            f->dev = dev;
        }
    }
    return VK_SUCCESS;
}

/* Vendor helper: wait for the last submit's fence and read the sentinel back.
 * Returns 0 on success and fills *out with the value the GPU wrote. */
typedef int (*PFN_tu5WaitReadSentinel)(VkCommandBuffer, uint32_t *);
static int tu5_WaitReadSentinel(VkCommandBuffer cb_, uint32_t *out) {
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    tu5_device *dev = cb->dev;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    struct drm_msm_wait_fence wf = {
        .fence = cb->last_fence,
        .queueid = dev->queue_id,
        .timeout = {.tv_sec = ts.tv_sec + 2, .tv_nsec = ts.tv_nsec},
    };
    if (ioctl(dev->fd, DRM_IOCTL_MSM_WAIT_FENCE, &wf)) {
        tu5_log("WAIT_FENCE failed: %s", strerror(errno));
        return -errno;
    }
    struct drm_msm_gem_cpu_prep cp = {
        .handle = cb->data.handle,
        .op = MSM_PREP_READ,
        .timeout = {.tv_sec = ts.tv_sec + 2, .tv_nsec = ts.tv_nsec},
    };
    ioctl(dev->fd, DRM_IOCTL_MSM_GEM_CPU_PREP, &cp);
    *out = ((volatile uint32_t *)cb->data.map)[0];
    struct drm_msm_gem_cpu_fini cf = {.handle = cb->data.handle};
    ioctl(dev->fd, DRM_IOCTL_MSM_GEM_CPU_FINI, &cf);
    return 0;
}

/* Vendor bring-up entrypoint for m207d (present-path compatibility half):
 * allocate a SCANOUT-capable BO exactly the way gralloc/minigbm does
 * (MSM_BO_SCANOUT), have the a5xx CP fill a w*h RGBA tile with `color`, fence,
 * then byte-verify every pixel from the CPU map.  Proves the custom ICD can
 * produce pixel content into scanout-flagged memory that mini-HWC/gralloc
 * could hand to the display — without touching SurfaceFlinger/M206.  Bounded
 * to a small tile so the fill fits one IB (full-surface fill needs the a5xx 2D
 * blitter, which is the documented remaining m207d work). */
typedef int (*PFN_tu5FillScanout)(VkDevice, uint32_t, uint32_t, uint32_t,
                                  uint32_t *);
static int tu5_FillScanout(VkDevice device, uint32_t w, uint32_t h,
                           uint32_t color, uint32_t *mismatches) {
    tu5_device *dev = (tu5_device *)device;
    uint32_t npix = w * h;
    if (npix == 0 || npix > 900) return -EINVAL; /* one-IB budget */
    tu5_bo cmd, fb;
    if (msm_bo_new(dev->fd, 4096, MSM_BO_WC, &cmd)) return -ENOMEM;
    /* SCANOUT | WC — same flags gralloc uses for a display-scannable buffer */
    if (msm_bo_new(dev->fd, npix * 4, MSM_BO_SCANOUT | MSM_BO_WC, &fb)) {
        msm_bo_del(dev->fd, &cmd);
        return -ENOMEM;
    }
    memset(fb.map, 0, npix * 4);
    uint32_t *p = (uint32_t *)cmd.map;
    *p++ = tu5_pkt7(CP_MEM_WRITE, 2 + npix);
    *p++ = (uint32_t)(fb.iova & 0xffffffffu);
    *p++ = (uint32_t)(fb.iova >> 32);
    for (uint32_t i = 0; i < npix; i++) *p++ = color;
    uint32_t dwords = 3 + npix;

    struct drm_msm_gem_submit_bo bos[2] = {
        {.flags = MSM_SUBMIT_BO_READ, .handle = cmd.handle, .presumed = cmd.iova},
        {.flags = MSM_SUBMIT_BO_WRITE, .handle = fb.handle, .presumed = fb.iova},
    };
    struct drm_msm_gem_submit_cmd c = {.type = MSM_SUBMIT_CMD_BUF,
                                       .submit_idx = 0,
                                       .submit_offset = 0,
                                       .size = dwords * 4};
    struct drm_msm_gem_submit req = {.flags = MSM_PIPE_3D0 | MSM_SUBMIT_NO_IMPLICIT,
                                     .nr_bos = 2,
                                     .nr_cmds = 1,
                                     .bos = (uintptr_t)bos,
                                     .cmds = (uintptr_t)&c,
                                     .queueid = dev->queue_id};
    int rc = 0;
    if (ioctl(dev->fd, DRM_IOCTL_MSM_GEM_SUBMIT, &req)) {
        tu5_log("FillScanout GEM_SUBMIT failed: %s", strerror(errno));
        rc = -EIO;
        goto out;
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    struct drm_msm_wait_fence wf = {.fence = req.fence,
                                    .queueid = dev->queue_id,
                                    .timeout = {.tv_sec = ts.tv_sec + 2,
                                                .tv_nsec = ts.tv_nsec}};
    if (ioctl(dev->fd, DRM_IOCTL_MSM_WAIT_FENCE, &wf)) {
        rc = -ETIMEDOUT;
        goto out;
    }
    struct drm_msm_gem_cpu_prep cp = {.handle = fb.handle,
                                      .op = MSM_PREP_READ,
                                      .timeout = {.tv_sec = ts.tv_sec + 2}};
    ioctl(dev->fd, DRM_IOCTL_MSM_GEM_CPU_PREP, &cp);
    uint32_t bad = 0;
    volatile uint32_t *fbp = (volatile uint32_t *)fb.map;
    for (uint32_t i = 0; i < npix; i++)
        if (fbp[i] != color) bad++;
    struct drm_msm_gem_cpu_fini cf = {.handle = fb.handle};
    ioctl(dev->fd, DRM_IOCTL_MSM_GEM_CPU_FINI, &cf);
    if (mismatches) *mismatches = bad;
    tu5_log("FillScanout %ux%u color=0x%08x fence=%u mismatches=%u", w, h, color,
            req.fence, bad);
out:
    msm_bo_del(dev->fd, &cmd);
    msm_bo_del(dev->fd, &fb);
    return rc;
}

static inline uint32_t tu5_align(uint32_t v, uint32_t a) {
    return (v + a - 1) & ~(a - 1);
}

/* The a5xx RB 2D engine overfetches past the surface end (fd5_blitter.c notes
 * "overfetch related faults"); without trailing mapped memory the GPU SMMU
 * faults (kernel: "A5XX fault phase=ready" + "iommu-ctx timeout waiting for
 * TLB SYNC").  Pad every GPU allocation with a mapped guard region so the
 * overfetch stays inside the BO. */
#define TU5_OVERFETCH_PAD (64u * 1024u)

/* ---- m216: 3D pipe — sysmem (BYPASS) renderpass triangle -----------------
 * SPEC-VULKAN-01 m2xx-3d: prove the a5xx 3D draw path on silicon with ir3
 * supply strategy (a): shader binaries produced OFFLINE by the in-tree Mesa
 * ir3 compiler (m215: ir3_compiler_nir --bin, TGSI in m215-ir3/), embedded
 * below and only REPLAYED by the ICD.  Renderpass is sysmem-only (RB BYPASS
 * — same proven context contract as the 2D path; GMEM tiling is explicitly
 * out of scope until SPEC-BLUR-01 bandwidth data demands it).  The register
 * programming is a faithful transcription of what the in-tree fd5 gallium
 * driver emits for a one-draw sysmem batch:
 *   fd5_gmem.c    fd5_emit_sysmem_prep / fd5_emit_sysmem_fini
 *                 emit_zs(NULL) / emit_mrt(1 linear RGBA8) / emit_msaa(1)
 *   fd5_emit.c    fd5_emit_state (all-dirty first draw) + fd5_emit_vertex_bufs
 *   fd5_program.c fd5_program_emit (VS/FS configs, linkage, shader load)
 *   fd5_draw.h    CP_DRAW_INDX_OFFSET AUTO_INDEX draw
 *
 * Shaders (disasm + TGSI archived in run dir m215-ir3/):
 *   VS: passthrough  in r0.xyzw (GENERIC0) -> out r2.xyzw (VARYING_SLOT_POS)
 *       9 instr + pad = 16 instr = 1 instr-group; 3 full regs; constlen 0
 *   FS: constant color (1.0, 0.4, 0.125, 1.0) -> r1.xyzw (FRAG_RESULT_DATA0)
 *       2 full regs; constlen 0; ir3 doubles FS threadsize on a5xx when
 *       2*regs <= reg_size_vec4 (ir3.c) -> FOUR_QUADS
 */
static const uint32_t m216_vs_bin[32] = {
    0x00000000, 0x200cc004, 0x00000001, 0x200cc005,
    0x00000002, 0x200cc006, 0x00000003, 0x200cc007,
    0x00000004, 0x200cc008, 0x00000005, 0x200cc009,
    0x00000006, 0x200cc00a, 0x00000007, 0x200cc00b,
    0x00000000, 0x03000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000,
};
static const uint32_t m216_fs_bin[32] = {
    0x3f800000, 0x204cc000, 0x3ecccccd, 0x204cc001,
    0x3e000000, 0x204cc002, 0x3f800000, 0x204cc003,
    0x00000000, 0x200cc004, 0x00000001, 0x200cc005,
    0x00000002, 0x200cc006, 0x00000003, 0x200cc007,
    0x00000000, 0x03000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000,
};

/* full-register footprints + linkage facts derived from the m215 disasm */
#define M216_VS_FULLREG 3        /* r0..r2 */
#define M216_FS_FULLREG 2        /* r0..r1 */
#define M216_POS_REGID 8         /* r2.x = VARYING_SLOT_POS */
#define M216_COLOR_REGID 4       /* r1.x = FRAG_RESULT_DATA0 */
#define M216_REGID_NONE 0xfc     /* regid(63,0) = unused/invalid */
#define M216_INSTRLEN 1          /* 16 instrs = 1 group of 16 */
#define M216_MAX_LOC 4           /* linkage: POS only -> stride-in-vpc 4 */

/* One 4 KiB resource BO: VS binary @0, FS binary @0x400, vertices @0x800 */
#define M216_VS_OFF 0x000
#define M216_FS_OFF 0x400
#define M216_VTX_OFF 0x800

/* Triangle covering the upper-left half of the target (v0 top-left, v1
 * top-right, v2 bottom-left in the y-down viewport mapping below). */
static const float m216_verts[12] = {
    -1.0f, -1.0f, 0.0f, 1.0f,
     1.0f, -1.0f, 0.0f, 1.0f,
    -1.0f,  1.0f, 0.0f, 1.0f,
};

/* CP_LOAD_STATE4 (SS4_INDIRECT) of one instr-group from `iova` into the SP
 * instruction RAM (fd5_emit_shader, default !FD_DBG(DIRECT) path). */
static void m216_emit_shader_load(tu5_cmdbuf *cb, int is_fs, uint64_t iova) {
    uint32_t ls[3] = {
        CP_LOAD_STATE4_0_DST_OFF(0) | CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(is_fs ? SB4_FS_SHADER
                                               : SB4_VS_SHADER) |
            CP_LOAD_STATE4_0_NUM_UNIT(M216_INSTRLEN),
        (uint32_t)(iova & 0xfffffffcu) | CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER),
        (uint32_t)(iova >> 32),
    };
    tu5_cs_pkt7(cb, CP_LOAD_STATE4, ls, 3);
}

/* SP_xS_OBJ_START_LO..SP_xS_PVT_MEM_SIZE (fd5_emit_shader_obj, no pvtmem) */
static void m216_emit_shader_obj(tu5_cmdbuf *cb, uint32_t base_reg,
                                 uint64_t iova) {
    uint32_t v[6] = {(uint32_t)(iova & 0xffffffffu), (uint32_t)(iova >> 32),
                     0, 0, 0, 0};
    tu5_cs_pkt4(cb, base_reg, v, 6);
}

static void m216_emit_tri3d(tu5_cmdbuf *cb, uint32_t w, uint32_t h,
                            uint64_t fb_iova, uint32_t pitch,
                            uint64_t vs_iova, uint64_t fs_iova,
                            uint64_t vtx_iova, uint32_t vtx_size) {
    static const uint32_t zeros[8] = {0};
    uint32_t i;

    /* fd5_emit_restore + LRZ flush + sysmem-prep common tail (CCU bypass,
     * RB BYPASS) — identical block already proven by the 2D path. */
    tu5_emit_2d_prologue(cb);

    /* ---- fd5_emit_sysmem_prep, draw-batch part ---- */
    {
        uint32_t sc[2] = {A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X(0) |
                              A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(0),
                          A5XX_GRAS_SC_WINDOW_SCISSOR_BR_X(w - 1) |
                              A5XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(h - 1)};
        tu5_cs_pkt4(cb, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, sc, 2);
        uint32_t rc[2] = {A5XX_RB_RESOLVE_CNTL_1_X(0) |
                              A5XX_RB_RESOLVE_CNTL_1_Y(0),
                          A5XX_RB_RESOLVE_CNTL_2_X(w - 1) |
                              A5XX_RB_RESOLVE_CNTL_2_Y(h - 1)};
        tu5_cs_pkt4(cb, REG_A5XX_RB_RESOLVE_CNTL_1, rc, 2);
    }
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_WINDOW_OFFSET,
                  A5XX_RB_WINDOW_OFFSET_X(0) | A5XX_RB_WINDOW_OFFSET_Y(0));
    /* no binning pass -> stream-out not overridden + always-visible draws */
    tu5_cs_pkt4_1(cb, REG_A5XX_VPC_SO_OVERRIDE, 0);
    {
        uint32_t one = 1;
        tu5_cs_pkt7(cb, CP_SET_VISIBILITY_OVERRIDE, &one, 1);
    }

    /* emit_zs(NULL): no depth / no stencil */
    {
        uint32_t zs[5] = {A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT(DEPTH5_NONE),
                          0, 0, 0, 0};
        tu5_cs_pkt4(cb, REG_A5XX_RB_DEPTH_BUFFER_INFO, zs, 5);
    }
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO,
                  A5XX_GRAS_SU_DEPTH_BUFFER_INFO_DEPTH_FORMAT(DEPTH5_NONE));
    tu5_cs_pkt4(cb, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE_LO, zeros, 3);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_STENCIL_INFO, 0);

    /* emit_mrt: RT0 = linear RGBA8 in sysmem, RT1..7 null */
    for (i = 0; i < 8; i++) {
        int live = (i == 0);
        uint32_t info =
            live ? (A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(RB5_R8G8B8A8_UNORM) |
                    A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE5_LINEAR) |
                    A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(WZYX))
                 : (A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE5_LINEAR) |
                    A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(WZYX));
        uint32_t mrt[5] = {
            info,
            live ? A5XX_RB_MRT_PITCH(pitch) : 0,
            live ? A5XX_RB_MRT_ARRAY_PITCH(pitch * h) : 0,
            live ? (uint32_t)(fb_iova & 0xffffffffu) : 0,
            live ? (uint32_t)(fb_iova >> 32) : 0,
        };
        tu5_cs_pkt4(cb, REG_A5XX_RB_MRT_BUF_INFO(i), mrt, 5);
        tu5_cs_pkt4_1(cb, REG_A5XX_SP_FS_MRT_REG(i),
                      live ? A5XX_SP_FS_MRT_REG_COLOR_FORMAT(
                                 RB5_R8G8B8A8_UNORM)
                           : 0);
        tu5_cs_pkt4(cb, REG_A5XX_RB_MRT_FLAG_BUFFER(i), zeros, 4);
    }

    /* emit_msaa(1 sample) */
    {
        uint32_t ms[2] = {A5XX_TPL1_TP_RAS_MSAA_CNTL_SAMPLES(MSAA_ONE),
                          A5XX_TPL1_TP_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE) |
                              A5XX_TPL1_TP_DEST_MSAA_CNTL_MSAA_DISABLE};
        tu5_cs_pkt4(cb, REG_A5XX_TPL1_TP_RAS_MSAA_CNTL, ms, 2);
        uint32_t ms2[2] = {A5XX_RB_RAS_MSAA_CNTL_SAMPLES(MSAA_ONE),
                           A5XX_RB_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE) |
                               A5XX_RB_DEST_MSAA_CNTL_MSAA_DISABLE};
        tu5_cs_pkt4(cb, REG_A5XX_RB_RAS_MSAA_CNTL, ms2, 2);
        uint32_t ms3[2] = {A5XX_GRAS_SC_RAS_MSAA_CNTL_SAMPLES(MSAA_ONE),
                           A5XX_GRAS_SC_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE) |
                               A5XX_GRAS_SC_DEST_MSAA_CNTL_MSAA_DISABLE};
        tu5_cs_pkt4(cb, REG_A5XX_GRAS_SC_RAS_MSAA_CNTL, ms3, 2);
    }

    /* ---- fd5_emit_state (all-dirty first draw) ---- */
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_RENDER_COMPONENTS,
                  A5XX_RB_RENDER_COMPONENTS_RT0(0xf));
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_ALPHA_CONTROL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_STENCIL_CONTROL, 0);
    tu5_cs_pkt4(cb, REG_A5XX_RB_STENCILREFMASK, zeros, 2);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_DEPTH_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_DEPTH_PLANE_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL, 0);
    {
        uint32_t sc[2] = {A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X(0) |
                              A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y(0),
                          A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X(w - 1) |
                              A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y(h - 1)};
        tu5_cs_pkt4(cb, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0, sc, 2);
        uint32_t vsc[2] = {A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_X(0) |
                               A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_Y(0),
                           A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_X(w - 1) |
                               A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_Y(h - 1)};
        tu5_cs_pkt4(cb, REG_A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0, vsc, 2);
    }
    /* viewport: NDC -> full target, y-down, z 0..1 */
    {
        uint32_t vp[6] = {
            A5XX_GRAS_CL_VPORT_XOFFSET_0(w / 2.0f),
            A5XX_GRAS_CL_VPORT_XSCALE_0(w / 2.0f),
            A5XX_GRAS_CL_VPORT_YOFFSET_0(h / 2.0f),
            A5XX_GRAS_CL_VPORT_YSCALE_0(h / 2.0f),
            A5XX_GRAS_CL_VPORT_ZOFFSET_0(0.5f),
            A5XX_GRAS_CL_VPORT_ZSCALE_0(0.5f),
        };
        tu5_cs_pkt4(cb, REG_A5XX_GRAS_CL_VPORT_XOFFSET_0, vp, 6);
    }

    /* ---- fd5_program_emit ---- */
    {
        /* stage configs: VS instroff 0, FS instroff 64-1=63; constoff 0 */
        uint32_t cfg[5] = {
            A5XX_HLSQ_VS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_HLSQ_VS_CONFIG_SHADEROBJOFFSET(0) |
                A5XX_HLSQ_VS_CONFIG_ENABLED,
            A5XX_HLSQ_FS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_HLSQ_FS_CONFIG_SHADEROBJOFFSET(64 - M216_INSTRLEN) |
                A5XX_HLSQ_FS_CONFIG_ENABLED,
            A5XX_HLSQ_HS_CONFIG_SHADEROBJOFFSET(64 - M216_INSTRLEN),
            A5XX_HLSQ_DS_CONFIG_SHADEROBJOFFSET(64 - M216_INSTRLEN),
            A5XX_HLSQ_GS_CONFIG_SHADEROBJOFFSET(64 - M216_INSTRLEN),
        };
        tu5_cs_pkt4(cb, REG_A5XX_HLSQ_VS_CONFIG, cfg, 5);
        tu5_cs_pkt4_1(cb, REG_A5XX_HLSQ_CS_CONFIG, 0);
        uint32_t cntl[5] = {A5XX_HLSQ_VS_CNTL_INSTRLEN(M216_INSTRLEN),
                            A5XX_HLSQ_FS_CNTL_INSTRLEN(M216_INSTRLEN), 0, 0,
                            0};
        tu5_cs_pkt4(cb, REG_A5XX_HLSQ_VS_CNTL, cntl, 5);
        uint32_t scfg[5] = {
            A5XX_SP_VS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_SP_VS_CONFIG_SHADEROBJOFFSET(0) |
                A5XX_SP_VS_CONFIG_ENABLED,
            A5XX_SP_FS_CONFIG_CONSTOBJECTOFFSET(0) |
                A5XX_SP_FS_CONFIG_SHADEROBJOFFSET(64 - M216_INSTRLEN) |
                A5XX_SP_FS_CONFIG_ENABLED,
            A5XX_SP_HS_CONFIG_SHADEROBJOFFSET(64 - M216_INSTRLEN),
            A5XX_SP_DS_CONFIG_SHADEROBJOFFSET(64 - M216_INSTRLEN),
            A5XX_SP_GS_CONFIG_SHADEROBJOFFSET(64 - M216_INSTRLEN),
        };
        tu5_cs_pkt4(cb, REG_A5XX_SP_VS_CONFIG, scfg, 5);
        tu5_cs_pkt4_1(cb, REG_A5XX_SP_CS_CONFIG, 0);
        /* constlen/instrlen pairs (constlen 0 for both stages) */
        uint32_t cl_vs[2] = {0, M216_INSTRLEN};
        tu5_cs_pkt4(cb, REG_A5XX_HLSQ_VS_CONSTLEN, cl_vs, 2);
        uint32_t cl_fs[2] = {0, M216_INSTRLEN};
        tu5_cs_pkt4(cb, REG_A5XX_HLSQ_FS_CONSTLEN, cl_fs, 2);
        tu5_cs_pkt4(cb, REG_A5XX_HLSQ_HS_CONSTLEN, zeros, 2);
        tu5_cs_pkt4(cb, REG_A5XX_HLSQ_DS_CONSTLEN, zeros, 2);
        tu5_cs_pkt4(cb, REG_A5XX_HLSQ_GS_CONSTLEN, zeros, 2);
        tu5_cs_pkt4(cb, REG_A5XX_HLSQ_CS_CONSTLEN, zeros, 2);

        tu5_cs_pkt4_1(cb, REG_A5XX_SP_VS_CTRL_REG0,
                      A5XX_SP_VS_CTRL_REG0_HALFREGFOOTPRINT(0) |
                          A5XX_SP_VS_CTRL_REG0_FULLREGFOOTPRINT(
                              M216_VS_FULLREG) |
                          A5XX_SP_VS_CTRL_REG0_BUFFER | 0x2 |
                          A5XX_SP_VS_CTRL_REG0_BRANCHSTACK(0));

        /* linkage: no FS varyings -> all VPC vars disabled; POS appended */
        {
            uint32_t vd[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu,
                              0xffffffffu};
            tu5_cs_pkt4(cb, REG_A5XX_VPC_VAR_DISABLE(0), vd, 4);
        }
        tu5_cs_pkt4_1(cb, REG_A5XX_SP_VS_OUT_REG(0),
                      A5XX_SP_VS_OUT_REG_A_REGID(M216_POS_REGID) |
                          A5XX_SP_VS_OUT_REG_A_COMPMASK(0xf));
        tu5_cs_pkt4_1(cb, REG_A5XX_SP_VS_VPC_DST_REG(0),
                      A5XX_SP_VS_VPC_DST_REG_OUTLOC0(0));

        m216_emit_shader_obj(cb, REG_A5XX_SP_VS_OBJ_START_LO, vs_iova);
        m216_emit_shader_load(cb, 0, vs_iova);

        tu5_cs_pkt4_1(cb, REG_A5XX_PC_PRIM_VTX_CNTL, 0); /* no psize */
        tu5_cs_pkt4_1(cb, REG_A5XX_SP_PRIMITIVE_CNTL,
                      A5XX_SP_PRIMITIVE_CNTL_VSOUT(1));
        tu5_cs_pkt4_1(cb, REG_A5XX_VPC_CNTL_0,
                      A5XX_VPC_CNTL_0_STRIDE_IN_VPC(M216_MAX_LOC) | 0x10000);

        m216_emit_shader_obj(cb, REG_A5XX_SP_FS_OBJ_START_LO, fs_iova);

        /* all FS sysval regids invalid (constant-color FS reads nothing) */
        {
            uint32_t hc[5] = {
                A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(FOUR_QUADS) |
                    A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(TWO_QUADS) |
                    0x00000880,
                A5XX_HLSQ_CONTROL_1_REG_PRIMALLOCTHRESHOLD(63),
                A5XX_HLSQ_CONTROL_2_REG_FACEREGID(M216_REGID_NONE) |
                    A5XX_HLSQ_CONTROL_2_REG_SAMPLEID(M216_REGID_NONE) |
                    A5XX_HLSQ_CONTROL_2_REG_SAMPLEMASK(M216_REGID_NONE) |
                    A5XX_HLSQ_CONTROL_2_REG_CENTERRHW(M216_REGID_NONE),
                A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL(M216_REGID_NONE) |
                    A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL(M216_REGID_NONE) |
                    A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID(
                        M216_REGID_NONE) |
                    0xfc000000u,
                A5XX_HLSQ_CONTROL_4_REG_XYCOORDREGID(M216_REGID_NONE) |
                    A5XX_HLSQ_CONTROL_4_REG_ZWCOORDREGID(M216_REGID_NONE) |
                    A5XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE(M216_REGID_NONE) |
                    A5XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE(M216_REGID_NONE),
            };
            tu5_cs_pkt4(cb, REG_A5XX_HLSQ_CONTROL_0_REG, hc, 5);
        }
        tu5_cs_pkt4_1(cb, REG_A5XX_SP_FS_CTRL_REG0,
                      0x40002 | A5XX_SP_FS_CTRL_REG0_BUFFER |
                          A5XX_SP_FS_CTRL_REG0_THREADSIZE(FOUR_QUADS) |
                          A5XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(0) |
                          A5XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(
                              M216_FS_FULLREG) |
                          A5XX_SP_FS_CTRL_REG0_BRANCHSTACK(0));
        tu5_cs_pkt4_1(cb, REG_A5XX_HLSQ_UPDATE_CNTL, 0x020fffff);
        tu5_cs_pkt4_1(cb, REG_A5XX_VPC_GS_SIV_CNTL, 0x0000ffff);
        tu5_cs_pkt4_1(cb, REG_A5XX_SP_SP_CNTL, 0x00000010);
        tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_CNTL, 0);
        {
            uint32_t rrc[2] = {0, 0};
            tu5_cs_pkt4(cb, REG_A5XX_RB_RENDER_CONTROL0, rrc, 2);
        }
        {
            uint32_t outr[8];
            outr[0] = A5XX_SP_FS_OUTPUT_REG_REGID(M216_COLOR_REGID);
            for (i = 1; i < 8; i++)
                outr[i] = A5XX_SP_FS_OUTPUT_REG_REGID(M216_REGID_NONE);
            tu5_cs_pkt4(cb, REG_A5XX_SP_FS_OUTPUT_REG(0), outr, 8);
        }
        tu5_cs_pkt4_1(cb, REG_A5XX_VPC_PACK,
                      A5XX_VPC_PACK_NUMNONPOSVAR(0) |
                          A5XX_VPC_PACK_PSIZELOC(0xff));
        tu5_cs_pkt4(cb, REG_A5XX_VPC_VARYING_INTERP_MODE(0), zeros, 8);
        tu5_cs_pkt4(cb, REG_A5XX_VPC_VARYING_PS_REPL_MODE(0), zeros, 8);
        tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_VS_CL_CNTL, 0);
        tu5_cs_pkt4_1(cb, REG_A5XX_VPC_CLIP_CNTL,
                      A5XX_VPC_CLIP_CNTL_CLIP_MASK(0) |
                          A5XX_VPC_CLIP_CNTL_CLIP_DIST_03_LOC(0xff) |
                          A5XX_VPC_CLIP_CNTL_CLIP_DIST_47_LOC(0xff));
        tu5_cs_pkt4_1(cb, REG_A5XX_PC_CLIP_CNTL, 0);

        m216_emit_shader_load(cb, 1, fs_iova);

        uint32_t vfd1[5] = {
            A5XX_VFD_CONTROL_1_REGID4VTX(M216_REGID_NONE) |
                A5XX_VFD_CONTROL_1_REGID4INST(M216_REGID_NONE) | 0xfc0000,
            0x0000fcfc, 0x0000fcfc, 0x000000fc, 0x00000000};
        tu5_cs_pkt4(cb, REG_A5XX_VFD_CONTROL_1, vfd1, 5);
    }

    /* rasterizer (fill, cull-none defaults) */
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SU_CNTL,
                  A5XX_GRAS_SU_CNTL_LINEHALFWIDTH(0.5f));
    {
        uint32_t pt[2] = {A5XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
                              A5XX_GRAS_SU_POINT_MINMAX_MAX(1.0f),
                          A5XX_GRAS_SU_POINT_SIZE(1.0f)};
        tu5_cs_pkt4(cb, REG_A5XX_GRAS_SU_POINT_MINMAX, pt, 2);
    }
    tu5_cs_pkt4(cb, REG_A5XX_GRAS_SU_POLY_OFFSET_SCALE, zeros, 3);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_RASTER_CNTL, 0x00000012); /* fill/fill */
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_CL_CNTL, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_PRIMITIVE_CNTL,
                  A5XX_PC_PRIMITIVE_CNTL_PROVOKING_VTX_LAST |
                      A5XX_PC_PRIMITIVE_CNTL_STRIDE_IN_VPC(M216_MAX_LOC));

    tu5_cs_pkt4_1(cb, REG_A5XX_RB_FS_OUTPUT_CNTL,
                  A5XX_RB_FS_OUTPUT_CNTL_MRT(1));
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_FS_OUTPUT_CNTL,
                  A5XX_SP_FS_OUTPUT_CNTL_MRT(1) |
                      A5XX_SP_FS_OUTPUT_CNTL_DEPTH_REGID(M216_REGID_NONE) |
                      A5XX_SP_FS_OUTPUT_CNTL_SAMPLEMASK_REGID(
                          M216_REGID_NONE));

    /* blend: disabled, colormask RGBA on all MRTs (fd5_blend defaults) */
    for (i = 0; i < 8; i++) {
        tu5_cs_pkt4_1(cb, REG_A5XX_RB_MRT_CONTROL(i),
                      A5XX_RB_MRT_CONTROL_ROP_CODE(ROP_COPY) |
                          A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE(0xf));
        tu5_cs_pkt4_1(
            cb, REG_A5XX_RB_MRT_BLEND_CONTROL(i),
            A5XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR(FACTOR_ONE) |
                A5XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE(
                    BLEND_DST_PLUS_SRC) |
                A5XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR(FACTOR_ZERO) |
                A5XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR(FACTOR_ONE) |
                A5XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE(
                    BLEND_DST_PLUS_SRC) |
                A5XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR(FACTOR_ZERO));
    }
    tu5_cs_pkt4_1(cb, REG_A5XX_SP_BLEND_CNTL, A5XX_SP_BLEND_CNTL_UNK8);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_BLEND_CNTL,
                  A5XX_RB_BLEND_CNTL_SAMPLE_MASK(0xffff));

    /* no textures bound */
    tu5_cs_pkt4_1(cb, REG_A5XX_TPL1_VS_TEX_COUNT, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_TPL1_FS_TEX_COUNT, 0);
    tu5_cs_pkt4_1(cb, REG_A5XX_TPL1_CS_TEX_COUNT, 0);

    /* ---- fd5_emit_vertex_bufs: one vec4-float attribute ---- */
    {
        uint32_t vf[4] = {(uint32_t)(vtx_iova & 0xffffffffu),
                          (uint32_t)(vtx_iova >> 32), vtx_size, 16};
        tu5_cs_pkt4(cb, REG_A5XX_VFD_FETCH(0), vf, 4);
        uint32_t vd[2] = {
            A5XX_VFD_DECODE_INSTR_IDX(0) |
                A5XX_VFD_DECODE_INSTR_FORMAT(VFMT5_32_32_32_32_FLOAT) |
                A5XX_VFD_DECODE_INSTR_SWAP(WZYX) |
                A5XX_VFD_DECODE_INSTR_UNK30 | A5XX_VFD_DECODE_INSTR_FLOAT,
            1 /* STEP_RATE */};
        tu5_cs_pkt4(cb, REG_A5XX_VFD_DECODE(0), vd, 2);
        tu5_cs_pkt4_1(cb, REG_A5XX_VFD_DEST_CNTL(0),
                      A5XX_VFD_DEST_CNTL_INSTR_WRITEMASK(0xf) |
                          A5XX_VFD_DEST_CNTL_INSTR_REGID(0));
        tu5_cs_pkt4_1(cb, REG_A5XX_VFD_CONTROL_0, A5XX_VFD_CONTROL_0_VTXCNT(1));
    }

    /* ---- draw (fd5 draw_impl tail + fd5_draw_emit) ---- */
    tu5_cs_pkt4(cb, REG_A5XX_VFD_INDEX_OFFSET, zeros, 2);
    tu5_cs_pkt4_1(cb, REG_A5XX_PC_RESTART_INDEX, 0xffffffff);
    tu5_cs_pkt4_1(cb, REG_A5XX_RB_RENDER_CNTL, 0x00000008);
    tu5_cs_pkt4_1(cb, REG_A5XX_GRAS_SC_CNTL, 0x00000008);
    {
        uint32_t draw[3] = {
            CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(DI_PT_TRILIST) |
                CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
                CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(INDEX4_SIZE_32_BIT) |
                CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY),
            1, /* NumInstances */
            3, /* NumIndices */
        };
        tu5_cs_pkt7(cb, CP_DRAW_INDX_OFFSET, draw, 3);
    }

    /* fd5_emit_sysmem_fini: LRZ flush + CCU color/depth flush TS (the same
     * block the 2D path uses as its epilogue; TS lands in cb->data @0x40) */
    tu5_emit_2d_epilogue(cb);
}

/* Vendor bring-up entrypoint (m216): render the half-target triangle into a
 * fresh linear RGBA8 surface via the a5xx 3D pipe and copy the result to
 * `pixels` (w*h RGBA dwords, tightly packed rows).  Returns 0 on success
 * (submit ok + fence retired + CP executed the whole stream). */
typedef int (*PFN_tu5DrawTri)(VkDevice, uint32_t, uint32_t, uint32_t *);
static int tu5_DrawTri(VkDevice device, uint32_t w, uint32_t h,
                       uint32_t *pixels) {
    tu5_device *dev = (tu5_device *)device;
    if (!w || !h || w > 1024 || h > 1024) return -EINVAL;
    uint32_t pitch = tu5_align(w * 4, 256); /* fdl5 linear pitch rule */

    tu5_cmdbuf cb;
    memset(&cb, 0, sizeof(cb));
    cb.dev = dev;
    cb.dispatch.magic = HWVULKAN_DISPATCH_MAGIC;

    tu5_bo res, fb;
    int rc = -ENOMEM;
    if (msm_bo_new(dev->fd, TU5_CS_SIZE, MSM_BO_WC, &cb.cmd)) return -ENOMEM;
    if (msm_bo_new(dev->fd, 4096, MSM_BO_WC, &cb.data)) goto out_cmd;
    if (msm_bo_new(dev->fd, 4096, MSM_BO_WC, &res)) goto out_data;
    if (msm_bo_new(dev->fd, pitch * h + TU5_OVERFETCH_PAD, MSM_BO_WC, &fb))
        goto out_res;

    /* stage shaders + vertices; poison the target so "GPU wrote nothing"
     * is distinguishable from "GPU wrote zeros" */
    memcpy((char *)res.map + M216_VS_OFF, m216_vs_bin, sizeof(m216_vs_bin));
    memcpy((char *)res.map + M216_FS_OFF, m216_fs_bin, sizeof(m216_fs_bin));
    memcpy((char *)res.map + M216_VTX_OFF, m216_verts, sizeof(m216_verts));
    memset(fb.map, 0x77, pitch * h);
    ((volatile uint32_t *)cb.data.map)[0] = 0;

    cb.cs = (uint32_t *)cb.cmd.map;
    cb.nbos = 4;
    cb.bos[0] = (struct drm_msm_gem_submit_bo){
        .flags = MSM_SUBMIT_BO_READ, .handle = cb.cmd.handle,
        .presumed = cb.cmd.iova};
    cb.bos[1] = (struct drm_msm_gem_submit_bo){
        .flags = MSM_SUBMIT_BO_WRITE, .handle = cb.data.handle,
        .presumed = cb.data.iova};
    cb.bos[2] = (struct drm_msm_gem_submit_bo){
        .flags = MSM_SUBMIT_BO_READ, .handle = res.handle,
        .presumed = res.iova};
    cb.bos[3] = (struct drm_msm_gem_submit_bo){
        .flags = MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE,
        .handle = fb.handle, .presumed = fb.iova};

    m216_emit_tri3d(&cb, w, h, fb.iova, pitch, res.iova + M216_VS_OFF,
                    res.iova + M216_FS_OFF, res.iova + M216_VTX_OFF,
                    sizeof(m216_verts));
    /* CP-progress sentinel after the whole 3D batch */
    {
        uint32_t *p = tu5_cs_reserve(&cb, 4);
        if (p) {
            *p++ = tu5_pkt7(CP_MEM_WRITE, 3);
            *p++ = (uint32_t)(cb.data.iova & 0xffffffffu);
            *p++ = (uint32_t)(cb.data.iova >> 32);
            *p++ = 0x216d3a3d; /* m216 CP-progress sentinel */
        }
    }
    if (cb.oom) {
        rc = -E2BIG;
        goto out_fb;
    }

    struct drm_msm_gem_submit_cmd cmd = {
        .type = MSM_SUBMIT_CMD_BUF,
        .submit_idx = 0,
        .submit_offset = 0,
        .size = cb.dwords * 4,
    };
    struct drm_msm_gem_submit req = {
        .flags = MSM_PIPE_3D0 | MSM_SUBMIT_NO_IMPLICIT,
        .nr_bos = cb.nbos,
        .nr_cmds = 1,
        .bos = (uintptr_t)cb.bos,
        .cmds = (uintptr_t)&cmd,
        .queueid = dev->queue_id,
    };
    if (ioctl(dev->fd, DRM_IOCTL_MSM_GEM_SUBMIT, &req)) {
        tu5_log("m216 GEM_SUBMIT failed: %s", strerror(errno));
        rc = -EIO;
        goto out_fb;
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    struct drm_msm_wait_fence wf = {
        .fence = req.fence,
        .queueid = dev->queue_id,
        .timeout = {.tv_sec = ts.tv_sec + 2, .tv_nsec = ts.tv_nsec},
    };
    if (ioctl(dev->fd, DRM_IOCTL_MSM_WAIT_FENCE, &wf)) {
        tu5_log("m216 WAIT_FENCE failed: %s", strerror(errno));
        rc = -ETIMEDOUT;
        goto out_fb;
    }
    {
        struct drm_msm_gem_cpu_prep cp = {
            .handle = fb.handle,
            .op = MSM_PREP_READ,
            .timeout = {.tv_sec = ts.tv_sec + 2, .tv_nsec = ts.tv_nsec},
        };
        ioctl(dev->fd, DRM_IOCTL_MSM_GEM_CPU_PREP, &cp);
        for (uint32_t y = 0; y < h; y++)
            memcpy(pixels + y * w, (char *)fb.map + y * pitch, w * 4);
        struct drm_msm_gem_cpu_fini cf = {.handle = fb.handle};
        ioctl(dev->fd, DRM_IOCTL_MSM_GEM_CPU_FINI, &cf);
    }
    uint32_t sentinel = ((volatile uint32_t *)cb.data.map)[0];
    tu5_log("m216 3D tri %ux%u fence=%u dwords=%u sentinel=0x%08x", w, h,
            req.fence, cb.dwords, sentinel);
    rc = (sentinel == 0x216d3a3d) ? 0 : -EPROTO;

out_fb:
    msm_bo_del(dev->fd, &fb);
out_res:
    msm_bo_del(dev->fd, &res);
out_data:
    msm_bo_del(dev->fd, &cb.data);
out_cmd:
    msm_bo_del(dev->fd, &cb.cmd);
    return rc;
}

/* ---- m217: SPEC-VULKAN-01 m2xx-wsi — renderpass API shape + Android WSI --
 *
 * Real (thin) image-view / framebuffer objects + CmdBeginRenderPass/CmdDraw
 * let a standard vkcube-shaped app (renderpass -> draw -> submit -> present)
 * run against this ICD.  Per the adjudicated ir3 supply strategy (a), CmdDraw
 * REPLAYS the embedded m215/m216 shader pair (passthrough VS + solid FS
 * triangle); the app's pipeline/shader-module objects are accepted but not
 * compiled (strategy (b), runtime ir3, is the documented m2xx-app follow-up
 * for arbitrary shaders). */

static VkResult tu5_CreateImageView(VkDevice d, const VkImageViewCreateInfo *ci,
                                    const VkAllocationCallbacks *a,
                                    VkImageView *out) {
    (void)d;
    (void)a;
    tu5_image_view *v = calloc(1, sizeof(*v));
    if (!v) return VK_ERROR_OUT_OF_HOST_MEMORY;
    v->img = (tu5_image *)(uintptr_t)ci->image;
    *out = (VkImageView)(uintptr_t)v;
    return VK_SUCCESS;
}

static void tu5_DestroyImageView(VkDevice d, VkImageView vh,
                                 const VkAllocationCallbacks *a) {
    (void)d;
    (void)a;
    tu5_image_view *v = (tu5_image_view *)(uintptr_t)vh;
    if (!v || (uint64_t)(uintptr_t)v == TU5_DUMMY_HANDLE) return;
    free(v);
}

static VkResult tu5_CreateFramebuffer(VkDevice d,
                                      const VkFramebufferCreateInfo *ci,
                                      const VkAllocationCallbacks *a,
                                      VkFramebuffer *out) {
    (void)d;
    (void)a;
    tu5_framebuffer *fb = calloc(1, sizeof(*fb));
    if (!fb) return VK_ERROR_OUT_OF_HOST_MEMORY;
    if (ci->attachmentCount >= 1) {
        tu5_image_view *v = (tu5_image_view *)(uintptr_t)ci->pAttachments[0];
        if (v && (uint64_t)(uintptr_t)v != TU5_DUMMY_HANDLE) fb->img = v->img;
    }
    fb->w = ci->width;
    fb->h = ci->height;
    *out = (VkFramebuffer)(uintptr_t)fb;
    return VK_SUCCESS;
}

static void tu5_DestroyFramebuffer(VkDevice d, VkFramebuffer fh,
                                   const VkAllocationCallbacks *a) {
    (void)d;
    (void)a;
    tu5_framebuffer *fb = (tu5_framebuffer *)(uintptr_t)fh;
    if (!fb || (uint64_t)(uintptr_t)fb == TU5_DUMMY_HANDLE) return;
    free(fb);
}

static void tu5_CmdBeginRenderPass(VkCommandBuffer cb_,
                                   const VkRenderPassBeginInfo *rpbi,
                                   VkSubpassContents contents) {
    (void)contents;
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    tu5_framebuffer *fb = (tu5_framebuffer *)(uintptr_t)rpbi->framebuffer;
    if (!fb || (uint64_t)(uintptr_t)fb == TU5_DUMMY_HANDLE || !fb->img) {
        tu5_log("CmdBeginRenderPass: no real framebuffer attachment");
        return;
    }
    cb->rt = fb->img;
    cb->have_clear = 0;
    if (rpbi->clearValueCount > 0) {
        const float *f = rpbi->pClearValues[0].color.float32;
        for (int i = 0; i < 4; i++) {
            float v = f[i] < 0.0f ? 0.0f : (f[i] > 1.0f ? 1.0f : f[i]);
            cb->clear_rgba[i] = (uint8_t)(v * 255.0f + 0.5f);
        }
        cb->have_clear = 1;
    }
}

static void tu5_CmdEndRenderPass(VkCommandBuffer cb_) {
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    cb->rt = NULL;
}

static void tu5_CmdDraw(VkCommandBuffer cb_, uint32_t vtx_count,
                        uint32_t inst_count, uint32_t first_vtx,
                        uint32_t first_inst) {
    (void)vtx_count;
    (void)inst_count;
    (void)first_vtx;
    (void)first_inst;
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    tu5_device *dev = cb->dev;
    if (!cb->rt) {
        tu5_log("CmdDraw outside a renderpass with a real target; ignored");
        return;
    }
    uint64_t iova;
    uint32_t handle;
    if (tu5_image_target(cb->rt, &iova, &handle)) {
        tu5_log("CmdDraw: target image has no memory");
        return;
    }
    /* lazily allocate + stage the replay resources (VS/FS binaries + verts) */
    if (!cb->res.map) {
        if (msm_bo_new(dev->fd, 4096, MSM_BO_WC, &cb->res)) {
            cb->oom = 1;
            return;
        }
        memcpy((char *)cb->res.map + M216_VS_OFF, m216_vs_bin,
               sizeof(m216_vs_bin));
        memcpy((char *)cb->res.map + M216_FS_OFF, m216_fs_bin,
               sizeof(m216_fs_bin));
        memcpy((char *)cb->res.map + M216_VTX_OFF, m216_verts,
               sizeof(m216_verts));
    }
    tu5_cb_use_bo(cb, &cb->res, MSM_SUBMIT_BO_READ);
    tu5_cb_use_handle(cb, handle, iova,
                      MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);

    if (cb->have_clear) {
        /* 2D FILL of the whole target, then drain the CCU before the 3D
         * prologue's PC_CCU_INVALIDATE_COLOR can discard the fill bytes. */
        tu5_emit_2d_fill(cb, iova, cb->rt->pitch, cb->rt->pitch, 0, 0,
                         cb->rt->w - 1, cb->rt->h - 1, cb->clear_rgba);
        tu5_emit_2d_epilogue(cb);
        tu5_cs_pkt7(cb, CP_WAIT_FOR_IDLE, NULL, 0);
        cb->have_clear = 0; /* one clear per renderpass */
    }
    m216_emit_tri3d(cb, cb->rt->w, cb->rt->h, iova, cb->rt->pitch,
                    cb->res.iova + M216_VS_OFF, cb->res.iova + M216_FS_OFF,
                    cb->res.iova + M216_VTX_OFF, sizeof(m216_verts));
}

/* ---- m217: VK_ANDROID_native_buffer hooks -------------------------------- */

/* gralloc0 usage bits (hardware/gralloc.h): HW_TEXTURE | HW_RENDER */
#define TU5_GRALLOC_USAGE (0x100u | 0x200u)

static VkResult tu5_GetSwapchainGrallocUsageANDROID(VkDevice d, VkFormat fmt,
                                                    VkImageUsageFlags usage,
                                                    int *grallocUsage) {
    (void)d;
    (void)fmt;
    (void)usage;
    *grallocUsage = (int)TU5_GRALLOC_USAGE;
    return VK_SUCCESS;
}

static VkResult tu5_AcquireImageANDROID(VkDevice d, VkImage img,
                                        int nativeFenceFd, VkSemaphore sem,
                                        VkFence fence) {
    (void)d;
    (void)img;
    (void)sem;
    (void)fence;
    /* Consume the buffer's release fence on the CPU: this ICD has no
     * GPU-side native-fence wait yet.  sync_file fds signal POLLIN. */
    if (nativeFenceFd >= 0) {
        struct pollfd p = {.fd = nativeFenceFd, .events = POLLIN};
        int r = poll(&p, 1, 1000);
        if (r <= 0)
            tu5_log("AcquireImageANDROID: fence wait %s",
                    r == 0 ? "timeout(1s)" : strerror(errno));
        close(nativeFenceFd);
    }
    /* semaphore/fence signalling is implicit: the CPU wait above already
     * guarantees the buffer is idle before any subsequent submit. */
    return VK_SUCCESS;
}

static VkResult tu5_QueueSignalReleaseImageANDROID(VkQueue q_,
                                                   uint32_t wait_count,
                                                   const VkSemaphore *waits,
                                                   VkImage img,
                                                   int *pNativeFenceFd) {
    (void)wait_count;
    (void)waits;
    (void)img;
    tu5_queue *q = (tu5_queue *)q_;
    tu5_device *dev = q->dev;
    /* Conservative present contract: drain the queue on the CPU, then hand
     * SurfaceFlinger an already-signalled fence (-1).  Costs pipelining,
     * buys correctness — the composer can never scan a half-drawn buffer. */
    if (dev->last_fence) {
        VkResult r = tu5_wait_seqno(dev, dev->last_fence, 1000000000ull);
        if (r != VK_SUCCESS) {
            tu5_log("QueueSignalReleaseImageANDROID: drain failed (%d)", r);
            return r;
        }
    }
    *pNativeFenceFd = -1;
    return VK_SUCCESS;
}

static VkResult tu5_QueueWaitIdle(VkQueue q_) {
    tu5_queue *q = (tu5_queue *)q_;
    if (q->dev && q->dev->last_fence)
        return tu5_wait_seqno(q->dev, q->dev->last_fence, 2000000000ull);
    return VK_SUCCESS;
}
static VkResult tu5_DeviceWaitIdle(VkDevice d) {
    tu5_device *dev = (tu5_device *)d;
    if (dev && dev->last_fence)
        return tu5_wait_seqno(dev, dev->last_fence, 2000000000ull);
    return VK_SUCCESS;
}

/* ---- m208a: loader-completeness layer ------------------------------------
 * The REAL Android loader (frameworks/native/vulkan/libvulkan) initializes a
 * full core-1.0 dispatch table at vkCreateInstance / vkCreateDevice time
 * (api_gen.cpp InitDispatchTable): every INIT_PROC(true, ...) entry must
 * resolve non-NULL through Get{Instance,Device}ProcAddr or instance/device
 * creation FAILS.  The m207 harness only replicated driver_gen.cpp (the
 * loader-internal table), so binding into the real loader needs the whole
 * core-1.0 surface.  Procs the bring-up does not yet really implement are
 * typed-shape stubs: no-ops that return VK_SUCCESS and, for Create*-style
 * procs, hand back a tagged dummy non-dispatchable handle (so callers never
 * see VK_NULL_HANDLE).  Anything with a required out-parameter writes a
 * self-consistent value.  Real implementations land milestone by milestone
 * (blit m208b, ANB/swapchain m208c). */

/* Create*-family: VkResult (VkDevice, const *CreateInfo, const
 * VkAllocationCallbacks*, Handle*) — one ABI shape covers AllocateMemory,
 * CreateFence/Semaphore/Event/QueryPool/Buffer/BufferView/ImageView/
 * ShaderModule/PipelineCache/PipelineLayout/Sampler/DescriptorSetLayout/
 * DescriptorPool/Framebuffer/RenderPass/CommandPool. */
static VkResult tu5_stub_create(VkDevice d, const void *ci,
                                const VkAllocationCallbacks *a,
                                uint64_t *out) {
    (void)d;
    (void)ci;
    (void)a;
    *out = TU5_DUMMY_HANDLE;
    return VK_SUCCESS;
}

/* Generic void no-op — used for Destroy/Free/Cmd stubs (no out-params). */
static void tu5_stub_void(void) {}

/* Generic "succeed and do nothing" for VkResult procs with no out-params. */
static VkResult tu5_stub_success(void) { return VK_SUCCESS; }

static void tu5_GetImageSparseMemoryRequirements(
    VkDevice d, VkImage i, uint32_t *count,
    VkSparseImageMemoryRequirements *reqs) {
    (void)d;
    (void)i;
    (void)reqs;
    *count = 0;
}

static void tu5_GetDeviceMemoryCommitment(VkDevice d, VkDeviceMemory m,
                                          VkDeviceSize *bytes) {
    (void)d;
    (void)m;
    *bytes = 0;
}

static void tu5_GetRenderAreaGranularity(VkDevice d, VkRenderPass rp,
                                         VkExtent2D *g) {
    (void)d;
    (void)rp;
    g->width = 1;
    g->height = 1;
}

static VkResult tu5_GetPipelineCacheData(VkDevice d, VkPipelineCache c,
                                         size_t *sz, void *data) {
    (void)d;
    (void)c;
    (void)data;
    *sz = 0;
    return VK_SUCCESS;
}

static VkResult tu5_AllocateDescriptorSets(
    VkDevice d, const VkDescriptorSetAllocateInfo *ai, VkDescriptorSet *out) {
    (void)d;
    for (uint32_t i = 0; i < ai->descriptorSetCount; i++)
        out[i] = (VkDescriptorSet)(uintptr_t)TU5_DUMMY_HANDLE;
    return VK_SUCCESS;
}

static VkResult tu5_CreateGraphicsPipelines(
    VkDevice d, VkPipelineCache c, uint32_t n,
    const VkGraphicsPipelineCreateInfo *ci, const VkAllocationCallbacks *a,
    VkPipeline *out) {
    (void)d;
    (void)c;
    (void)ci;
    (void)a;
    for (uint32_t i = 0; i < n; i++)
        out[i] = (VkPipeline)(uintptr_t)TU5_DUMMY_HANDLE;
    return VK_SUCCESS;
}

static VkResult tu5_CreateComputePipelines(
    VkDevice d, VkPipelineCache c, uint32_t n,
    const VkComputePipelineCreateInfo *ci, const VkAllocationCallbacks *a,
    VkPipeline *out) {
    (void)d;
    (void)c;
    (void)ci;
    (void)a;
    for (uint32_t i = 0; i < n; i++)
        out[i] = (VkPipeline)(uintptr_t)TU5_DUMMY_HANDLE;
    return VK_SUCCESS;
}

/* Instance-level procs the real loader additionally requires. */
static VkResult tu5_GetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice pd, VkFormat fmt, VkImageType type, VkImageTiling tiling,
    VkImageUsageFlags usage, VkImageCreateFlags flags,
    VkImageFormatProperties *p) {
    (void)pd;
    (void)fmt;
    (void)type;
    (void)tiling;
    (void)usage;
    (void)flags;
    memset(p, 0, sizeof(*p));
    p->maxExtent = (VkExtent3D){4096, 4096, 1};
    p->maxMipLevels = 13;
    p->maxArrayLayers = 1;
    p->sampleCounts = VK_SAMPLE_COUNT_1_BIT;
    p->maxResourceSize = 1u << 30;
    return VK_SUCCESS;
}

static void tu5_GetPhysicalDeviceSparseImageFormatProperties(
    VkPhysicalDevice pd, VkFormat fmt, VkImageType type,
    VkSampleCountFlagBits samples, VkImageUsageFlags usage,
    VkImageTiling tiling, uint32_t *count,
    VkSparseImageFormatProperties *props) {
    (void)pd;
    (void)fmt;
    (void)type;
    (void)samples;
    (void)usage;
    (void)tiling;
    (void)props;
    *count = 0; /* no sparse support */
}

/* ---- m208b: real VkDeviceMemory / VkBuffer / VkImage / VkFence ----------- */

static VkResult tu5_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo *ai,
                                   const VkAllocationCallbacks *a,
                                   VkDeviceMemory *out) {
    (void)a;
    tu5_device *dev = (tu5_device *)d;
    tu5_memory *mem = calloc(1, sizeof(*mem));
    if (!mem) return VK_ERROR_OUT_OF_HOST_MEMORY;
    uint64_t size = (ai->allocationSize + 4095) & ~4095ull;
    if (msm_bo_new(dev->fd, size, MSM_BO_WC, &mem->bo)) {
        free(mem);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    mem->dev = dev;
    *out = (VkDeviceMemory)(uintptr_t)mem;
    return VK_SUCCESS;
}

static void tu5_FreeMemory(VkDevice d, VkDeviceMemory m,
                           const VkAllocationCallbacks *a) {
    (void)d;
    (void)a;
    tu5_memory *mem = (tu5_memory *)(uintptr_t)m;
    if (!mem || (uint64_t)(uintptr_t)mem == TU5_DUMMY_HANDLE) return;
    msm_bo_del(mem->dev->fd, &mem->bo);
    free(mem);
}

static VkResult tu5_MapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize off,
                              VkDeviceSize sz, VkMemoryMapFlags f,
                              void **ppData) {
    (void)d;
    (void)sz;
    (void)f;
    tu5_memory *mem = (tu5_memory *)(uintptr_t)m;
    if (!mem || (uint64_t)(uintptr_t)mem == TU5_DUMMY_HANDLE || !mem->bo.map) {
        *ppData = NULL;
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    *ppData = (char *)mem->bo.map + off;
    return VK_SUCCESS;
}

static VkResult tu5_CreateBuffer(VkDevice d, const VkBufferCreateInfo *ci,
                                 const VkAllocationCallbacks *a,
                                 VkBuffer *out) {
    (void)d;
    (void)a;
    tu5_buffer *buf = calloc(1, sizeof(*buf));
    if (!buf) return VK_ERROR_OUT_OF_HOST_MEMORY;
    buf->size = ci->size;
    *out = (VkBuffer)(uintptr_t)buf;
    return VK_SUCCESS;
}

static void tu5_DestroyBuffer(VkDevice d, VkBuffer b,
                              const VkAllocationCallbacks *a) {
    (void)d;
    (void)a;
    tu5_buffer *buf = (tu5_buffer *)(uintptr_t)b;
    if (!buf || (uint64_t)(uintptr_t)buf == TU5_DUMMY_HANDLE) return;
    free(buf);
}

static VkResult tu5_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m,
                                     VkDeviceSize off) {
    (void)d;
    tu5_buffer *buf = (tu5_buffer *)(uintptr_t)b;
    buf->mem = (tu5_memory *)(uintptr_t)m;
    buf->off = off;
    return VK_SUCCESS;
}

static void tu5_GetBufferMemoryRequirements(VkDevice d, VkBuffer b,
                                            VkMemoryRequirements *r) {
    (void)d;
    tu5_buffer *buf = (tu5_buffer *)(uintptr_t)b;
    r->size = (buf->size + TU5_OVERFETCH_PAD + 4095) & ~4095ull;
    r->alignment = 4096;
    r->memoryTypeBits = 1;
}

static VkResult tu5_CreateImage(VkDevice d, const VkImageCreateInfo *ci,
                                const VkAllocationCallbacks *a, VkImage *img) {
    (void)a;
    tu5_device *dev = (tu5_device *)d;
    tu5_image *im = calloc(1, sizeof(*im));
    if (!im) return VK_ERROR_OUT_OF_HOST_MEMORY;
    im->w = ci->extent.width;
    im->h = ci->extent.height;
    im->fmt = ci->format;
    /* m208c: fd5 linear-surface pitch rule (fdl5_layout): RGBA8 (cpp=4)
     * pitch aligns to 1<<(cpp_shift+6) = 256 bytes.  64-byte alignment let
     * 512-wide fills pass but wedged the RB on 1200-wide (pitch 4800)
     * panel surfaces; fd5 would use 4864. */
    im->pitch = tu5_align(im->w * 4, 256);
    im->size = (uint64_t)im->pitch * im->h;

    /* m217: VkNativeBufferANDROID in the pNext chain = swapchain/gralloc
     * import.  minigbm cros_gralloc: data[0] is the dmabuf fd; nb->stride is
     * in PIXELS (msm backend aligns it to 64 px = 256 B for cpp=4, which is
     * exactly the fd5 pitch rule).  SPEC-GPU-02: importing is safe on this
     * 6.12 global-pagetable tree (handle close never unmaps a VMA another
     * client still references); we still hold our GEM handle for the whole
     * image lifetime. */
    for (const VkBaseInStructure *s = (const VkBaseInStructure *)ci->pNext;
         s; s = s->pNext) {
        if ((uint32_t)s->sType != (uint32_t)VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID)
            continue;
        const VkNativeBufferANDROID *nb = (const VkNativeBufferANDROID *)s;
        const native_handle_t *nh = (const native_handle_t *)nb->handle;
        if (!nh || nh->numFds < 1) {
            tu5_log("m217 import: bad native handle (numFds=%d)",
                    nh ? nh->numFds : -1);
            free(im);
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        struct drm_prime_handle ph = {.fd = nh->data[0], .flags = 0};
        if (ioctl(dev->fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph)) {
            tu5_log("m217 import: PRIME_FD_TO_HANDLE failed: %s",
                    strerror(errno));
            free(im);
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        struct drm_msm_gem_info gi = {.handle = ph.handle,
                                      .info = MSM_INFO_GET_IOVA};
        if (ioctl(dev->fd, DRM_IOCTL_MSM_GEM_INFO, &gi)) {
            tu5_log("m217 import: GET_IOVA failed: %s", strerror(errno));
            struct drm_gem_close c = {.handle = ph.handle};
            ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &c);
            free(im);
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        uint32_t pitch = (uint32_t)nb->stride * 4;
        if (pitch == 0 || (pitch & 255)) {
            tu5_log("m217 import: stride %d px -> pitch %u violates fd5 "
                    "256B rule; rejecting", nb->stride, pitch);
            struct drm_gem_close c = {.handle = ph.handle};
            ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &c);
            free(im);
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        im->imported = 1;
        im->gem_handle = ph.handle;
        im->iova = gi.value;
        im->pitch = pitch;
        im->size = (uint64_t)pitch * im->h;
        tu5_log("m217 import: %ux%u stride=%dpx pitch=%uB gem=%u "
                "iova=0x%llx fd0=%d", im->w, im->h, nb->stride, pitch,
                ph.handle, (unsigned long long)gi.value, nh->data[0]);
        break;
    }
    *img = (VkImage)(uintptr_t)im;
    return VK_SUCCESS;
}

static void tu5_DestroyImage(VkDevice d, VkImage img,
                             const VkAllocationCallbacks *a) {
    (void)a;
    tu5_image *im = (tu5_image *)(uintptr_t)img;
    if (!im || (uint64_t)(uintptr_t)im == TU5_DUMMY_HANDLE) return;
    if (im->imported && im->gem_handle) {
        tu5_device *dev = (tu5_device *)d;
        struct drm_gem_close c = {.handle = im->gem_handle};
        ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &c);
    }
    free(im);
}

/* Resolve the render/blit target of an image (imported or bound). */
static int tu5_image_target(const tu5_image *im, uint64_t *iova,
                            uint32_t *handle) {
    if (im->imported) {
        *iova = im->iova;
        *handle = im->gem_handle;
        return 0;
    }
    if (!im->mem) return -1;
    *iova = im->mem->bo.iova + im->off;
    *handle = im->mem->bo.handle;
    return 0;
}

static void tu5_GetImageMemoryRequirements(VkDevice d, VkImage img,
                                            VkMemoryRequirements *r) {
    (void)d;
    tu5_image *im = (tu5_image *)(uintptr_t)img;
    r->size = (im->size + TU5_OVERFETCH_PAD + 4095) & ~4095ull;
    r->alignment = 4096;
    r->memoryTypeBits = 1;
}

static VkResult tu5_BindImageMemory(VkDevice d, VkImage img, VkDeviceMemory m,
                                    VkDeviceSize off) {
    (void)d;
    tu5_image *im = (tu5_image *)(uintptr_t)img;
    im->mem = (tu5_memory *)(uintptr_t)m;
    im->off = off;
    return VK_SUCCESS;
}

static void tu5_GetImageSubresourceLayout(VkDevice d, VkImage img,
                                           const VkImageSubresource *sub,
                                           VkSubresourceLayout *layout) {
    (void)d;
    (void)sub;
    tu5_image *im = (tu5_image *)(uintptr_t)img;
    memset(layout, 0, sizeof(*layout));
    layout->offset = im->off;
    layout->size = im->size;
    layout->rowPitch = im->pitch;
}

/* Fences: seqno of the associated submit on the device submitqueue. */
static VkResult tu5_CreateFence(VkDevice d, const VkFenceCreateInfo *ci,
                                const VkAllocationCallbacks *a, VkFence *out) {
    (void)d;
    (void)a;
    tu5_fence *f = calloc(1, sizeof(*f));
    if (!f) return VK_ERROR_OUT_OF_HOST_MEMORY;
    if (ci && (ci->flags & VK_FENCE_CREATE_SIGNALED_BIT)) f->submitted = 0;
    *out = (VkFence)(uintptr_t)f;
    return VK_SUCCESS;
}

static void tu5_DestroyFence(VkDevice d, VkFence fh,
                             const VkAllocationCallbacks *a) {
    (void)d;
    (void)a;
    tu5_fence *f = (tu5_fence *)(uintptr_t)fh;
    if (!f || (uint64_t)(uintptr_t)f == TU5_DUMMY_HANDLE) return;
    free(f);
}

static VkResult tu5_ResetFences(VkDevice d, uint32_t n, const VkFence *fs) {
    (void)d;
    for (uint32_t i = 0; i < n; i++) {
        tu5_fence *f = (tu5_fence *)(uintptr_t)fs[i];
        if (f && (uint64_t)(uintptr_t)f != TU5_DUMMY_HANDLE) f->submitted = 0;
    }
    return VK_SUCCESS;
}

static VkResult tu5_wait_seqno(tu5_device *dev, uint32_t seqno,
                               uint64_t timeout_ns) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    if (timeout_ns > 10000000000ull) timeout_ns = 10000000000ull;
    ts.tv_sec += (time_t)(timeout_ns / 1000000000ull);
    ts.tv_nsec += (long)(timeout_ns % 1000000000ull);
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec++;
        ts.tv_nsec -= 1000000000L;
    }
    struct drm_msm_wait_fence wf = {
        .fence = seqno,
        .queueid = dev->queue_id,
        .timeout = {.tv_sec = ts.tv_sec, .tv_nsec = ts.tv_nsec},
    };
    if (ioctl(dev->fd, DRM_IOCTL_MSM_WAIT_FENCE, &wf))
        return errno == ETIMEDOUT ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
    return VK_SUCCESS;
}

static VkResult tu5_WaitForFences(VkDevice d, uint32_t n, const VkFence *fs,
                                  VkBool32 all, uint64_t timeout) {
    (void)all;
    tu5_device *dev = (tu5_device *)d;
    for (uint32_t i = 0; i < n; i++) {
        tu5_fence *f = (tu5_fence *)(uintptr_t)fs[i];
        if (!f || (uint64_t)(uintptr_t)f == TU5_DUMMY_HANDLE || !f->submitted)
            continue;
        VkResult r = tu5_wait_seqno(dev, f->seqno, timeout);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}

static VkResult tu5_GetFenceStatus(VkDevice d, VkFence fh) {
    tu5_device *dev = (tu5_device *)d;
    tu5_fence *f = (tu5_fence *)(uintptr_t)fh;
    if (!f || (uint64_t)(uintptr_t)f == TU5_DUMMY_HANDLE || !f->submitted)
        return VK_SUCCESS;
    return tu5_wait_seqno(dev, f->seqno, 0) == VK_SUCCESS ? VK_SUCCESS
                                                          : VK_NOT_READY;
}

/* ---- m208b: blit-backed vkCmd* ------------------------------------------- */

static int tu5_fill_use_copy_mode(void) {
    static int cached = -1;
    if (cached < 0) {
        char v[92] = "";
        __system_property_get("vendor.tu5.fill", v);
        cached = (v[0] == 'c') ? 1 : 0; /* "copy" -> seed+doubling fallback */
    }
    return cached;
}

static void tu5_image_iova(const tu5_image *im, uint64_t *iova) {
    *iova = im->mem->bo.iova + im->off;
}

static void tu5_CmdClearColorImage(VkCommandBuffer cb_, VkImage img,
                                   VkImageLayout layout,
                                   const VkClearColorValue *color,
                                   uint32_t rangeCount,
                                   const VkImageSubresourceRange *ranges) {
    (void)layout;
    (void)rangeCount;
    (void)ranges;
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    tu5_image *im = (tu5_image *)(uintptr_t)img;
    if (!im || !im->mem) return;
    uint8_t rgba[4];
    for (int i = 0; i < 4; i++) {
        float f = color->float32[i];
        if (f < 0.0f) f = 0.0f;
        if (f > 1.0f) f = 1.0f;
        rgba[i] = (uint8_t)(f * 255.0f + 0.5f);
    }
    uint64_t iova;
    tu5_image_iova(im, &iova);
    tu5_cb_use_bo(cb, &im->mem->bo, MSM_SUBMIT_BO_WRITE);

    if (!tu5_fill_use_copy_mode()) {
        tu5_emit_2d_fill(cb, iova, im->pitch, im->pitch, 0, 0,
                         im->w - 1, im->h - 1, rgba);
        return;
    }

    /* Fallback: CP_MEM_WRITE seeds row 0, then log2 row-doubling copies. */
    uint32_t px = (uint32_t)rgba[0] | ((uint32_t)rgba[1] << 8) |
                  ((uint32_t)rgba[2] << 16) | ((uint32_t)rgba[3] << 24);
    uint32_t row_dw = im->pitch / 4;
    uint32_t *p = tu5_cs_reserve(cb, row_dw + 3);
    if (!p) return;
    *p++ = tu5_pkt7(CP_MEM_WRITE, (uint16_t)(row_dw + 2));
    *p++ = (uint32_t)(iova & 0xffffffffu);
    *p++ = (uint32_t)(iova >> 32);
    for (uint32_t i = 0; i < row_dw; i++) *p++ = px;
    tu5_cs_pkt7(cb, CP_WAIT_FOR_IDLE, NULL, 0);
    for (uint32_t filled = 1; filled < im->h; filled *= 2) {
        uint32_t n = filled;
        if (filled + n > im->h) n = im->h - filled;
        tu5_emit_2d_copy(cb, iova, im->pitch, im->pitch, iova,
                         im->pitch, im->pitch, 0, 0, im->w - 1, n - 1,
                         0, filled, im->w - 1, filled + n - 1);
    }
}

static void tu5_CmdCopyImage(VkCommandBuffer cb_, VkImage src_,
                             VkImageLayout sl, VkImage dst_, VkImageLayout dl,
                             uint32_t n, const VkImageCopy *regions) {
    (void)sl;
    (void)dl;
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    tu5_image *src = (tu5_image *)(uintptr_t)src_;
    tu5_image *dst = (tu5_image *)(uintptr_t)dst_;
    if (!src || !src->mem || !dst || !dst->mem) return;
    uint64_t siova, diova;
    tu5_image_iova(src, &siova);
    tu5_image_iova(dst, &diova);
    tu5_cb_use_bo(cb, &src->mem->bo, MSM_SUBMIT_BO_READ);
    tu5_cb_use_bo(cb, &dst->mem->bo, MSM_SUBMIT_BO_WRITE);
    for (uint32_t i = 0; i < n; i++) {
        const VkImageCopy *r = &regions[i];
        tu5_emit_2d_copy(
            cb, siova, src->pitch, src->pitch, diova, dst->pitch,
            dst->pitch, r->srcOffset.x, r->srcOffset.y,
            r->srcOffset.x + r->extent.width - 1,
            r->srcOffset.y + r->extent.height - 1, r->dstOffset.x,
            r->dstOffset.y, r->dstOffset.x + r->extent.width - 1,
            r->dstOffset.y + r->extent.height - 1);
    }
}

static void tu5_CmdCopyBufferToImage(VkCommandBuffer cb_, VkBuffer src_,
                                     VkImage dst_, VkImageLayout dl,
                                     uint32_t n,
                                     const VkBufferImageCopy *regions) {
    (void)dl;
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    tu5_buffer *src = (tu5_buffer *)(uintptr_t)src_;
    tu5_image *dst = (tu5_image *)(uintptr_t)dst_;
    if (!src || !src->mem || !dst || !dst->mem) return;
    uint64_t diova;
    tu5_image_iova(dst, &diova);
    tu5_cb_use_bo(cb, &src->mem->bo, MSM_SUBMIT_BO_READ);
    tu5_cb_use_bo(cb, &dst->mem->bo, MSM_SUBMIT_BO_WRITE);
    for (uint32_t i = 0; i < n; i++) {
        const VkBufferImageCopy *r = &regions[i];
        uint32_t rowpx =
            r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
        uint32_t bpitch = rowpx * 4; /* caller must keep this 64-aligned */
        uint64_t siova = src->mem->bo.iova + src->off + r->bufferOffset;
        tu5_emit_2d_copy(cb, siova, bpitch, bpitch, diova, dst->pitch,
                         dst->pitch, 0, 0, r->imageExtent.width - 1,
                         r->imageExtent.height - 1, r->imageOffset.x,
                         r->imageOffset.y,
                         r->imageOffset.x + r->imageExtent.width - 1,
                         r->imageOffset.y + r->imageExtent.height - 1);
    }
}

static void tu5_CmdCopyImageToBuffer(VkCommandBuffer cb_, VkImage src_,
                                     VkImageLayout sl, VkBuffer dst_,
                                     uint32_t n,
                                     const VkBufferImageCopy *regions) {
    (void)sl;
    tu5_cmdbuf *cb = (tu5_cmdbuf *)cb_;
    tu5_image *src = (tu5_image *)(uintptr_t)src_;
    tu5_buffer *dst = (tu5_buffer *)(uintptr_t)dst_;
    if (!src || !src->mem || !dst || !dst->mem) return;
    uint64_t siova;
    tu5_image_iova(src, &siova);
    tu5_cb_use_bo(cb, &src->mem->bo, MSM_SUBMIT_BO_READ);
    tu5_cb_use_bo(cb, &dst->mem->bo, MSM_SUBMIT_BO_WRITE);
    for (uint32_t i = 0; i < n; i++) {
        const VkBufferImageCopy *r = &regions[i];
        uint32_t rowpx =
            r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
        uint32_t bpitch = rowpx * 4;
        uint64_t diova = dst->mem->bo.iova + dst->off + r->bufferOffset;
        tu5_emit_2d_copy(cb, siova, src->pitch, src->pitch, diova,
                         bpitch, bpitch,
                         r->imageOffset.x, r->imageOffset.y,
                         r->imageOffset.x + r->imageExtent.width - 1,
                         r->imageOffset.y + r->imageExtent.height - 1, 0, 0,
                         r->imageExtent.width - 1, r->imageExtent.height - 1);
    }
}

/* ---- proc address tables ------------------------------------------------ */
struct tu5_proc {
    const char *name;
    PFN_vkVoidFunction fp;
};

#define TU5_P(name, fp) {"vk" #name, (PFN_vkVoidFunction)(fp)}

static const struct tu5_proc g_instance_procs[] = {
    TU5_P(GetInstanceProcAddr, tu5_GetInstanceProcAddr),
    TU5_P(CreateInstance, tu5_CreateInstance),
    TU5_P(DestroyInstance, tu5_DestroyInstance),
    TU5_P(EnumerateInstanceExtensionProperties,
          tu5_EnumerateInstanceExtensionProperties),
    TU5_P(EnumeratePhysicalDevices, tu5_EnumeratePhysicalDevices),
    TU5_P(GetPhysicalDeviceProperties, tu5_GetPhysicalDeviceProperties),
    TU5_P(GetPhysicalDeviceQueueFamilyProperties,
          tu5_GetPhysicalDeviceQueueFamilyProperties),
    TU5_P(GetPhysicalDeviceMemoryProperties,
          tu5_GetPhysicalDeviceMemoryProperties),
    TU5_P(GetPhysicalDeviceFeatures, tu5_GetPhysicalDeviceFeatures),
    TU5_P(GetPhysicalDeviceFormatProperties,
          tu5_GetPhysicalDeviceFormatProperties),
    TU5_P(GetPhysicalDeviceImageFormatProperties,
          tu5_GetPhysicalDeviceImageFormatProperties),
    TU5_P(GetPhysicalDeviceSparseImageFormatProperties,
          tu5_GetPhysicalDeviceSparseImageFormatProperties),
    TU5_P(EnumerateDeviceExtensionProperties,
          tu5_EnumerateDeviceExtensionProperties),
    TU5_P(CreateDevice, tu5_CreateDevice),
    TU5_P(GetDeviceProcAddr, tu5_GetDeviceProcAddr),
};

/* Full core-1.0 device proc surface: every INIT_PROC(true, dev, …) in the
 * real loader's api_gen.cpp must resolve non-NULL or vkCreateDevice fails. */
static const struct tu5_proc g_device_procs[] = {
    /* real implementations */
    TU5_P(GetDeviceProcAddr, tu5_GetDeviceProcAddr),
    TU5_P(DestroyDevice, tu5_DestroyDevice),
    TU5_P(GetDeviceQueue, tu5_GetDeviceQueue),
    TU5_P(QueueSubmit, tu5_QueueSubmit),
    TU5_P(QueueWaitIdle, tu5_QueueWaitIdle),
    TU5_P(DeviceWaitIdle, tu5_DeviceWaitIdle),
    TU5_P(AllocateCommandBuffers, tu5_AllocateCommandBuffers),
    TU5_P(BeginCommandBuffer, tu5_BeginCommandBuffer),
    TU5_P(EndCommandBuffer, tu5_EndCommandBuffer),
    TU5_P(CreateImage, tu5_CreateImage),
    TU5_P(DestroyImage, tu5_DestroyImage),
    /* m208b real objects + blits */
    TU5_P(AllocateMemory, tu5_AllocateMemory),
    TU5_P(FreeMemory, tu5_FreeMemory),
    TU5_P(MapMemory, tu5_MapMemory),
    TU5_P(CreateBuffer, tu5_CreateBuffer),
    TU5_P(DestroyBuffer, tu5_DestroyBuffer),
    TU5_P(BindBufferMemory, tu5_BindBufferMemory),
    TU5_P(GetBufferMemoryRequirements, tu5_GetBufferMemoryRequirements),
    TU5_P(GetImageMemoryRequirements, tu5_GetImageMemoryRequirements),
    TU5_P(BindImageMemory, tu5_BindImageMemory),
    TU5_P(GetImageSubresourceLayout, tu5_GetImageSubresourceLayout),
    TU5_P(CreateFence, tu5_CreateFence),
    TU5_P(DestroyFence, tu5_DestroyFence),
    TU5_P(ResetFences, tu5_ResetFences),
    TU5_P(GetFenceStatus, tu5_GetFenceStatus),
    TU5_P(WaitForFences, tu5_WaitForFences),
    TU5_P(CmdClearColorImage, tu5_CmdClearColorImage),
    TU5_P(CmdCopyImage, tu5_CmdCopyImage),
    TU5_P(CmdCopyBufferToImage, tu5_CmdCopyBufferToImage),
    TU5_P(CmdCopyImageToBuffer, tu5_CmdCopyImageToBuffer),
    /* m217 renderpass shape + Android WSI */
    TU5_P(CreateImageView, tu5_CreateImageView),
    TU5_P(DestroyImageView, tu5_DestroyImageView),
    TU5_P(CreateFramebuffer, tu5_CreateFramebuffer),
    TU5_P(DestroyFramebuffer, tu5_DestroyFramebuffer),
    TU5_P(CmdBeginRenderPass, tu5_CmdBeginRenderPass),
    TU5_P(CmdEndRenderPass, tu5_CmdEndRenderPass),
    TU5_P(CmdDraw, tu5_CmdDraw),
    TU5_P(GetSwapchainGrallocUsageANDROID, tu5_GetSwapchainGrallocUsageANDROID),
    TU5_P(AcquireImageANDROID, tu5_AcquireImageANDROID),
    TU5_P(QueueSignalReleaseImageANDROID, tu5_QueueSignalReleaseImageANDROID),
    /* typed stubs with out-params */
    TU5_P(GetImageSparseMemoryRequirements,
          tu5_GetImageSparseMemoryRequirements),
    TU5_P(GetDeviceMemoryCommitment, tu5_GetDeviceMemoryCommitment),
    TU5_P(GetRenderAreaGranularity, tu5_GetRenderAreaGranularity),
    TU5_P(GetPipelineCacheData, tu5_GetPipelineCacheData),
    TU5_P(AllocateDescriptorSets, tu5_AllocateDescriptorSets),
    TU5_P(CreateGraphicsPipelines, tu5_CreateGraphicsPipelines),
    TU5_P(CreateComputePipelines, tu5_CreateComputePipelines),
    /* Create*-shape stubs (dummy non-NULL handle, VK_SUCCESS) */
    TU5_P(CreateSemaphore, tu5_stub_create),
    TU5_P(CreateEvent, tu5_stub_create),
    TU5_P(CreateQueryPool, tu5_stub_create),
    TU5_P(CreateBufferView, tu5_stub_create),
    TU5_P(CreateShaderModule, tu5_stub_create),
    TU5_P(CreatePipelineCache, tu5_stub_create),
    TU5_P(CreatePipelineLayout, tu5_stub_create),
    TU5_P(CreateSampler, tu5_stub_create),
    TU5_P(CreateDescriptorSetLayout, tu5_stub_create),
    TU5_P(CreateDescriptorPool, tu5_stub_create),
    TU5_P(CreateRenderPass, tu5_stub_create),
    TU5_P(CreateCommandPool, tu5_stub_create),
    /* VkResult no-op stubs */
    TU5_P(FlushMappedMemoryRanges, tu5_stub_success),
    TU5_P(InvalidateMappedMemoryRanges, tu5_stub_success),
    TU5_P(QueueBindSparse, tu5_stub_success),
    TU5_P(GetEventStatus, tu5_stub_success),
    TU5_P(SetEvent, tu5_stub_success),
    TU5_P(ResetEvent, tu5_stub_success),
    TU5_P(GetQueryPoolResults, tu5_stub_success),
    TU5_P(MergePipelineCaches, tu5_stub_success),
    TU5_P(ResetDescriptorPool, tu5_stub_success),
    TU5_P(FreeDescriptorSets, tu5_stub_success),
    TU5_P(ResetCommandPool, tu5_stub_success),
    TU5_P(ResetCommandBuffer, tu5_stub_success),
    /* void no-op stubs */
    TU5_P(UnmapMemory, tu5_stub_void),
    TU5_P(DestroySemaphore, tu5_stub_void),
    TU5_P(DestroyEvent, tu5_stub_void),
    TU5_P(DestroyQueryPool, tu5_stub_void),
    TU5_P(DestroyBufferView, tu5_stub_void),
    TU5_P(DestroyShaderModule, tu5_stub_void),
    TU5_P(DestroyPipelineCache, tu5_stub_void),
    TU5_P(DestroyPipeline, tu5_stub_void),
    TU5_P(DestroyPipelineLayout, tu5_stub_void),
    TU5_P(DestroySampler, tu5_stub_void),
    TU5_P(DestroyDescriptorSetLayout, tu5_stub_void),
    TU5_P(DestroyDescriptorPool, tu5_stub_void),
    TU5_P(UpdateDescriptorSets, tu5_stub_void),
    TU5_P(DestroyRenderPass, tu5_stub_void),
    TU5_P(DestroyCommandPool, tu5_stub_void),
    TU5_P(FreeCommandBuffers, tu5_stub_void),
    TU5_P(CmdBindPipeline, tu5_stub_void),
    TU5_P(CmdSetViewport, tu5_stub_void),
    TU5_P(CmdSetScissor, tu5_stub_void),
    TU5_P(CmdSetLineWidth, tu5_stub_void),
    TU5_P(CmdSetDepthBias, tu5_stub_void),
    TU5_P(CmdSetBlendConstants, tu5_stub_void),
    TU5_P(CmdSetDepthBounds, tu5_stub_void),
    TU5_P(CmdSetStencilCompareMask, tu5_stub_void),
    TU5_P(CmdSetStencilWriteMask, tu5_stub_void),
    TU5_P(CmdSetStencilReference, tu5_stub_void),
    TU5_P(CmdBindDescriptorSets, tu5_stub_void),
    TU5_P(CmdBindIndexBuffer, tu5_stub_void),
    TU5_P(CmdBindVertexBuffers, tu5_stub_void),
    TU5_P(CmdDrawIndexed, tu5_stub_void),
    TU5_P(CmdDrawIndirect, tu5_stub_void),
    TU5_P(CmdDrawIndexedIndirect, tu5_stub_void),
    TU5_P(CmdDispatch, tu5_stub_void),
    TU5_P(CmdDispatchIndirect, tu5_stub_void),
    TU5_P(CmdCopyBuffer, tu5_stub_void),
    TU5_P(CmdBlitImage, tu5_stub_void),
    TU5_P(CmdUpdateBuffer, tu5_stub_void),
    TU5_P(CmdFillBuffer, tu5_stub_void),
    TU5_P(CmdClearDepthStencilImage, tu5_stub_void),
    TU5_P(CmdClearAttachments, tu5_stub_void),
    TU5_P(CmdResolveImage, tu5_stub_void),
    TU5_P(CmdSetEvent, tu5_stub_void),
    TU5_P(CmdResetEvent, tu5_stub_void),
    TU5_P(CmdWaitEvents, tu5_stub_void),
    TU5_P(CmdPipelineBarrier, tu5_stub_void),
    TU5_P(CmdBeginQuery, tu5_stub_void),
    TU5_P(CmdEndQuery, tu5_stub_void),
    TU5_P(CmdResetQueryPool, tu5_stub_void),
    TU5_P(CmdWriteTimestamp, tu5_stub_void),
    TU5_P(CmdCopyQueryPoolResults, tu5_stub_void),
    TU5_P(CmdPushConstants, tu5_stub_void),
    TU5_P(CmdNextSubpass, tu5_stub_void),
    TU5_P(CmdExecuteCommands, tu5_stub_void),
    /* vendor bring-up entrypoints */
    {"vkCmdWriteSentinelTB8703N", (PFN_vkVoidFunction)tu5_CmdWriteSentinel},
    {"vkWaitReadSentinelTB8703N", (PFN_vkVoidFunction)tu5_WaitReadSentinel},
    {"vkFillScanoutTB8703N", (PFN_vkVoidFunction)tu5_FillScanout},
    {"vkDrawTriTB8703N", (PFN_vkVoidFunction)tu5_DrawTri},
};

static PFN_vkVoidFunction tu5_GetInstanceProcAddr(VkInstance instance,
                                                  const char *name) {
    (void)instance;
    for (size_t i = 0; i < sizeof(g_instance_procs) / sizeof(g_instance_procs[0]);
         i++)
        if (!strcmp(name, g_instance_procs[i].name)) return g_instance_procs[i].fp;
    for (size_t i = 0; i < sizeof(g_device_procs) / sizeof(g_device_procs[0]);
         i++)
        if (!strcmp(name, g_device_procs[i].name)) return g_device_procs[i].fp;
    return NULL;
}

static PFN_vkVoidFunction tu5_GetDeviceProcAddr(VkDevice device,
                                                const char *name) {
    (void)device;
    for (size_t i = 0; i < sizeof(g_device_procs) / sizeof(g_device_procs[0]);
         i++)
        if (!strcmp(name, g_device_procs[i].name)) return g_device_procs[i].fp;
    return NULL;
}

/* ---- hwvulkan HAL module entry ------------------------------------------ */
static int tu5_hal_open(const struct hw_module_t *module, const char *id,
                        struct hw_device_t **device);

static hw_module_methods_t tu5_hal_methods = {.open = tu5_hal_open};

static hwvulkan_device_t tu5_hal_device = {
    .common =
        {
            .tag = HARDWARE_DEVICE_TAG,
            .version = HWVULKAN_DEVICE_API_VERSION_0_1,
            .module = NULL,
            .close = NULL,
        },
    .EnumerateInstanceExtensionProperties =
        tu5_EnumerateInstanceExtensionProperties,
    .CreateInstance = tu5_CreateInstance,
    .GetInstanceProcAddr = tu5_GetInstanceProcAddr,
};

static int tu5_hal_close(struct hw_device_t *device) {
    (void)device;
    return 0;
}

static int tu5_hal_open(const struct hw_module_t *module, const char *id,
                        struct hw_device_t **device) {
    if (strcmp(id, HWVULKAN_DEVICE_0) != 0) return -EINVAL;
    tu5_hal_device.common.module = (struct hw_module_t *)module;
    tu5_hal_device.common.close = tu5_hal_close;
    *device = &tu5_hal_device.common;
    tu5_log("hwvulkan HAL open(%s) ok", id);
    return 0;
}

/* HAL_MODULE_INFO_SYM — the symbol the Android Vulkan loader dlsym()s. */
__attribute__((visibility("default"))) hwvulkan_module_t HMI = {
    .common =
        {
            .tag = HARDWARE_MODULE_TAG,
            .module_api_version = HWVULKAN_MODULE_API_VERSION_0_1,
            .hal_api_version = HARDWARE_HAL_API_VERSION,
            .id = HWVULKAN_HARDWARE_MODULE_ID,
            .name = "TB8703N M207 a5xx Vulkan ICD",
            .author = "autodev campaign",
            .methods = &tu5_hal_methods,
            .dso = NULL,
            .reserved = {0},
        },
};
