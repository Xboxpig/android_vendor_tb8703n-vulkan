/*
 * vk_wsi_test.c — TB8703N-M217a: gralloc BO import + renderpass-API draw
 * (SPEC-VULKAN-01 m2xx-wsi, first half: import correctness before present).
 *
 * Allocates a REAL gralloc buffer (AHardwareBuffer -> minigbm cros_gralloc,
 * the exact allocator SurfaceFlinger swapchains use), hands its
 * buffer_handle_t to the ICD through VkNativeBufferANDROID (the same struct
 * the loader's swapchain passes), then renders through the STANDARD API
 * shape a swapchain client uses:
 *
 *   vkCreateImage(+VkNativeBufferANDROID) -> vkCreateImageView ->
 *   vkCreateFramebuffer -> vkCmdBeginRenderPass(clear) -> vkCmdDraw ->
 *   vkQueueSubmit -> vkWaitForFences
 *
 * and finally byte-verifies the result THROUGH THE GRALLOC MAPPER
 * (AHardwareBuffer_lock) — proving PRIME import, iova sharing, fd5 pitch
 * compatibility with minigbm strides, and CPU/GPU coherence across the
 * gralloc path.  Expected image: clear green background, ir3 FS-color
 * triangle over the upper-left half-plane.
 *
 * Also asserts the loader maps our VK_ANDROID_native_buffer to
 * VK_KHR_swapchain in the app-visible device extension list.
 */

#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <drm/drm.h>

#include <android/hardware_buffer.h>
#include <vndk/hardware_buffer.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_android_native_buffer.h>

static int g_fail = 0;
#define CHECK(cond, ...)                  \
    do {                                  \
        if (cond) {                       \
            printf("PASS: " __VA_ARGS__); \
            printf("\n");                 \
        } else {                          \
            printf("FAIL: " __VA_ARGS__); \
            printf("\n");                 \
            g_fail = 1;                   \
        }                                 \
    } while (0)

/* ir3 FS color (1.0, 0.4, 0.125, 1.0) as RGBA8 bytes; B rounds 31/32 */
static int px_is_fs_color(uint32_t px) {
    uint8_t r = px & 0xff, g = (px >> 8) & 0xff, b = (px >> 16) & 0xff,
            a = px >> 24;
    return r == 0xff && g == 0x66 && (b == 0x1f || b == 0x20) && a == 0xff;
}
/* clear color (0, 0.5, 0, 1) -> bytes (0, 128, 0, 255) */
static int px_is_clear(uint32_t px) { return px == 0xff008000u; }

int main(void) {
    printf("== m217a: gralloc import + renderpass draw (WSI first half) ==\n");

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "m217a-wsi-test",
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) {
        printf("FAIL: vkCreateInstance\n");
        return 1;
    }
    uint32_t n = 1;
    VkPhysicalDevice pd;
    vkEnumeratePhysicalDevices(inst, &n, &pd);

    /* -- loader must map VK_ANDROID_native_buffer -> VK_KHR_swapchain ----- */
    uint32_t extn = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &extn, NULL);
    VkExtensionProperties *exts = calloc(extn, sizeof(*exts));
    vkEnumerateDeviceExtensionProperties(pd, NULL, &extn, exts);
    int have_swapchain = 0;
    for (uint32_t i = 0; i < extn; i++)
        if (!strcmp(exts[i].extensionName, "VK_KHR_swapchain"))
            have_swapchain = 1;
    CHECK(have_swapchain,
          "VK_KHR_swapchain visible to apps (%u device exts)", extn);
    free(exts);

    const char *dev_exts[] = {"VK_KHR_swapchain"};
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev;
    VkResult vr = vkCreateDevice(pd, &dci, NULL, &dev);
    CHECK(vr == VK_SUCCESS, "vkCreateDevice with VK_KHR_swapchain (vr=%d)", vr);
    if (vr != VK_SUCCESS) return 1;
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    /* -- allocate a real gralloc buffer ------------------------------------ */
    const uint32_t W = 256, H = 256;
    AHardwareBuffer_Desc desc = {
        .width = W,
        .height = H,
        .layers = 1,
        .format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
        .usage = AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER |
                 AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                 AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
    };
    AHardwareBuffer *ahb = NULL;
    int arc = AHardwareBuffer_allocate(&desc, &ahb);
    CHECK(arc == 0 && ahb, "AHardwareBuffer_allocate 256x256 RGBA8 (rc=%d)",
          arc);
    if (arc) return 1;
    AHardwareBuffer_Desc got;
    AHardwareBuffer_describe(ahb, &got);
    printf("info: gralloc stride=%u px (pitch %u B)\n", got.stride,
           got.stride * 4);
    CHECK((got.stride * 4) % 256 == 0,
          "minigbm stride meets fd5 256B pitch rule");
    const native_handle_t *nh = AHardwareBuffer_getNativeHandle(ahb);
    CHECK(nh && nh->numFds >= 1, "native handle has dmabuf fd (numFds=%d)",
          nh ? nh->numFds : -1);

    /* -- import through VkNativeBufferANDROID (the swapchain path) --------- */
    VkNativeBufferANDROID nb = {
        .sType = VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
        .handle = nh,
        .stride = (int)got.stride,
        .format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
        .usage = 0x300,
    };
    VkImageCreateInfo ici2 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &nb,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {W, H, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    };
    VkImage img;
    vr = vkCreateImage(dev, &ici2, NULL, &img);
    CHECK(vr == VK_SUCCESS, "vkCreateImage imports gralloc BO (vr=%d)", vr);
    if (vr != VK_SUCCESS) return 1;

    /* -- standard renderpass API shape ------------------------------------- */
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
    };
    VkImageView view;
    vr = vkCreateImageView(dev, &vci, NULL, &view);
    CHECK(vr == VK_SUCCESS, "vkCreateImageView (vr=%d)", vr);

    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
    };
    VkRenderPass rp;
    vkCreateRenderPass(dev, &rpci, NULL, &rp);

    VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp,
        .attachmentCount = 1,
        .pAttachments = &view,
        .width = W,
        .height = H,
        .layers = 1,
    };
    VkFramebuffer fb;
    vr = vkCreateFramebuffer(dev, &fbci, NULL, &fb);
    CHECK(vr == VK_SUCCESS, "vkCreateFramebuffer (vr=%d)", vr);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb;
    vkAllocateCommandBuffers(dev, &cbai, &cb);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    vkBeginCommandBuffer(cb, &cbbi);
    VkClearValue clear = {.color = {.float32 = {0.0f, 0.5f, 0.0f, 1.0f}}};
    VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = rp,
        .framebuffer = fb,
        .renderArea = {{0, 0}, {W, H}},
        .clearValueCount = 1,
        .pClearValues = &clear,
    };
    vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(cb);
    vr = vkEndCommandBuffer(cb);
    CHECK(vr == VK_SUCCESS, "record clear+draw (vr=%d)", vr);

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    vkCreateFence(dev, &fci, NULL, &fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    vr = vkQueueSubmit(queue, 1, &si, fence);
    CHECK(vr == VK_SUCCESS, "vkQueueSubmit into imported BO (vr=%d)", vr);
    vr = vkWaitForFences(dev, 1, &fence, VK_TRUE, 2000000000ull);
    CHECK(vr == VK_SUCCESS, "fence retired (vr=%d)", vr);

    /* -- verify through the gralloc mapper ---------------------------------- */
    void *cpu = NULL;
    arc = AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1,
                               NULL, &cpu);
    CHECK(arc == 0 && cpu, "AHardwareBuffer_lock (rc=%d)", arc);
    uint32_t bad_in = 0, bad_out = 0, pitch_px = got.stride;
    if (cpu) {
        const uint32_t *p = (const uint32_t *)cpu;
        for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < W; x++) {
                int32_t d = (int32_t)(x + y) - (int32_t)(W - 1);
                if (d >= -1 && d <= 1) continue; /* raster edge band */
                uint32_t v = p[y * pitch_px + x];
                if (d < 0) {
                    if (!px_is_fs_color(v)) bad_in++;
                } else {
                    if (!px_is_clear(v)) bad_out++;
                }
            }
        }
        printf("info: corner in(1,1)=0x%08x out(%u,%u)=0x%08x\n",
               p[1 * pitch_px + 1], W - 2, H - 2,
               p[(H - 2) * pitch_px + (W - 2)]);
        AHardwareBuffer_unlock(ahb, NULL);
    }
    CHECK(bad_in == 0, "triangle interior = ir3 FS color (bad=%u)", bad_in);
    CHECK(bad_out == 0, "exterior = 2D-clear green (bad=%u)", bad_out);

    /* -- 30-frame soak ------------------------------------------------------ */
    int soak_fail = 0;
    for (int i = 0; i < 30; i++) {
        vkResetFences(dev, 1, &fence);
        vkBeginCommandBuffer(cb, &cbbi);
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        vkEndCommandBuffer(cb);
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) soak_fail++;
        if (vkWaitForFences(dev, 1, &fence, VK_TRUE, 2000000000ull) !=
            VK_SUCCESS)
            soak_fail++;
    }
    CHECK(soak_fail == 0, "30-frame import-target soak (fails=%d)", soak_fail);

    /* -- SPEC-GPU-02 adversarial shared-BO phase (behavior contract 4) ------
     * Process B imports the SAME gralloc BO on its OWN drm_file
     * (PRIME_FD_TO_HANDLE), closes its GEM handle, and exits (drm_file
     * release).  Under the audited 6.12 semantics (msm_gem_close =
     * accounting no-op, single global a5xx aspace, SET_IOVA guarded)
     * neither close may tear down the VMA process A still uses.  A then
     * re-renders with a NEW clear color and byte-verifies the result. */
    {
        pid_t child = fork();
        if (child == 0) {
            const native_handle_t *h = AHardwareBuffer_getNativeHandle(ahb);
            if (!h || h->numFds < 1) _exit(9);
            int dfd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
            if (dfd < 0) _exit(10);
            struct drm_prime_handle ph = {.fd = h->data[0]};
            if (ioctl(dfd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph)) _exit(11);
            struct drm_gem_close gc = {.handle = ph.handle};
            if (ioctl(dfd, DRM_IOCTL_GEM_CLOSE, &gc)) _exit(12);
            close(dfd); /* drm_file release: the second teardown path */
            _exit(0);
        }
        int st = -1;
        waitpid(child, &st, 0);
        int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        CHECK(rc == 0,
              "gpu02 adversary B: PRIME import + GEM_CLOSE + drm_file "
              "release (rc=%d)",
              rc);

        /* A re-renders AFTER B's closes; blue clear proves fresh bytes. */
        VkClearValue clear2 = {.color = {.float32 = {0.0f, 0.0f, 0.5f, 1.0f}}};
        VkRenderPassBeginInfo rpbi2 = rpbi;
        rpbi2.pClearValues = &clear2;
        vkResetFences(dev, 1, &fence);
        vkBeginCommandBuffer(cb, &cbbi);
        vkCmdBeginRenderPass(cb, &rpbi2, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        vkEndCommandBuffer(cb);
        vr = vkQueueSubmit(queue, 1, &si, fence);
        CHECK(vr == VK_SUCCESS, "gpu02 post-adversary submit (vr=%d)", vr);
        vr = vkWaitForFences(dev, 1, &fence, VK_TRUE, 2000000000ull);
        CHECK(vr == VK_SUCCESS, "gpu02 post-adversary fence retired (vr=%d)",
              vr);

        void *cpu2 = NULL;
        arc = AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
                                   -1, NULL, &cpu2);
        CHECK(arc == 0 && cpu2, "gpu02 post-adversary lock (rc=%d)", arc);
        uint32_t bad2_in = 0, bad2_out = 0;
        if (cpu2) {
            const uint32_t *p = (const uint32_t *)cpu2;
            for (uint32_t y = 0; y < H; y++) {
                for (uint32_t x = 0; x < W; x++) {
                    int32_t d = (int32_t)(x + y) - (int32_t)(W - 1);
                    if (d >= -1 && d <= 1) continue; /* raster edge band */
                    uint32_t v = p[y * pitch_px + x];
                    if (d < 0) {
                        if (!px_is_fs_color(v)) bad2_in++;
                    } else {
                        /* (0,0,0.5,1) -> RGBA8 bytes (0,0,128,255) */
                        if (v != 0xff800000u) bad2_out++;
                    }
                }
            }
            AHardwareBuffer_unlock(ahb, NULL);
        }
        CHECK(bad2_in == 0 && bad2_out == 0,
              "gpu02 post-adversary content byte-verified (bad_in=%u "
              "bad_out=%u)",
              bad2_in, bad2_out);
    }

    vkDestroyImage(dev, img, NULL); /* closes our GEM handle */
    AHardwareBuffer_release(ahb);
    printf(g_fail ? "== m217a: FAIL ==\n" : "== m217a: ALL PASS ==\n");
    return g_fail;
}
