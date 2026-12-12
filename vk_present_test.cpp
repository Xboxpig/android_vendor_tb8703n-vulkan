/*
 * vk_present_test.cpp — TB8703N-M218: loader swapchain present onto a REAL
 * SurfaceFlinger surface (SPEC-VULKAN-01 m2xx-wsi, present half).
 *
 * Creates a 512x512 layer through SurfaceComposerClient (the same
 * BufferQueue front door every app window uses), wraps it in
 * VkSurfaceKHR via the real loader (vkCreateAndroidSurfaceKHR), builds a
 * VkSwapchainKHR (the loader's swapchain calls our ICD's
 * VK_ANDROID_native_buffer entry points: GetSwapchainGrallocUsageANDROID,
 * vkCreateImage+VkNativeBufferANDROID import, AcquireImageANDROID,
 * QueueSignalReleaseImageANDROID), and presents 120 triangle frames.
 * SurfaceFlinger composites the layer (M202/M206 device path) — photon
 * evidence = screencap taken during the post-loop hold.
 *
 * Prints per-frame present intervals (min/p50/avg/p90/max) — the direct
 * measure of the Vulkan present path against the 16.6 ms budget.
 */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <vector>

#include <binder/ProcessState.h>
#include <gui/Surface.h>
#include <gui/SurfaceComposerClient.h>
#include <gui/SurfaceControl.h>
#include <ui/PixelFormat.h>
#include <utils/String8.h>

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>

using namespace android;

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

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

int main(void) {
    printf("== m218: loader swapchain present to SurfaceFlinger ==\n");
    const uint32_t W = 512, H = 512;

    ProcessState::self()->startThreadPool();
    sp<SurfaceComposerClient> client = sp<SurfaceComposerClient>::make();
    CHECK(client->initCheck() == NO_ERROR, "SurfaceComposerClient init");

    sp<SurfaceControl> sc = client->createSurface(
            String8("tb8703n-vk-present"), W, H, PIXEL_FORMAT_RGBA_8888, 0);
    CHECK(sc != nullptr && sc->isValid(), "createSurface 512x512 RGBA8");
    SurfaceComposerClient::Transaction{}
            .setLayer(sc, 0x7FFFFFFF)
            .setPosition(sc, 344, 704)
            .show(sc)
            .apply();

    sp<Surface> surf = sc->getSurface();
    CHECK(surf != nullptr, "SurfaceControl::getSurface (BufferQueue window)");
    ANativeWindow *win = surf.get();

    /* ---- Vulkan through the REAL loader ---------------------------------- */
    VkApplicationInfo app = {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "tb8703n_vk_present_test",
            .apiVersion = VK_API_VERSION_1_1,
    };
    const char *iexts[] = {VK_KHR_SURFACE_EXTENSION_NAME,
                           VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici = {
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &app,
            .enabledExtensionCount = 2,
            .ppEnabledExtensionNames = iexts,
    };
    VkInstance inst;
    VkResult vr = vkCreateInstance(&ici, nullptr, &inst);
    CHECK(vr == VK_SUCCESS, "vkCreateInstance +android_surface (vr=%d)", vr);
    if (vr != VK_SUCCESS) return 1;

    uint32_t np = 1;
    VkPhysicalDevice pd;
    vkEnumeratePhysicalDevices(inst, &np, &pd);
    CHECK(np == 1, "physical device enumerated");

    VkAndroidSurfaceCreateInfoKHR asci = {
            .sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR,
            .window = win,
    };
    VkSurfaceKHR vksurf;
    vr = vkCreateAndroidSurfaceKHR(inst, &asci, nullptr, &vksurf);
    CHECK(vr == VK_SUCCESS, "vkCreateAndroidSurfaceKHR (vr=%d)", vr);

    VkBool32 sup = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(pd, 0, vksurf, &sup);
    CHECK(sup == VK_TRUE, "queue family 0 supports present");

    VkSurfaceCapabilitiesKHR caps;
    vr = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, vksurf, &caps);
    CHECK(vr == VK_SUCCESS, "surface caps (minImages=%u cur=%ux%u)",
          caps.minImageCount, caps.currentExtent.width,
          caps.currentExtent.height);

    uint32_t nfmt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd, vksurf, &nfmt, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(nfmt);
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd, vksurf, &nfmt, fmts.data());
    int have_rgba8 = 0;
    for (uint32_t i = 0; i < nfmt; i++)
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM) have_rgba8 = 1;
    CHECK(have_rgba8, "RGBA8 in %u surface formats", nfmt);

    const char *dexts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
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
            .ppEnabledExtensionNames = dexts,
    };
    VkDevice dev;
    vr = vkCreateDevice(pd, &dci, nullptr, &dev);
    CHECK(vr == VK_SUCCESS, "vkCreateDevice +swapchain (vr=%d)", vr);
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkSwapchainCreateInfoKHR sci = {
            .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            .surface = vksurf,
            .minImageCount = caps.minImageCount,
            .imageFormat = VK_FORMAT_R8G8B8A8_UNORM,
            .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            .imageExtent = {W, H},
            .imageArrayLayers = 1,
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            .compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
            .presentMode = VK_PRESENT_MODE_FIFO_KHR,
            .clipped = VK_TRUE,
    };
    VkSwapchainKHR swap;
    vr = vkCreateSwapchainKHR(dev, &sci, nullptr, &swap);
    CHECK(vr == VK_SUCCESS, "vkCreateSwapchainKHR (vr=%d)", vr);
    if (vr != VK_SUCCESS) return 1;

    uint32_t nimg = 0;
    vkGetSwapchainImagesKHR(dev, swap, &nimg, nullptr);
    std::vector<VkImage> imgs(nimg);
    vkGetSwapchainImagesKHR(dev, swap, &nimg, imgs.data());
    CHECK(nimg >= 2, "swapchain images (n=%u, gralloc-imported)", nimg);

    /* renderpass/view/framebuffer per image (ICD thin objects) */
    VkAttachmentDescription att = {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    };
    VkAttachmentReference aref = {
            .attachment = 0,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &aref,
    };
    VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &att,
            .subpassCount = 1,
            .pSubpasses = &sub,
    };
    VkRenderPass rp;
    vkCreateRenderPass(dev, &rpci, nullptr, &rp);

    std::vector<VkImageView> views(nimg);
    std::vector<VkFramebuffer> fbs(nimg);
    for (uint32_t i = 0; i < nimg; i++) {
        VkImageViewCreateInfo ivci = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = imgs[i],
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = VK_FORMAT_R8G8B8A8_UNORM,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        vr = vkCreateImageView(dev, &ivci, nullptr, &views[i]);
        if (vr != VK_SUCCESS) g_fail = 1;
        VkFramebufferCreateInfo fbci = {
                .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                .renderPass = rp,
                .attachmentCount = 1,
                .pAttachments = &views[i],
                .width = W,
                .height = H,
                .layers = 1,
        };
        vr = vkCreateFramebuffer(dev, &fbci, nullptr, &fbs[i]);
        if (vr != VK_SUCCESS) g_fail = 1;
    }
    CHECK(!g_fail, "views+framebuffers for %u swapchain images", nimg);

    VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandBufferCount = 1,
    };
    VkCommandBuffer cb;
    vkAllocateCommandBuffers(dev, &cbai, &cb);
    VkSemaphoreCreateInfo semci = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    };
    VkSemaphore acq_sem, ren_sem;
    vkCreateSemaphore(dev, &semci, nullptr, &acq_sem);
    vkCreateSemaphore(dev, &semci, nullptr, &ren_sem);

    /* ---- 120-frame present loop with interval stats ----------------------- */
    const int FRAMES = 120;
    std::vector<double> ivals;
    ivals.reserve(FRAMES);
    uint64_t tprev = 0;
    int acq_fail = 0, sub_fail = 0, pres_fail = 0;
    for (int f = 0; f < FRAMES && !g_fail; f++) {
        uint32_t idx = 0;
        vr = vkAcquireNextImageKHR(dev, swap, 1000000000ull, acq_sem,
                                   VK_NULL_HANDLE, &idx);
        if (vr != VK_SUCCESS) {
            acq_fail++;
            break;
        }
        VkCommandBufferBeginInfo cbbi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        };
        vkBeginCommandBuffer(cb, &cbbi);
        VkClearValue clear = {.color = {.float32 = {0.0f, 0.5f, 0.0f, 1.0f}}};
        VkRenderPassBeginInfo rpbi = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = rp,
                .framebuffer = fbs[idx],
                .renderArea = {{0, 0}, {W, H}},
                .clearValueCount = 1,
                .pClearValues = &clear,
        };
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        vkEndCommandBuffer(cb);

        VkPipelineStageFlags wait_stage =
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &acq_sem,
                .pWaitDstStageMask = &wait_stage,
                .commandBufferCount = 1,
                .pCommandBuffers = &cb,
                .signalSemaphoreCount = 1,
                .pSignalSemaphores = &ren_sem,
        };
        if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
            sub_fail++;

        VkPresentInfoKHR pi = {
                .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &ren_sem,
                .swapchainCount = 1,
                .pSwapchains = &swap,
                .pImageIndices = &idx,
        };
        if (vkQueuePresentKHR(queue, &pi) != VK_SUCCESS) pres_fail++;
        uint64_t t = now_ns();
        if (tprev) ivals.push_back((double)(t - tprev) / 1e6);
        tprev = t;
    }
    CHECK(acq_fail == 0 && sub_fail == 0 && pres_fail == 0,
          "%d-frame present loop (acq_fail=%d sub_fail=%d pres_fail=%d)",
          FRAMES, acq_fail, sub_fail, pres_fail);

    if (!ivals.empty()) {
        std::vector<double> s = ivals;
        std::sort(s.begin(), s.end());
        double sum = 0;
        for (double v : s) sum += v;
        printf("info: present interval ms min=%.2f p50=%.2f avg=%.2f "
               "p90=%.2f max=%.2f (n=%zu)\n",
               s.front(), s[s.size() / 2], sum / s.size(),
               s[(size_t)(s.size() * 0.9)], s.back(), s.size());
        CHECK(s[s.size() / 2] < 20.0, "p50 present interval < 20 ms (FIFO)");
    }

    /* hold the last frame on screen for external screencap evidence */
    printf("info: holding layer for screencap...\n");
    fflush(stdout);
    sleep(6);

    vkDeviceWaitIdle(dev);
    printf(g_fail ? "== m218: FAIL ==\n" : "== m218: ALL PASS ==\n");
    return g_fail;
}
