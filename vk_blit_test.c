/*
 * vk_blit_test.c — TB8703N-M208b: a5xx 2D-blitter-backed Vulkan transfer ops
 * through the REAL Android loader.
 *
 *   1. vkCmdClearColorImage 512x512  -> full-surface solid fill, byte-verified
 *   2. vkCmdCopyBufferToImage        -> gradient upload into a sub-rect
 *   3. vkCmdCopyImage + ImageToBuffer-> GPU round trip, byte-verified
 *   4. 1200x1920 (panel-size) clear+copy timing loop -> ms/frame + GB/s
 *
 * All submissions ride vkQueueSubmit + VkFence (MSM_WAIT_FENCE) through
 * libvulkan; every byte that comes back was moved by the a5xx RB 2D engine
 * (CP_BLIT), not the CPU.
 */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <vulkan/vulkan.h>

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

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer cb;

static VkDeviceMemory alloc_bound_image(VkPhysicalDevice pd, uint32_t w,
                                        uint32_t h, VkImage *img) {
    (void)pd;
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_LINEAR,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    };
    if (vkCreateImage(dev, &ici, NULL, img) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, *img, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = 0,
    };
    VkDeviceMemory mem;
    if (vkAllocateMemory(dev, &mai, NULL, &mem) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    vkBindImageMemory(dev, *img, mem, 0);
    return mem;
}

static VkDeviceMemory alloc_bound_buffer(VkDeviceSize size, VkBuffer *buf) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    if (vkCreateBuffer(dev, &bci, NULL, buf) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, *buf, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = 0,
    };
    VkDeviceMemory mem;
    if (vkAllocateMemory(dev, &mai, NULL, &mem) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    vkBindBufferMemory(dev, *buf, mem, 0);
    return mem;
}

/* record with `record`, submit, wait on a fresh fence */
static VkResult submit_and_wait(void (*record)(void *), void *arg) {
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    vkBeginCommandBuffer(cb, &bi);
    record(arg);
    vkEndCommandBuffer(cb);
    VkFence fence;
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(dev, &fci, NULL, &fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VkResult r = vkQueueSubmit(queue, 1, &si, fence);
    if (r == VK_SUCCESS)
        r = vkWaitForFences(dev, 1, &fence, VK_TRUE, 2000000000ull);
    vkDestroyFence(dev, fence, NULL);
    return r;
}

/* ---- recorded workloads -------------------------------------------------- */
struct clear_args {
    VkImage img;
    VkClearColorValue color;
};
static void rec_clear(void *a) {
    struct clear_args *c = a;
    VkImageSubresourceRange range = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .levelCount = 1,
        .layerCount = 1,
    };
    vkCmdClearColorImage(cb, c->img, VK_IMAGE_LAYOUT_GENERAL, &c->color, 1,
                         &range);
}

struct b2i_args {
    VkBuffer buf;
    VkImage img;
    VkBufferImageCopy region;
};
static void rec_b2i(void *a) {
    struct b2i_args *c = a;
    vkCmdCopyBufferToImage(cb, c->buf, c->img, VK_IMAGE_LAYOUT_GENERAL, 1,
                           &c->region);
}

struct i2i_args {
    VkImage src, dst;
    VkImageCopy region;
};
static void rec_i2i(void *a) {
    struct i2i_args *c = a;
    vkCmdCopyImage(cb, c->src, VK_IMAGE_LAYOUT_GENERAL, c->dst,
                   VK_IMAGE_LAYOUT_GENERAL, 1, &c->region);
}

struct i2b_args {
    VkImage img;
    VkBuffer buf;
    VkBufferImageCopy region;
};
static void rec_i2b(void *a) {
    struct i2b_args *c = a;
    vkCmdCopyImageToBuffer(cb, c->img, VK_IMAGE_LAYOUT_GENERAL, c->buf, 1,
                           &c->region);
}

int main(int argc, char **argv) {
    int only_one = (argc > 1 && argv[1][0] == '1');
    printf("== m208b: a5xx 2D blitter through the REAL Android loader ==\n");

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "m208b-blit-test",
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
    };
    if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) {
        printf("FAIL: vkCreateDevice\n");
        return 1;
    }
    vkGetDeviceQueue(dev, 0, 0, &queue);
    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandBufferCount = 1,
    };
    vkAllocateCommandBuffers(dev, &cai, &cb);

    /* ---- 1. full-surface solid clear, 512x512 --------------------------- */
    const uint32_t W = 512, H = 512, PITCH = W * 4; /* 2048 B, 64-aligned */
    VkImage imgA;
    VkDeviceMemory memA = alloc_bound_image(pd, W, H, &imgA);
    struct clear_args ca = {
        .img = imgA,
        .color = {.float32 = {1.0f, 0.4f, 0.129f, 1.0f}}, /* ff 66 21 ff */
    };
    VkResult r = submit_and_wait(rec_clear, &ca);
    CHECK(r == VK_SUCCESS, "clear 512x512 submit+fence (r=%d)", r);

    uint8_t *p = NULL;
    vkMapMemory(dev, memA, 0, VK_WHOLE_SIZE, 0, (void **)&p);
    CHECK(p != NULL, "vkMapMemory image A");
    uint32_t bad = 0;
    const uint8_t expect[4] = {255, 102, 33, 255};
    for (uint32_t y = 0; y < H && p; y++)
        for (uint32_t x = 0; x < W; x++) {
            const uint8_t *px = p + y * PITCH + x * 4;
            if (memcmp(px, expect, 4)) bad++;
        }
    if (bad && p) {
        printf("info: first row bytes: %02x %02x %02x %02x  %02x %02x %02x %02x\n",
               p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        printf("info: mid pixel (256,256): %02x %02x %02x %02x\n",
               p[256 * PITCH + 1024], p[256 * PITCH + 1025],
               p[256 * PITCH + 1026], p[256 * PITCH + 1027]);
    }
    CHECK(bad == 0, "GPU solid fill %ux%u fully verified (mismatches=%u)", W,
          H, bad);

    if (only_one) {
        printf("== m208b(one): done ==\n");
        return g_fail;
    }

    /* ---- 2. gradient upload into sub-rect via CopyBufferToImage --------- */
    const uint32_t GW = 256, GH = 256;
    VkBuffer gradBuf;
    VkDeviceMemory gradMem = alloc_bound_buffer(GW * GH * 4, &gradBuf);
    uint8_t *gp = NULL;
    vkMapMemory(dev, gradMem, 0, VK_WHOLE_SIZE, 0, (void **)&gp);
    for (uint32_t y = 0; y < GH; y++)
        for (uint32_t x = 0; x < GW; x++) {
            uint8_t *px = gp + (y * GW + x) * 4;
            px[0] = (uint8_t)x;
            px[1] = (uint8_t)y;
            px[2] = (uint8_t)(x ^ y);
            px[3] = 0xff;
        }
    struct b2i_args ba = {
        .buf = gradBuf,
        .img = imgA,
        .region = {
            .bufferOffset = 0,
            .bufferRowLength = GW,
            .imageOffset = {128, 128, 0},
            .imageExtent = {GW, GH, 1},
            .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                 .layerCount = 1},
        },
    };
    r = submit_and_wait(rec_b2i, &ba);
    CHECK(r == VK_SUCCESS, "CopyBufferToImage submit+fence (r=%d)", r);
    bad = 0;
    for (uint32_t y = 0; y < H && p; y++)
        for (uint32_t x = 0; x < W; x++) {
            const uint8_t *px = p + y * PITCH + x * 4;
            uint8_t want[4];
            if (x >= 128 && x < 128 + GW && y >= 128 && y < 128 + GH) {
                want[0] = (uint8_t)(x - 128);
                want[1] = (uint8_t)(y - 128);
                want[2] = (uint8_t)((x - 128) ^ (y - 128));
                want[3] = 0xff;
            } else {
                memcpy(want, expect, 4);
            }
            if (memcmp(px, want, 4)) bad++;
        }
    CHECK(bad == 0, "gradient rect + preserved fill verified (mismatches=%u)",
          bad);

    /* ---- 3. GPU round trip: CopyImage + CopyImageToBuffer --------------- */
    VkImage imgB;
    VkDeviceMemory memB = alloc_bound_image(pd, W, H, &imgB);
    struct i2i_args ia = {
        .src = imgA,
        .dst = imgB,
        .region = {
            .extent = {W, H, 1},
            .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                               .layerCount = 1},
            .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                               .layerCount = 1},
        },
    };
    r = submit_and_wait(rec_i2i, &ia);
    CHECK(r == VK_SUCCESS, "CopyImage A->B submit+fence (r=%d)", r);

    VkBuffer rbBuf;
    VkDeviceMemory rbMem = alloc_bound_buffer(W * H * 4, &rbBuf);
    struct i2b_args iba = {
        .img = imgB,
        .buf = rbBuf,
        .region = {
            .bufferRowLength = W,
            .imageExtent = {W, H, 1},
            .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                 .layerCount = 1},
        },
    };
    r = submit_and_wait(rec_i2b, &iba);
    CHECK(r == VK_SUCCESS, "CopyImageToBuffer B->readback (r=%d)", r);
    uint8_t *rp = NULL;
    vkMapMemory(dev, rbMem, 0, VK_WHOLE_SIZE, 0, (void **)&rp);
    bad = 0;
    for (uint32_t y = 0; y < H && rp && p; y++)
        if (memcmp(rp + y * W * 4, p + y * PITCH, W * 4)) bad++;
    CHECK(bad == 0, "GPU round trip A->B->buffer identical (%u bad rows)", bad);

    /* ---- 4. panel-size (1200x1920) timing -------------------------------- */
    const uint32_t PW = 1200, PH = 1920;
    VkImage imgC, imgD;
    VkDeviceMemory memC = alloc_bound_image(pd, PW, PH, &imgC);
    VkDeviceMemory memD = alloc_bound_image(pd, PW, PH, &imgD);
    (void)memC;
    (void)memD;
    struct clear_args pc = {.img = imgC,
                            .color = {.float32 = {0.2f, 0.6f, 1.0f, 1.0f}}};
    submit_and_wait(rec_clear, &pc); /* warm up */
    const int N = 30;
    double t0 = now_ms();
    for (int i = 0; i < N; i++) {
        pc.color.float32[0] = (i & 1) ? 0.8f : 0.2f;
        submit_and_wait(rec_clear, &pc);
    }
    double clear_ms = (now_ms() - t0) / N;

    struct i2i_args pi = {
        .src = imgC,
        .dst = imgD,
        .region = {
            .extent = {PW, PH, 1},
            .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                               .layerCount = 1},
            .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                               .layerCount = 1},
        },
    };
    submit_and_wait(rec_i2i, &pi); /* warm up */
    t0 = now_ms();
    for (int i = 0; i < N; i++) submit_and_wait(rec_i2i, &pi);
    double copy_ms = (now_ms() - t0) / N;

    double mb = PW * PH * 4.0 / 1e6;
    printf("info: 1200x1920 fill:  %.2f ms/frame (%.2f GB/s write)\n",
           clear_ms, mb / clear_ms);
    printf("info: 1200x1920 copy:  %.2f ms/frame (%.2f GB/s r+w)\n", copy_ms,
           2.0 * mb / copy_ms);
    CHECK(clear_ms < 16.6 && copy_ms < 16.6,
          "panel-size 2D ops fit a 60 Hz frame budget (fill %.2f ms, copy "
          "%.2f ms)",
          clear_ms, copy_ms);

    printf(g_fail ? "== m208b: FAIL ==\n" : "== m208b: ALL PASS ==\n");
    return g_fail;
}
