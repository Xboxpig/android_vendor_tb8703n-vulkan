/*
 * vk_tri_test.c — TB8703N-M216: a5xx 3D pipe sysmem renderpass triangle
 * through the REAL Android loader (SPEC-VULKAN-01 m2xx-3d).
 *
 * The ICD replays two shader binaries that were compiled OFFLINE by the
 * in-tree Mesa ir3 compiler (m215): a passthrough-position VS and a
 * constant-color FS.  One CP_DRAW_INDX_OFFSET TRILIST draw renders the
 * upper-left half of a linear RGBA8 target in BYPASS (sysmem) mode; every
 * returned byte is then CPU-verified against the analytic half-plane:
 *
 *   pixel (x,y) inside  (x+y <  w-1)   -> FS color (1.0, 0.4, 0.125, 1.0)
 *   pixel (x,y) outside (x+y >  w-1)   -> untouched 0x77 poison
 *   |x+y - (w-1)| <= 1                 -> rasterizer edge band, don't care
 *
 * PASS proves on silicon: VFD vertex fetch, SP shader-RAM load + execution
 * of both ir3 binaries, VPC position linkage, GRAS setup/raster, and RB
 * color writeback through the CCU — i.e. the whole minimal 3D pipe.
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

typedef int (*PFN_tu5DrawTri)(VkDevice, uint32_t, uint32_t, uint32_t *);

/* expected FS color as RGBA8 bytes; B is 0.125*255 = 31.875 so accept both
 * round-down and round-to-nearest results from the RB unorm converter */
static int px_is_fs_color(uint32_t px) {
    uint8_t r = px & 0xff, g = (px >> 8) & 0xff, b = (px >> 16) & 0xff,
            a = px >> 24;
    return r == 0xff && g == 0x66 && (b == 0x1f || b == 0x20) && a == 0xff;
}

static uint32_t verify(const uint32_t *px, uint32_t w, uint32_t h,
                       uint32_t *inside_bad, uint32_t *outside_bad) {
    uint32_t bad_in = 0, bad_out = 0;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            int32_t d = (int32_t)(x + y) - (int32_t)(w - 1);
            if (d >= -1 && d <= 1) continue; /* edge band: don't care */
            uint32_t v = px[y * w + x];
            if (d < 0) {
                if (!px_is_fs_color(v)) bad_in++;
            } else {
                if (v != 0x77777777u) bad_out++;
            }
        }
    }
    *inside_bad = bad_in;
    *outside_bad = bad_out;
    return bad_in + bad_out;
}

int main(void) {
    printf("== m216: a5xx 3D sysmem renderpass triangle (ir3 replay) ==\n");

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "m216-tri-test",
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

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("info: device: %s\n", props.deviceName);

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
    VkDevice dev;
    if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) {
        printf("FAIL: vkCreateDevice\n");
        return 1;
    }

    PFN_tu5DrawTri draw_tri =
        (PFN_tu5DrawTri)vkGetDeviceProcAddr(dev, "vkDrawTriTB8703N");
    CHECK(draw_tri != NULL, "vkDrawTriTB8703N resolves through the loader");
    if (!draw_tri) return 1;

    /* ---- 1. 64x64: full byte verification ------------------------------- */
    const uint32_t W = 64, H = 64;
    uint32_t *px = calloc(W * H, 4);
    int rc = draw_tri(dev, W, H, px);
    CHECK(rc == 0, "3D draw submit + fence + CP sentinel (rc=%d)", rc);

    uint32_t bad_in = 0, bad_out = 0;
    uint32_t bad = verify(px, W, H, &bad_in, &bad_out);
    printf("info: corner in(1,1)=0x%08x  out(%u,%u)=0x%08x  edge(31,31)=0x%08x\n",
           px[1 * W + 1], W - 2, H - 2, px[(H - 2) * W + (W - 2)],
           px[31 * W + 31]);
    CHECK(bad_in == 0, "inside half-plane = ir3 FS color (bad=%u)", bad_in);
    CHECK(bad_out == 0, "outside half-plane untouched (bad=%u)", bad_out);
    CHECK(bad == 0, "64x64 triangle fully byte-verified");

    /* ---- 2. 256x256 + repeat loop: stability + timing -------------------- */
    const uint32_t BW = 256, BH = 256;
    uint32_t *bpx = calloc(BW * BH, 4);
    rc = draw_tri(dev, BW, BH, bpx); /* warm up */
    CHECK(rc == 0, "256x256 draw (rc=%d)", rc);
    bad = verify(bpx, BW, BH, &bad_in, &bad_out);
    CHECK(bad == 0, "256x256 triangle byte-verified (in=%u out=%u)", bad_in,
          bad_out);

    const int N = 60;
    int loop_fail = 0;
    double t0 = now_ms();
    for (int i = 0; i < N; i++)
        if (draw_tri(dev, BW, BH, bpx) != 0) loop_fail++;
    double per = (now_ms() - t0) / N;
    bad = verify(bpx, BW, BH, &bad_in, &bad_out);
    CHECK(loop_fail == 0 && bad == 0,
          "%d-draw soak stable (fails=%d, last verify in=%u out=%u)", N,
          loop_fail, bad_in, bad_out);
    printf("info: 256x256 3D draw: %.2f ms/frame (submit+fence+readback)\n",
           per);

    free(px);
    free(bpx);
    printf(g_fail ? "== m216: FAIL ==\n" : "== m216: ALL PASS ==\n");
    return g_fail;
}
