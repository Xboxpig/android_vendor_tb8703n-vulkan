/*
 * vk_loader_test.c — TB8703N-M208a: drive the custom a5xx ICD through the
 * REAL Android Vulkan loader (libvulkan.so), not the m207 dlopen harness.
 *
 * The binary links against the framework loader; every call below goes
 * through frameworks/native/vulkan/libvulkan (driver.cpp + api_gen.cpp),
 * which means:
 *   - the loader found + dlopen'ed the ICD by property lookup
 *     (ro.hardware.vulkan=disabled fails -> ro.board.platform=msm8953 ->
 *     vulkan.msm8953.so),
 *   - hwvulkan open + vkCreateInstance succeeded under the loader,
 *   - the FULL core-1.0 dispatch table (api_gen InitDispatchTable, ~121
 *     required device procs) resolved non-NULL at vkCreateDevice,
 *   - vkQueueSubmit is the loader-dispatched path into MSM_GEM_SUBMIT.
 *
 * PASS criteria printed at the end; exit 0 only if all pass.
 */

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include <vulkan/vulkan.h>

typedef void (*PFN_tu5CmdWriteSentinel)(VkCommandBuffer, uint32_t);
typedef int (*PFN_tu5WaitReadSentinel)(VkCommandBuffer, uint32_t *);
typedef int (*PFN_tu5FillScanout)(VkDevice, uint32_t, uint32_t, uint32_t,
                                  uint32_t *);

static int g_fail = 0;
#define CHECK(cond, ...)                                   \
    do {                                                   \
        if (cond) {                                        \
            printf("PASS: " __VA_ARGS__);                  \
            printf("\n");                                  \
        } else {                                           \
            printf("FAIL: " __VA_ARGS__);                  \
            printf("\n");                                  \
            g_fail = 1;                                    \
        }                                                  \
    } while (0)

int main(void) {
    printf("== m208a: custom a5xx ICD through the REAL Android loader ==\n");

    /* 1. Loader-level instance extension enumeration (loader adds
     *    VK_KHR_surface & friends on its own). */
    uint32_t iext = 0;
    VkResult r = vkEnumerateInstanceExtensionProperties(NULL, &iext, NULL);
    printf("info: loader instance extensions: %u (r=%d)\n", iext, r);

    /* 2. Instance through the loader — fails VK_ERROR_INCOMPATIBLE_DRIVER
     *    if no driver was found/loadable. */
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "m208a-loader-test",
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    r = vkCreateInstance(&ici, NULL, &inst);
    CHECK(r == VK_SUCCESS, "vkCreateInstance via libvulkan (r=%d)", r);
    if (r != VK_SUCCESS) return 1;

    /* 3. Enumerate the physical device. */
    uint32_t n = 0;
    r = vkEnumeratePhysicalDevices(inst, &n, NULL);
    CHECK(r == VK_SUCCESS && n == 1, "vkEnumeratePhysicalDevices -> %u", n);
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    n = 1;
    vkEnumeratePhysicalDevices(inst, &n, &pd);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("info: device '%s' vendor=0x%04x device=0x%08x api=%u.%u.%u\n",
           props.deviceName, props.vendorID, props.deviceID,
           VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion),
           VK_VERSION_PATCH(props.apiVersion));
    CHECK(props.vendorID == 0x5143 && strstr(props.deviceName, "FD506"),
          "physical device is the A506 (vendor 0x5143, name has FD506)");

    uint32_t qfn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfn, NULL);
    VkQueueFamilyProperties qf;
    qfn = 1;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfn, &qf);
    CHECK(qfn == 1 && (qf.queueFlags & VK_QUEUE_GRAPHICS_BIT),
          "queue family 0 has GRAPHICS (flags=0x%x)", qf.queueFlags);

    /* 4. Device creation — this is where the loader initializes the full
     *    core-1.0 api dispatch (all ~121 required procs must resolve). */
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = VK_NULL_HANDLE;
    r = vkCreateDevice(pd, &dci, NULL, &dev);
    CHECK(r == VK_SUCCESS, "vkCreateDevice (full api dispatch init) r=%d", r);
    if (r != VK_SUCCESS) return 1;

    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &q);
    CHECK(q != VK_NULL_HANDLE, "vkGetDeviceQueue");

    /* 5. Command buffer + real GPU submit through the loader dispatch. */
    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    r = vkAllocateCommandBuffers(dev, &cai, &cb);
    CHECK(r == VK_SUCCESS && cb, "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    r = vkBeginCommandBuffer(cb, &bi);
    CHECK(r == VK_SUCCESS, "vkBeginCommandBuffer");

    PFN_tu5CmdWriteSentinel wr =
        (PFN_tu5CmdWriteSentinel)vkGetDeviceProcAddr(
            dev, "vkCmdWriteSentinelTB8703N");
    PFN_tu5WaitReadSentinel rd =
        (PFN_tu5WaitReadSentinel)vkGetDeviceProcAddr(
            dev, "vkWaitReadSentinelTB8703N");
    PFN_tu5FillScanout fill =
        (PFN_tu5FillScanout)vkGetDeviceProcAddr(dev, "vkFillScanoutTB8703N");
    CHECK(wr && rd && fill,
          "vendor procs resolve through loader vkGetDeviceProcAddr");

    const uint32_t sentinel = 0x52080a0a;
    if (wr && rd) {
        wr(cb, sentinel);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
        };
        r = vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        CHECK(r == VK_SUCCESS, "vkQueueSubmit (loader-dispatched) r=%d", r);
        uint32_t got = 0;
        int rc = rd(cb, &got);
        CHECK(rc == 0 && got == sentinel,
              "GPU executed CP_MEM_WRITE via loader path (got=0x%08x)", got);
    }

    /* 6. Scanout-capable fill (16x16) through the loader-resolved proc. */
    if (fill) {
        uint32_t bad = 0xffffffff;
        int rc = fill(dev, 16, 16, 0xff2266cc, &bad);
        CHECK(rc == 0 && bad == 0, "FillScanout 16x16 mismatches=%u rc=%d",
              bad, rc);
    }

    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    printf(g_fail ? "== m208a: FAIL ==\n" : "== m208a: ALL PASS ==\n");
    return g_fail;
}
