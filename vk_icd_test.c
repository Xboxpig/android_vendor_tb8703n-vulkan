/*
 * vk_icd_test.c — TB8703N-M207 on-device harness for the custom a5xx ICD.
 *
 * Replicates the exact contract frameworks/native/vulkan/libvulkan uses to
 * load a vendor Vulkan HAL (dlopen -> dlsym("HMI") -> check module id ==
 * "vulkan" -> methods->open(HWVULKAN_DEVICE_0) -> hwvulkan_device_t ->
 * CreateInstance -> GetInstanceProcAddr), then walks the required proc table.
 * Running this proves the ICD loads and works under the real HAL ABI WITHOUT
 * touching SurfaceFlinger / the M206 device-clean path (zero regression risk).
 *
 * Exit code 0 only if the requested milestone level fully passes.
 *   argv[1] = a | b | c   (default c: full ICD load + physdev + submit)
 */

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <hardware/hardware.h>
#include <hardware/hwvulkan.h>
#include <vulkan/vulkan.h>

#define ICD_PATH_DEFAULT "/data/local/tmp/vulkan.tb8703n.so"

static int fail(const char *msg) {
    fprintf(stderr, "M207 FAIL: %s\n", msg);
    return 1;
}

int main(int argc, char **argv) {
    char level = (argc > 1 && argv[1][0]) ? argv[1][0] : 'c';
    const char *path = (argc > 2) ? argv[2] : ICD_PATH_DEFAULT;

    printf("== TB8703N-M207 a5xx Vulkan ICD harness (level %c) ==\n", level);

    /* --- m207a step 1: dlopen + HMI symbol + module id check (loader) --- */
    void *so = dlopen(path, RTLD_LOCAL | RTLD_NOW);
    if (!so) return fail(dlerror());
    hwvulkan_module_t *hmi = (hwvulkan_module_t *)dlsym(so, HAL_MODULE_INFO_SYM_AS_STR);
    if (!hmi) return fail("no HMI symbol");
    if (strcmp(hmi->common.id, HWVULKAN_HARDWARE_MODULE_ID) != 0)
        return fail("module id != 'vulkan'");
    printf("m207a: HMI found, id='%s' name='%s'\n", hmi->common.id,
           hmi->common.name);

    /* --- m207a step 2: HAL open -> hwvulkan_device_t --- */
    hw_device_t *hwdev = NULL;
    if (hmi->common.methods->open(&hmi->common, HWVULKAN_DEVICE_0, &hwdev) != 0 ||
        !hwdev)
        return fail("hwvulkan open() failed");
    hwvulkan_device_t *vk = (hwvulkan_device_t *)hwdev;

    /* --- m207a step 3: vkCreateInstance --- */
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .pApplicationName = "m207-harness",
                             .apiVersion = VK_MAKE_VERSION(1, 1, 0)};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                .pApplicationInfo = &app};
    VkInstance inst = VK_NULL_HANDLE;
    if (vk->CreateInstance(&ici, NULL, &inst) != VK_SUCCESS)
        return fail("vkCreateInstance");
    printf("m207a: PASS — ICD loaded and vkCreateInstance succeeded\n");
    if (level == 'a') return 0;

    PFN_vkGetInstanceProcAddr gipa = vk->GetInstanceProcAddr;
#define GIPA(n) ((PFN_##n)gipa(inst, #n))

    /* --- m207b: enumerate physical devices + properties (FD506) --- */
    PFN_vkEnumeratePhysicalDevices EnumPD = GIPA(vkEnumeratePhysicalDevices);
    PFN_vkGetPhysicalDeviceProperties GetProps =
        GIPA(vkGetPhysicalDeviceProperties);
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetQFP =
        GIPA(vkGetPhysicalDeviceQueueFamilyProperties);
    if (!EnumPD || !GetProps) return fail("required instance procs missing");

    uint32_t n = 0;
    if (EnumPD(inst, &n, NULL) != VK_SUCCESS || n < 1)
        return fail("EnumeratePhysicalDevices count");
    VkPhysicalDevice pds[4];
    if (n > 4) n = 4;
    if (EnumPD(inst, &n, pds) != VK_SUCCESS) return fail("EnumeratePhysicalDevices");
    VkPhysicalDeviceProperties pp;
    GetProps(pds[0], &pp);
    printf("m207b: physdev[0] '%s' vendorID=0x%04x deviceID=0x%08x type=%d\n",
           pp.deviceName, pp.vendorID, pp.deviceID, pp.deviceType);
    if (pp.vendorID != 0x5143) return fail("vendorID != Qualcomm");
    uint32_t qn = 0;
    if (GetQFP) {
        GetQFP(pds[0], &qn, NULL);
        printf("m207b: queue families=%u\n", qn);
    }
    printf("m207b: PASS — FD506 physical device enumerated\n");
    if (level == 'b') return 0;

    /* --- m207c: device + queue + command buffer submit --- */
    PFN_vkCreateDevice CreateDevice = GIPA(vkCreateDevice);
    PFN_vkGetDeviceProcAddr gdpa = GIPA(vkGetDeviceProcAddr);
    if (!CreateDevice || !gdpa) return fail("CreateDevice/GetDeviceProcAddr");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType =
                                       VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                   .queueFamilyIndex = 0,
                                   .queueCount = 1,
                                   .pQueuePriorities = &prio};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                              .queueCreateInfoCount = 1,
                              .pQueueCreateInfos = &qci};
    VkDevice dev = VK_NULL_HANDLE;
    if (CreateDevice(pds[0], &dci, NULL, &dev) != VK_SUCCESS)
        return fail("vkCreateDevice");

#define GDPA(n) ((PFN_##n)gdpa(dev, #n))
    PFN_vkGetDeviceQueue GetQueue = GDPA(vkGetDeviceQueue);
    PFN_vkAllocateCommandBuffers AllocCB = GDPA(vkAllocateCommandBuffers);
    PFN_vkBeginCommandBuffer BeginCB = GDPA(vkBeginCommandBuffer);
    PFN_vkEndCommandBuffer EndCB = GDPA(vkEndCommandBuffer);
    PFN_vkQueueSubmit Submit = GDPA(vkQueueSubmit);
    typedef void (*PFN_wr)(VkCommandBuffer, uint32_t);
    typedef int (*PFN_rd)(VkCommandBuffer, uint32_t *);
    PFN_wr WriteSentinel = (PFN_wr)gdpa(dev, "vkCmdWriteSentinelTB8703N");
    PFN_rd WaitRead = (PFN_rd)gdpa(dev, "vkWaitReadSentinelTB8703N");
    if (!GetQueue || !AllocCB || !BeginCB || !EndCB || !Submit || !WriteSentinel ||
        !WaitRead)
        return fail("required device procs missing");

    VkQueue q = VK_NULL_HANDLE;
    GetQueue(dev, 0, 0, &q);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandBufferCount = 1,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (AllocCB(dev, &cbai, &cb) != VK_SUCCESS) return fail("AllocateCommandBuffers");

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (BeginCB(cb, &bi) != VK_SUCCESS) return fail("BeginCommandBuffer");
    const uint32_t sentinel = 0x5010506a; /* recognizable a5xx/A506 tag */
    WriteSentinel(cb, sentinel);
    if (EndCB(cb) != VK_SUCCESS) return fail("EndCommandBuffer");

    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                       .commandBufferCount = 1,
                       .pCommandBuffers = &cb};
    if (Submit(q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return fail("vkQueueSubmit (GEM_SUBMIT rejected)");

    uint32_t got = 0;
    if (WaitRead(cb, &got) != 0) return fail("fence wait / readback");
    printf("m207c: submitted CP_MEM_WRITE, GPU wrote 0x%08x (expected 0x%08x)\n",
           got, sentinel);
    if (got != sentinel) return fail("sentinel mismatch — CP did not execute");
    printf("m207c: PASS — queue+cmdbuf submit executed on the a5xx CP\n");
    if (level == 'c') return 0;

    /* --- m207d (partial): GPU-fill a SCANOUT-flagged gralloc-style buffer --- */
    typedef int (*PFN_fill)(VkDevice, uint32_t, uint32_t, uint32_t, uint32_t *);
    PFN_fill FillScanout = (PFN_fill)gdpa(dev, "vkFillScanoutTB8703N");
    if (!FillScanout) return fail("vkFillScanoutTB8703N missing");
    uint32_t w = 16, h = 16, color = 0xff2266cc, bad = 0xffffffff;
    if (FillScanout(dev, w, h, color, &bad) != 0)
        return fail("FillScanout submit/fence");
    printf("m207d: filled %ux%u SCANOUT buffer color=0x%08x, mismatches=%u\n", w,
           h, color, bad);
    if (bad != 0) return fail("scanout buffer not fully GPU-filled");
    printf("m207d: PASS(partial) — a5xx CP wrote verified pixels into a "
           "scanout-capable buffer (full-surface blit + loader/gralloc bind "
           "remain OPEN)\n");
    return 0;
}
