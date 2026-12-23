// sg::gfx on Vulkan (lavapipe): device and queue nodes reference user
// implementations; passes declare accesses and record; barriers are derived.
// Transfer-only, so no shaders: fill A, copy A->B, (new queue scope), fill A
// again, copy A->C. Checks the buffer contents, that synchronization
// validation stays silent, and that it reports hazards when barriers are
// dropped.
#include <sg/gfx/protocol.hpp>

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace gfx = sg::gfx;

namespace vkt {

int validation_errors = 0;
bool drop_barriers = false;

void check(VkResult r, const char *what) {
  if (r != VK_SUCCESS)
    throw std::runtime_error(what); // device problems throw
}

VKAPI_ATTR VkBool32 VKAPI_CALL on_message(
  VkDebugUtilsMessageSeverityFlagBitsEXT severity,
  VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT *d,
  void *) {
  if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
    ++validation_errors;
    std::fprintf(stderr, "validation: %s\n", d->pMessage);
  }
  return VK_FALSE;
}

// How a pass uses a buffer.
struct usage {
  VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
  VkAccessFlags2 access = VK_ACCESS_2_NONE;
  bool operator==(const usage &) const = default;
};

// Two reads always combine into one usage.
std::optional<usage> merge(const usage &a, const usage &b) {
  return usage{a.stage | b.stage, a.access | b.access};
}

using transition = gfx::transition<VkBuffer, usage>;

void barrier(VkCommandBuffer &cmd, std::span<const transition> ts) {
  if (drop_barriers)
    return;
  std::vector<VkBufferMemoryBarrier2> bs;
  for (const transition &t : ts)
    bs.push_back({VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
      t.src.stage, t.src.access, t.dst.stage, t.dst.access,
      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, t.resource, 0,
      VK_WHOLE_SIZE});
  VkDependencyInfo info{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  info.bufferMemoryBarrierCount = std::uint32_t(bs.size());
  info.pBufferMemoryBarriers = bs.data();
  vkCmdPipelineBarrier2(cmd, &info);
}

struct buffer_desc {
  VkDeviceSize size;
};

// The device implementation: the user's code, not the library's.
struct device {
  using resource_type = VkBuffer;
  using usage_type = vkt::usage;
  using command_type = VkCommandBuffer;

  VkInstance instance = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice handle = VK_NULL_HANDLE;
  std::uint32_t family = 0;
  struct allocation {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
  };
  std::vector<allocation> allocations;

  device() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    const char *layers[] = {"VK_LAYER_KHRONOS_validation"};
    const char *extensions[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
    VkValidationFeatureEnableEXT enables[] = {
      VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};
    VkValidationFeaturesEXT features{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    features.enabledValidationFeatureCount = 1;
    features.pEnabledValidationFeatures = enables;
    VkDebugUtilsMessengerCreateInfoEXT dbg{
      VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    dbg.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
      VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    dbg.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
    dbg.pfnUserCallback = on_message;
    features.pNext = &dbg;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pNext = &features;
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = 1;
    ici.ppEnabledLayerNames = layers;
    ici.enabledExtensionCount = 1;
    ici.ppEnabledExtensionNames = extensions;
    check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");
    auto create_messenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
      vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
    check(create_messenger(instance, &dbg, nullptr, &messenger),
      "vkCreateDebugUtilsMessengerEXT");

    std::uint32_t n = 1;
    VkResult r = vkEnumeratePhysicalDevices(instance, &n, &physical);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || n == 0)
      throw std::runtime_error("no Vulkan device");

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family; // lavapipe: family 0 does everything
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan13Features v13{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.synchronization2 = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &v13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    check(vkCreateDevice(physical, &dci, nullptr, &handle), "vkCreateDevice");
  }
  ~device() {
    for (auto &a : allocations) {
      vkDestroyBuffer(handle, a.buffer, nullptr);
      vkFreeMemory(handle, a.memory, nullptr);
    }
    vkDestroyDevice(handle, nullptr);
    auto destroy_messenger =
      reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
    destroy_messenger(instance, messenger, nullptr);
    vkDestroyInstance(instance, nullptr);
  }
  device(const device &) = delete;

  // Host-visible, so the test can read results back.
  VkBuffer create(const buffer_desc &desc) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = desc.size;
    bci.usage =
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer;
    check(vkCreateBuffer(handle, &bci, nullptr, &buffer), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(handle, buffer, &req);
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(physical, &props);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::uint32_t type = 0;
    while (type < props.memoryTypeCount &&
      !((req.memoryTypeBits & (1u << type)) &&
        (props.memoryTypes[type].propertyFlags & want) == want))
      ++type;
    if (type == props.memoryTypeCount)
      throw std::runtime_error("no host-visible memory");
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    VkDeviceMemory memory;
    check(vkAllocateMemory(handle, &mai, nullptr, &memory), "vkAllocateMemory");
    check(vkBindBufferMemory(handle, buffer, memory, 0), "vkBindBufferMemory");
    void *mapped;
    check(vkMapMemory(handle, memory, 0, VK_WHOLE_SIZE, 0, &mapped),
      "vkMapMemory");
    allocations.push_back({buffer, memory, mapped});
    return buffer;
  }
  const std::uint32_t *contents(VkBuffer b) const {
    for (auto &a : allocations)
      if (a.buffer == b)
        return static_cast<const std::uint32_t *>(a.mapped);
    return nullptr;
  }
};

// The queue implementation: begin/submit as members.
struct queue {
  device &dev;
  VkQueue handle = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  int submits = 0;

  explicit queue(device &d) : dev(d) {
    vkGetDeviceQueue(dev.handle, dev.family, 0, &handle);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = dev.family;
    check(vkCreateCommandPool(dev.handle, &pci, nullptr, &pool),
      "vkCreateCommandPool");
  }
  ~queue() { vkDestroyCommandPool(dev.handle, pool, nullptr); }
  queue(const queue &) = delete;

  VkCommandBuffer begin() {
    VkCommandBufferAllocateInfo ai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(dev.handle, &ai, &cmd),
      "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    return cmd;
  }
  void submit(VkCommandBuffer &cmd) {
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkCommandBufferSubmitInfo cbi{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    check(vkQueueSubmit2(handle, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit2");
    ++submits;
    // Simplest correct scheme for a test: no command buffer is reused while
    // in flight. A real queue would use fences from a sync pool.
    check(vkQueueWaitIdle(handle), "vkQueueWaitIdle");
    vkFreeCommandBuffers(dev.handle, pool, 1, &cmd);
  }
};

} // namespace vkt

// Resource tags.
struct buf_a {};
struct buf_b {};
struct buf_c {};

constexpr VkDeviceSize buffer_size = 256;
using access = gfx::access<VkBuffer, vkt::usage>;
// Buffers are bound after the device node: passes ask that level, as seen
// from their node N.
constexpr auto on_device = sg::at_level<gfx::device_t>;
template <std::size_t N, typename G, typename Tag>
decltype(auto) at(const G &self, Tag tag) {
  return self.template query<N>(on_device, tag);
}
constexpr vkt::usage transfer_read{
  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
constexpr vkt::usage transfer_write{
  VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
  VK_ACCESS_2_TRANSFER_WRITE_BIT};

// fill<To>{value}: writes value over buffer To.
template <typename To> struct fill {
  std::uint32_t value;
  template <typename T> struct apply : sg::node::apply<T, apply<T>> {
    using base = sg::node::apply<T, apply<T>>;
    std::uint32_t value;
    template <typename... A>
    apply(fill f, A &&...rest)
        : base{std::forward<A>(rest)...}, value(f.value) {}

    template <typename G>
    std::array<access, 1> accesses(
      typename base::address, const G &self) const {
      return {{{at<base::node_index>(self, To{}), transfer_write,
        gfx::access_mode::write}}};
    }
    template <typename G>
    void record(typename base::address, VkCommandBuffer &cmd,
      const G &self) const {
      vkCmdFillBuffer(
        cmd, at<base::node_index>(self, To{}), 0, VK_WHOLE_SIZE, value);
    }
  };
};

// copy<From, To>: copies buffer From into buffer To.
template <typename From, typename To> struct copy {
  template <typename T> struct apply : sg::node::apply<T, apply<T>> {
    using base = sg::node::apply<T, apply<T>>;
    template <typename... A>
    apply(copy, A &&...rest) : base{std::forward<A>(rest)...} {}

    template <typename G>
    std::array<access, 2> accesses(
      typename base::address, const G &self) const {
      constexpr std::size_t n = base::node_index;
      return {{
        {at<n>(self, From{}), transfer_read, gfx::access_mode::read},
        {at<n>(self, To{}), transfer_write, gfx::access_mode::write}}};
    }
    template <typename G>
    void record(typename base::address, VkCommandBuffer &cmd,
      const G &self) const {
      constexpr std::size_t n = base::node_index;
      VkBufferCopy region{0, 0, buffer_size};
      vkCmdCopyBuffer(cmd, at<n>(self, From{}), at<n>(self, To{}), 1, &region);
    }
  };
};

static bool all_equal(const std::uint32_t *p, std::uint32_t v) {
  for (VkDeviceSize i = 0; i < buffer_size / 4; ++i)
    if (p[i] != v)
      return false;
  return true;
}

int main() {
  try {
    vkt::device dev;
    vkt::queue q{dev};
    const VkBuffer a = gfx::create(dev, vkt::buffer_desc{buffer_size});
    const VkBuffer b = gfx::create(dev, vkt::buffer_desc{buffer_size});
    const VkBuffer c = gfx::create(dev, vkt::buffer_desc{buffer_size});

    using sg::connection;
    sg::dag g{
      gfx::device(dev), gfx::bind<buf_a>(a), gfx::bind<buf_b>(b),
      gfx::bind<buf_c>(c),                              // 0: device level
      gfx::queue(q), connection.upper_to<0>(),          // 1: queue level
      fill<buf_a>{0x11111111u}, connection.upper_to<1>(), // 2
      copy<buf_a, buf_b>{}, connection.upper_to<2>(),   // 3: RAW on a
      gfx::queue(q), connection.upper_to<3>(),          // 4: second queue
      fill<buf_a>{0x22222222u}, connection.upper_to<4>(), // 5: WAR on a
      copy<buf_a, buf_c>{}, connection.upper_to<5>()};  // 6: RAW on a

    gfx::execute(g);
    const bool ok_b = all_equal(dev.contents(b), 0x11111111u);
    const bool ok_c = all_equal(dev.contents(c), 0x22222222u);
    std::printf("submits=%d b=%s c=%s validation_errors=%d\n", q.submits,
      ok_b ? "ok" : "BAD", ok_c ? "ok" : "BAD", vkt::validation_errors);
    if (!ok_b || !ok_c || q.submits != 2 || vkt::validation_errors != 0)
      return 1;

    // Without the derived barriers, synchronization validation must object.
    vkt::validation_errors = 0;
    vkt::drop_barriers = true;
    gfx::execute(g);
    std::printf("dropped barriers: validation_errors=%d\n",
      vkt::validation_errors);
    if (vkt::validation_errors == 0)
      return 1;
    std::printf("ok\n");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
