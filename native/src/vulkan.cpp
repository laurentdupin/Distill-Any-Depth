#include "vulkan.h"

#include <inferbridge/native_harness_vulkan_implementation.h>

namespace dad {
namespace {

constexpr VulkanContextTraits vulkan_context_traits{
    "DAD_VULKAN_PROFILE",
    true,
#if defined(_WIN32)
    true,
#else
    false,
#endif
};

}  // namespace

#include <inferbridge/vulkan/context/vulkan_implementation.h>

}  // namespace dad
