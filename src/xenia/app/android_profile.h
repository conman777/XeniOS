/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_APP_ANDROID_PROFILE_H_
#define XENIA_APP_ANDROID_PROFILE_H_

#include <istream>
#include <string>
#include <string_view>

namespace xe::app {

// LauncherActivity copied this asset once, even on devices later used for
// other games. Recognize only the unchanged internal copy. Leave all files on
// disk intact, including external and edited profiles.
inline constexpr std::string_view kPreviousAndroidDefaultProfile =
    R"profile(# Bundled XeniOS Android presentation profile.
# Copied into app storage on first launch; edit storage copy to override.
# Memory budgets come from the native Android defaults (including the
# device-sized KGSL limit); explicit storage-profile values still override them.
render_target_path=performance
render_target_path_vulkan=
mount_cache=false
readback_resolve=fast
readback_memexport=false
readback_memexport_fast=false
vulkan_dynamic_rendering=false
vulkan_sparse_shared_memory=true
tiled_shared_memory=true
framerate_limit=30
async_shader_compilation=true
vulkan_pipeline_creation_threads=1
xma_decoder=old
halo_android_compat_presentable_color_shadow=false
halo_android_compat_skip_depth_to_color_alias=true
halo_android_compat_direct_presentable_resolve=true
halo_android_compat_linear_to_tiled_frontbuffer=true
halo_android_gpu_frame_dumps=false
)profile";

inline bool IsPreviousAndroidDefaultProfile(std::istream& input) {
  std::string_view remaining = kPreviousAndroidDefaultProfile;
  std::string line;
  bool match = true;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    const size_t end = remaining.find('\n');
    if (end == std::string_view::npos || remaining.substr(0, end) != line) {
      match = false;
      break;
    }
    remaining.remove_prefix(end + 1);
  }
  match = match && remaining.empty() && input.eof() && !input.bad();
  input.clear();
  input.seekg(0);
  return match;
}

}  // namespace xe::app

#endif  // XENIA_APP_ANDROID_PROFILE_H_
