/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <chrono>
#include <fstream>
#include <sstream>

#include "third_party/catch/include/catch.hpp"
#include "xenia/app/android_profile.h"
#include "xenia/base/cvar.h"
#include "xenia/gpu/vulkan/android_halo_experiment.h"

namespace xe::test {

TEST_CASE("Only the unedited old bundled profile is superseded on Android",
          "[android_launch]") {
  const std::string previous(app::kPreviousAndroidDefaultProfile);
  auto is_stock = [](const std::string& text) {
    std::istringstream stream(text);
    bool stock = app::IsPreviousAndroidDefaultProfile(stream);
    CHECK(stream.good());
    CHECK(stream.tellg() == 0);
    return stock;
  };
  REQUIRE(is_stock(previous));
  std::string crlf;
  for (char c : previous) {
    if (c == '\n') crlf.push_back('\r');
    crlf.push_back(c);
  }
  CHECK(is_stock(crlf));
  CHECK_FALSE(is_stock(""));
  CHECK_FALSE(is_stock(previous.substr(0, previous.size() / 2)));
  CHECK_FALSE(is_stock(previous + "readback_memexport=false\n"));
  CHECK_FALSE(is_stock("framerate_limit=30\nreadback_memexport=false\n"));
  auto changed = previous;
  changed.replace(changed.find("limit=30"), 8, "limit=60");
  CHECK_FALSE(is_stock(changed));
}

TEST_CASE("New Android launch drops game and profile values only",
          "[android_launch]") {
  uint64_t live = 60;
  cvar::ConfigVar<uint64_t> option("limit", &live, "", "", "GPU", false, false);
  cvar::IConfigVar& var = option;
  option.SetConfigValue(50);
  option.SetGameConfigValue(30);
  CHECK(live == 30);
  CHECK_FALSE(option.has_command_line_value());
  option.SetCommandLineValue(0);
  CHECK(option.has_command_line_value());
  CHECK(live == 0);
  var.ClearLaunchOverrides();
  CHECK_FALSE(option.has_command_line_value());
  CHECK(live == 50);
  option.SetGameConfigValue(24);
  var.ClearLaunchOverrides();
  CHECK(live == 50);
  CHECK(option.GetTypedConfigValue() == 50);
}

TEST_CASE("Reach experiments stay with Reach across launches",
          "[android_launch]") {
  using namespace gpu::vulkan;
  const auto path =
      std::filesystem::temp_directory_path() /
      ("xenios-launch-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       ".txt");
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  } cleanup{path};
  REQUIRE(std::ofstream(path) << "force_alpha_pass=true\n"
                                 "base675_draw_probe_mode=3\n");
  AndroidHaloExperimentReloadController controller;
  controller.SelectTitle(0x4D53085B, path.string());
  const auto* reach = controller.current();
  CHECK(reach->force_alpha_pass);
  CHECK(reach->direct_presentable_resolve);
  CHECK(AndroidHaloLiveBase675ProbeMode().load() == 3);
  for (uint32_t id : {0u, 0x4B4E0823u, 0x5454082Bu}) {
    controller.SelectTitle(id, path.string());
    controller.Poll();
    const auto& settings = *controller.current();
    CHECK_FALSE(settings.force_alpha_pass);
    CHECK_FALSE(settings.direct_presentable_resolve);
    CHECK_FALSE(settings.skip_depth_to_color_alias);
    CHECK_FALSE(settings.collapse_msaa_resolve);
    CHECK_FALSE(settings.writer_gb_fix);
    CHECK_FALSE(settings.shadow_fallback);
    CHECK_FALSE(settings.dump_scene_675_prefer_7e3_float);
    CHECK(settings.present_cpu_swap_texture);
    CHECK(settings.kgsl_preserve_pipeline_cache);
    CHECK(AndroidHaloLiveBase675ProbeMode().load() == 0);
  }
  CHECK(reach->force_alpha_pass);
  REQUIRE(std::ofstream(path) << "force_alpha_pass=false\n");
  controller.SelectTitle(0x4D53085B, path.string());
  CHECK_FALSE(controller.current()->force_alpha_pass);
  CHECK(controller.current()->direct_presentable_resolve);
  CHECK(AndroidHaloLiveBase675ProbeMode().load() == 0);
}

}  // namespace xe::test
