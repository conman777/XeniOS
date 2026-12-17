/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <android/api-level.h>
#include <string>
#include <vector>

#include "xenia/base/console_app_main.h"
#include "xenia/base/cvar.h"
#include "xenia/base/main_android.h"

extern "C" int main(int argc, char** argv) {
  xe::ConsoleAppEntryInfo entry_info = xe::GetConsoleAppEntryInfo();

  if (!entry_info.transparent_options) {
    cvar::ParseLaunchArguments(argc, argv, entry_info.positional_usage,
                               entry_info.positional_options);
  }

  // Initialize Android globals, including logging. Needs parsed cvars.
  // The build targets API 24, but newer devices may require ASharedMemory
  // instead of /dev/ashmem to reserve the guest address space.
  const int api_level = android_get_device_api_level();
  xe::InitializeAndroidAppFromMainThread(
      api_level > 0 ? api_level : __ANDROID_API__, nullptr, nullptr, nullptr);

  std::vector<std::string> args;
  for (int n = 0; n < argc; n++) {
    args.emplace_back(argv[n]);
  }

  int result = entry_info.entry_point(args);

  xe::ShutdownAndroidAppFromMainThread();

  return result;
}
