/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <android/api-level.h>

// Leave fault handling to the guest memory and MMIO implementation.
#define CATCH_CONFIG_RUNNER
#define CATCH_CONFIG_NO_POSIX_SIGNALS
#include "third_party/catch/single_include/catch2/catch.hpp"
#include "xenia/base/main_android.h"

int main(int argc, char** argv) {
  xe::InitializeAndroidAppFromMainThread(android_get_device_api_level(),
                                         nullptr, nullptr, nullptr);
  int result = Catch::Session().run(argc, argv);
  xe::ShutdownAndroidAppFromMainThread();
  return result;
}
