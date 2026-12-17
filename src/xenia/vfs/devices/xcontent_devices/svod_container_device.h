/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2023 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_VFS_DEVICES_XCONTENT_DEVICES_SVOD_CONTAINER_DEVICE_H_
#define XENIA_VFS_DEVICES_XCONTENT_DEVICES_SVOD_CONTAINER_DEVICE_H_

#include <unordered_set>

#include "xenia/vfs/devices/stfs_xbox.h"
#include "xenia/vfs/devices/xcontent_container_device.h"
#include "xenia/vfs/devices/xcontent_devices/svod_container_entry.h"

namespace xe {
namespace vfs {

class SvodContainerDevice : public XContentContainerDevice {
 public:
  SvodContainerDevice(const std::string_view mount_path,
                      const std::filesystem::path& host_path);
  ~SvodContainerDevice() override;

  bool is_read_only() const override { return true; }

  uint32_t component_name_max_length() const override { return 255; }

  uint32_t total_allocation_units() const override {
    return uint32_t(data_size() / sectors_per_allocation_unit() /
                    bytes_per_sector());
  }
  uint32_t available_allocation_units() const override { return 0; }

 private:
  enum class SvodLayoutType {
    kUnknown = 0x0,
    kEnhancedGDF = 0x1,
    kXSF = 0x2,
    kSingleFile = 0x4,
    kMultipleFiles = 0x8,
  };
  static constexpr char kMediaMagic[] = "MICROSOFT*XBOX*MEDIA";

  Result LoadHostFiles() override;

  Result Read() override;
  Result ReadEntry(uint32_t block, uint32_t directory_size, uint32_t ordinal,
                   SvodContainerEntry* parent,
                   std::unordered_set<uint64_t>& seen, size_t depth);
  bool BlockToOffset(size_t sector, size_t* address, size_t* file_index) const;
  Result SetLayout(const SvodFragment& header, size_t& magic_offset);

  size_t svod_base_offset_;
  SvodLayoutType svod_layout_;
  MultiFileHandles files_;
};

}  // namespace vfs
}  // namespace xe

#endif  // XENIA_VFS_DEVICES_XCONTENT_DEVICES_SVOD_CONTAINER_DEVICE_H_
