/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2025 Xenia Canary. All rights reserved.                          *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/vfs/devices/xcontent_devices/svod_container_file.h"
#include "xenia/vfs/devices/xcontent_devices/svod_container_entry.h"

namespace xe {
namespace vfs {

SvodContainerFile::SvodContainerFile(uint32_t file_access,
                                     SvodContainerEntry* entry)
    : XContentContainerFile(file_access, entry), entry_(entry) {}

SvodContainerFile::~SvodContainerFile() = default;

void SvodContainerFile::Destroy() { delete this; }

size_t SvodContainerFile::Read(std::span<uint8_t> buffer, size_t offset,
                               size_t record_file) {
  const auto& files = *entry_->files();
  if (record_file >= files.size()) {
    return 0;
  }
  // Entries share a fragment. Positional reads keep concurrent game streams
  // independent, even when they read different sectors of the same file.
  size_t bytes_read = 0;
  files[record_file].file->Read(offset, buffer.data(), buffer.size(),
                                &bytes_read);
  return bytes_read;
}

}  // namespace vfs
}  // namespace xe
