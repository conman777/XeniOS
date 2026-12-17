/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2023 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/vfs/devices/xcontent_devices/svod_container_device.h"

#include <algorithm>

#include "xenia/base/logging.h"
#include "xenia/vfs/devices/xcontent_devices/svod_container_entry.h"

namespace xe {
namespace vfs {

SvodContainerDevice::SvodContainerDevice(const std::string_view mount_path,
                                         const std::filesystem::path& host_path)
    : XContentContainerDevice(mount_path, host_path),
      svod_base_offset_(),
      svod_layout_() {
  SetName("FATX");
}

SvodContainerDevice::~SvodContainerDevice() = default;

SvodContainerDevice::Result SvodContainerDevice::LoadHostFiles() {
  std::filesystem::path data_fragment_path = host_path_;
  data_fragment_path += ".data";
  std::error_code ec;
  if (!std::filesystem::is_directory(data_fragment_path, ec)) {
    XELOGE("Cannot open SVOD data directory {}.", data_fragment_path);
    return Result::kFileMismatch;
  }

  // Ignore hidden OS metadata, including Android's .nomedia marker.
  auto fragments = filesystem::ListFiles(data_fragment_path);
  fragments.erase(std::remove_if(fragments.begin(), fragments.end(),
                                 [](const auto& fragment) {
                                   return !fragment.name.empty() &&
                                          fragment.name.native().front() == '.';
                                 }),
                  fragments.end());
  if (fragments.empty() ||
      fragments.size() != header_->content_metadata.data_file_count) {
    XELOGE("SVOD expecting {} data fragments, but {} are present.",
           header_->content_metadata.data_file_count.get(), fragments.size());
    return Result::kFileMismatch;
  }
  std::sort(fragments.begin(), fragments.end(),
            [](const auto& a, const auto& b) { return a.name < b.name; });

  files_.clear();
  files_.reserve(fragments.size());
  for (const auto& fragment : fragments) {
    if (fragment.type != filesystem::FileInfo::Type::kFile ||
        !fragment.total_size) {
      return Result::kFileMismatch;
    }
    auto path = fragment.path / fragment.name;
    auto file = filesystem::FileHandle::OpenExisting(
        path, filesystem::FileAccess::kGenericRead);
    if (!file) {
      XELOGE("Failed to open SVOD fragment {}.", path);
      return Result::kReadError;
    }
    files_total_size_ += fragment.total_size;
    files_.push_back({std::move(file), fragment.total_size});
  }
  return Result::kSuccess;
}

XContentContainerDevice::Result SvodContainerDevice::Read() {
  // SVOD Systems can have different layouts. The root block is
  // denoted by the magic "MICROSOFT*XBOX*MEDIA" and is always in
  // the first "actual" data fragment of the system.
  const auto& svod_header = files_.front();
  size_t magic_offset;
  auto layout = SetLayout(svod_header, magic_offset);
  if (layout != Result::kSuccess) {
    return layout;
  }

  struct {
    uint32_t block;
    uint32_t size;
    uint32_t creation_date;
    uint32_t creation_time;
  } root_data;
  static_assert_size(root_data, 0x10);

  if (!svod_header.ReadExact(magic_offset + 0x14, &root_data,
                             sizeof(root_data))) {
    XELOGE("ReadSVOD failed to read root block data at 0x{:016X}",
           magic_offset + 0x14);
    return Result::kReadError;
  }

  const uint64_t root_creation_timestamp =
      decode_fat_timestamp(root_data.creation_date, root_data.creation_time);

  auto root_entry = new SvodContainerEntry(this, nullptr, "", &files_);
  root_entry->attributes_ = kFileAttributeDirectory;
  root_entry->access_timestamp_ = root_creation_timestamp;
  root_entry->create_timestamp_ = root_creation_timestamp;
  root_entry->write_timestamp_ = root_creation_timestamp;
  root_entry_ = std::unique_ptr<Entry>(root_entry);

  std::unordered_set<uint64_t> seen;
  return ReadEntry(root_data.block, root_data.size, 0, root_entry, seen, 0);
}

SvodContainerDevice::Result SvodContainerDevice::ReadEntry(
    uint32_t block, uint32_t directory_size, uint32_t ordinal,
    SvodContainerEntry* parent, std::unordered_set<uint64_t>& seen,
    size_t depth) {
  // Ordinals are relative to the entire directory, across hash pages.
  const size_t ordinal_offset = ordinal * 4;
  const uint64_t logical_offset = uint64_t(block) * 0x800 + ordinal_offset;
  if (depth >= 128 || ordinal_offset >= directory_size ||
      !seen.insert(logical_offset).second) {
    return Result::kDamagedFile;
  }
  size_t entry_address, entry_file;
  if (!BlockToOffset(block + ordinal_offset / 0x800, &entry_address,
                     &entry_file)) {
    return Result::kDamagedFile;
  }
  entry_address += ordinal_offset % 0x800;
  const auto& file = files_[entry_file];

#pragma pack(push, 1)
  struct {
    uint16_t node_l;
    uint16_t node_r;
    uint32_t data_block;
    uint32_t length;
    uint8_t attributes;
    uint8_t name_length;
  } dir_entry;
  static_assert_size(dir_entry, 0xE);
#pragma pack(pop)

  const size_t remaining = directory_size - ordinal_offset;
  if (remaining < sizeof(dir_entry) ||
      !file.ReadExact(entry_address, &dir_entry, sizeof(dir_entry)) ||
      !dir_entry.name_length ||
      dir_entry.name_length > remaining - sizeof(dir_entry)) {
    return Result::kDamagedFile;
  }

  std::string ansi_name(dir_entry.name_length, '\0');
  if (!file.ReadExact(entry_address + sizeof(dir_entry), ansi_name.data(),
                      ansi_name.size())) {
    return Result::kReadError;
  }

  // Filename is stored as Windows-1252, convert it to UTF-8.
  auto name = xe::win1252_to_utf8(ansi_name);

  // Fallback to normal name if for whatever reason conversion from 1252 code
  // page failed.
  if (name.empty()) {
    name = ansi_name;
  }

  // Read the left node
  if (dir_entry.node_l) {
    auto node_result = ReadEntry(block, directory_size, dir_entry.node_l,
                                 parent, seen, depth + 1);
    if (node_result != Result::kSuccess) {
      return node_result;
    }
  }

  // Create the entry
  // NOTE: SVOD entries don't have timestamps for individual files, which can
  //       cause issues when decrypting games. Using the root entry's timestamp
  //       solves this issues.
  auto entry = SvodContainerEntry::Create(this, parent, name, &files_);
  if (dir_entry.attributes & kFileAttributeDirectory) {
    // Entry is a directory
    entry->attributes_ = kFileAttributeDirectory | kFileAttributeReadOnly;
    entry->data_offset_ = 0;
    entry->data_size_ = 0;
    entry->block_ = block;
    entry->access_timestamp_ = root_entry_->create_timestamp();
    entry->create_timestamp_ = root_entry_->create_timestamp();
    entry->write_timestamp_ = root_entry_->create_timestamp();

    if (dir_entry.length) {
      // If length is greater than 0, traverse the directory's children
      auto directory_result = ReadEntry(dir_entry.data_block, dir_entry.length,
                                        0, entry.get(), seen, depth + 1);
      if (directory_result != Result::kSuccess) {
        return directory_result;
      }
    }
  } else {
    // Entry is a file
    entry->attributes_ = kFileAttributeNormal | kFileAttributeReadOnly;
    entry->size_ = dir_entry.length;
    entry->allocation_size_ =
        xe::round_up(static_cast<size_t>(dir_entry.length), kBlockSize);
    entry->data_offset_ = 0;
    entry->data_size_ = dir_entry.length;
    entry->block_ = dir_entry.data_block;
    entry->access_timestamp_ = root_entry_->create_timestamp();
    entry->create_timestamp_ = root_entry_->create_timestamp();
    entry->write_timestamp_ = root_entry_->create_timestamp();

    // Merge only physically adjacent sectors of the same fragment.
    size_t remaining_size = dir_entry.length;
    size_t block_index = dir_entry.data_block;
    while (remaining_size) {
      const size_t length = std::min<size_t>(remaining_size, 0x800);
      size_t offset, file_index;
      if (!BlockToOffset(block_index++, &offset, &file_index) ||
          !files_[file_index].Contains(offset, length)) {
        return Result::kDamagedFile;
      }
      auto& records = entry->block_list_;
      if (!records.empty() && records.back().file == file_index &&
          records.back().offset + records.back().length == offset) {
        records.back().length += length;
      } else {
        records.push_back({file_index, offset, length});
      }
      remaining_size -= length;
    }
    if (!entry->block_list_.empty()) {
      entry->data_offset_ = entry->block_list_.front().offset;
    }
  }

  parent->children_.emplace_back(std::move(entry));

  // Read the right node.
  if (dir_entry.node_r) {
    auto node_result = ReadEntry(block, directory_size, dir_entry.node_r,
                                 parent, seen, depth + 1);
    if (node_result != Result::kSuccess) {
      return node_result;
    }
  }

  return Result::kSuccess;
}

XContentContainerDevice::Result SvodContainerDevice::SetLayout(
    const SvodFragment& header, size_t& magic_offset) {
  auto has_magic = [&header](size_t pos) {
    char magic[sizeof(kMediaMagic) - 1];
    return header.ReadExact(pos, magic, sizeof(magic)) &&
           std::memcmp(magic, kMediaMagic, sizeof(magic)) == 0;
  };
  svod_base_offset_ = 0;
  if (header_->content_metadata.volume_descriptor.svod.features.bits
          .enhanced_gdf_layout) {
    if (!has_magic(0x2000)) {
      return Result::kFileMismatch;
    }
    magic_offset = 0x2000;
    svod_layout_ = SvodLayoutType::kEnhancedGDF;
  } else if (has_magic(0x12000)) {
    magic_offset = 0x12000;
    svod_base_offset_ = 0x10000;
    char xsf[3];
    if (!header.ReadExact(0x2000, xsf, sizeof(xsf))) {
      return Result::kReadError;
    }
    svod_layout_ = std::memcmp(xsf, "XSF", sizeof(xsf)) == 0
                       ? SvodLayoutType::kXSF
                       : SvodLayoutType::kUnknown;
  } else if (files_.size() == 1 && has_magic(0xD000)) {
    // A combined header occupies 0xB000 bytes before the two hash pages.
    magic_offset = 0xD000;
    svod_base_offset_ = 0xB000;
    svod_layout_ = SvodLayoutType::kSingleFile;
  } else if (has_magic(0x2000)) {
    // A small title may also have only one ordinary, separate fragment.
    magic_offset = 0x2000;
    svod_layout_ = SvodLayoutType::kMultipleFiles;
  } else {
    XELOGE("Could not locate SVOD magic block.");
    return Result::kFileMismatch;
  }
  return Result::kSuccess;
}

bool SvodContainerDevice::BlockToOffset(size_t block, size_t* out_address,
                                        size_t* out_file_index) const {
  // SVOD Systems use hash blocks for integrity checks. These hash blocks
  // cause blocks to be discontinuous in memory, and must be accounted for.
  //  - Each data block is 0x800 bytes in length
  //  - Every group of 0x198 data blocks is preceded a Level0 hash table.
  //    Level0 tables contain 0xCC hashes, each representing two data blocks.
  //    The total size of each Level0 hash table is 0x1000 bytes in length.
  //  - Every 0xA1C4 Level0 hash tables is preceded by a Level1 hash table.
  //    Level1 tables contain 0xCB hashes, each representing two Level0 hashes.
  //    The total size of each Level1 hash table is 0x1000 bytes in length.
  //  - Files are split into fragments of 0xA290000 bytes in length,
  //    consisting of 0x14388 data blocks, 0xCB Level0 hash tables, and 0x1
  //    Level1 hash table.

  constexpr size_t BLOCK_SIZE = 0x800;
  constexpr size_t HASH_BLOCK_SIZE = 0x1000;
  constexpr size_t BLOCKS_PER_L0_HASH = 0x198;
  constexpr size_t HASHES_PER_L1_HASH = 0xA1C4;
  constexpr size_t BLOCKS_PER_FILE = 0x14388;
  constexpr size_t MAX_FILE_SIZE = 0xA290000;
  const size_t BLOCK_OFFSET =
      header_->content_metadata.volume_descriptor.svod.start_data_block();

  // Resolve the true block address and file index
  // Enhanced layouts add two sectors before applying the block origin.
  if (svod_layout_ == SvodLayoutType::kEnhancedGDF) {
    block += 2;
  }
  if (block < BLOCK_OFFSET * 2) {
    return false;
  }
  const size_t true_block = block - BLOCK_OFFSET * 2;
  size_t file_block = true_block % BLOCKS_PER_FILE;
  size_t file_index = true_block / BLOCKS_PER_FILE;
  size_t offset = 0;

  // Calculate offset caused by Level0 Hash Tables
  size_t level0_table_count = (file_block / BLOCKS_PER_L0_HASH) + 1;
  offset += level0_table_count * HASH_BLOCK_SIZE;

  // Calculate offset caused by Level1 Hash Tables
  size_t level1_table_count = (level0_table_count / HASHES_PER_L1_HASH) + 1;
  offset += level1_table_count * HASH_BLOCK_SIZE;

  // For single-file SVOD layouts, include the size of the header in the offset.
  if (svod_layout_ == SvodLayoutType::kSingleFile) {
    offset += svod_base_offset_;
  }

  size_t block_address = (file_block * BLOCK_SIZE) + offset;

  // If the offset causes the block address to overrun the file, round it.
  if (block_address >= MAX_FILE_SIZE) {
    file_index += 1;
    block_address %= MAX_FILE_SIZE;
    block_address += 0x2000;
  }

  if (file_index >= files_.size()) {
    return false;
  }
  *out_address = block_address;
  *out_file_index = file_index;
  return true;
}

}  // namespace vfs
}  // namespace xe
