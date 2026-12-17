/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2023 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/vfs/devices/xcontent_devices/stfs_container_device.h"

#include <unordered_set>

#include "xenia/base/logging.h"
#include "xenia/kernel/xam/content_manager.h"
#include "xenia/vfs/devices/xcontent_devices/stfs_container_entry.h"

namespace xe {
namespace vfs {

StfsContainerDevice::StfsContainerDevice(const std::string_view mount_path,
                                         const std::filesystem::path& host_path)
    : XContentContainerDevice(mount_path, host_path),
      blocks_per_hash_table_(1),
      block_step_{0, 0} {
  SetName("STFS");
}

StfsContainerDevice::~StfsContainerDevice() {}

void StfsContainerDevice::SetupContainer() {
  // Additional part specific to STFS container.
  const XContentContainerHeader* header = GetContainerHeader();
  blocks_per_hash_table_ = header->is_package_readonly() ? 1 : 2;

  block_step_[0] = kBlocksPerHashLevel[0] + blocks_per_hash_table_;
  block_step_[1] = kBlocksPerHashLevel[1] +
                   ((kBlocksPerHashLevel[0] + 1) * blocks_per_hash_table_);
}

XContentContainerDevice::Result StfsContainerDevice::LoadHostFiles() {
  const XContentContainerHeader* header = GetContainerHeader();

  if (header->content_metadata.data_file_count > 0) {
    XELOGW("STFS container is not a single file. Loading might fail!");
  }

  data_ = MappedMemory::Open(host_path_, MappedMemory::Mode::kRead);
  if (!data_) {
    return Result::kOutOfMemory;
  }

  return Result::kSuccess;
}

StfsContainerDevice::Result StfsContainerDevice::Read() {
  auto root_entry = new StfsContainerEntry(this, nullptr, "", data_.get());
  root_entry->attributes_ = kFileAttributeDirectory;
  root_entry_ = std::unique_ptr<Entry>(root_entry);

  std::vector<StfsContainerEntry*> all_entries;

  const auto& descriptor =
      GetContainerHeader()->content_metadata.volume_descriptor.stfs;
  uint32_t table_block_index = descriptor.file_table_block_number();
  std::unordered_set<uint32_t> table_blocks;
  for (size_t n = 0; n < descriptor.file_table_block_count; ++n) {
    const size_t offset = BlockToOffset(table_block_index);
    if (!table_blocks.insert(table_block_index).second ||
        offset > data_->size() ||
        sizeof(StfsDirectoryBlock) > data_->size() - offset) {
      return Result::kDamagedFile;
    }
    const auto& directory =
        *reinterpret_cast<const StfsDirectoryBlock*>(data_->data() + offset);
    for (size_t m = 0; m < kEntriesPerDirectoryBlock; m++) {
      const StfsDirectoryEntry& dir_entry = directory.entries[m];

      if (dir_entry.name[0] == 0) {
        // Done.
        break;
      }

      if (dir_entry.flags.name_length == 0 ||
          dir_entry.flags.name_length > sizeof(dir_entry.name)) {
        return Result::kDamagedFile;
      }
      auto* parent_entry = root_entry;
      const uint16_t parent_index = dir_entry.directory_index;
      if (parent_index != 0xFFFF) {
        if (parent_index >= all_entries.size() ||
            !(all_entries[parent_index]->attributes() &
              kFileAttributeDirectory)) {
          return Result::kDamagedFile;
        }
        parent_entry = all_entries[parent_index];
      }
      auto entry = ReadEntry(parent_entry, &dir_entry);
      if (!entry) {
        return Result::kDamagedFile;
      }
      all_entries.push_back(entry.get());
      parent_entry->children_.emplace_back(std::move(entry));
    }

    if (n + 1 < descriptor.file_table_block_count) {
      const StfsHashEntry* block_hash = GetBlockHash(table_block_index);
      if (!block_hash || block_hash->level0_next_block() == kEndOfChain) {
        return Result::kDamagedFile;
      }
      table_block_index = block_hash->level0_next_block();
    }
  }

  return Result::kSuccess;
}

std::unique_ptr<StfsContainerEntry> StfsContainerDevice::ReadEntry(
    Entry* parent, const StfsDirectoryEntry* dir_entry) {
  // Filename is stored as Windows-1252, convert it to UTF-8.
  std::string ansi_name(reinterpret_cast<const char*>(dir_entry->name),
                        dir_entry->flags.name_length & 0x3F);
  std::string name = xe::win1252_to_utf8(ansi_name);
  // Fallback to normal name if for whatever reason conversion from 1252 code
  // page failed.
  if (name.empty()) {
    name = ansi_name;
  }

  auto entry = StfsContainerEntry::Create(this, parent, name, data_.get());

  if (dir_entry->flags.directory) {
    entry->attributes_ = kFileAttributeDirectory;
  } else {
    entry->attributes_ = kFileAttributeNormal | kFileAttributeReadOnly;
    entry->data_offset_ = BlockToOffset(dir_entry->start_block_number());
    entry->data_size_ = dir_entry->length;
  }
  entry->size_ = dir_entry->length;
  entry->allocation_size_ = xe::round_up(entry->size_, kBlockSize);

  entry->create_timestamp_ =
      decode_fat_timestamp(dir_entry->create_date, dir_entry->create_time);
  entry->write_timestamp_ =
      decode_fat_timestamp(dir_entry->modified_date, dir_entry->modified_time);
  entry->access_timestamp_ = entry->write_timestamp_;

  // Contiguous data needs only one record per run, even for large titles.
  if (entry->attributes() & X_FILE_ATTRIBUTE_NORMAL) {
    uint32_t block_index = dir_entry->start_block_number();
    size_t remaining = dir_entry->length;
    if (remaining > data_->size()) {
      return nullptr;
    }
    while (remaining) {
      const size_t length = std::min<size_t>(kBlockSize, remaining);
      const size_t offset = BlockToOffset(block_index);
      if (block_index == kEndOfChain || offset > data_->size() ||
          length > data_->size() - offset) {
        return nullptr;
      }
      auto& records = entry->block_list_;
      if (!records.empty() &&
          records.back().offset + records.back().length == offset) {
        records.back().length += length;
      } else {
        records.push_back({0, offset, length});
      }
      remaining -= length;
      if (remaining) {
        const auto* hash = GetBlockHash(block_index);
        if (!hash || hash->level0_next_block() == block_index) {
          return nullptr;
        }
        block_index = hash->level0_next_block();
      }
    }
  }

  return entry;
}

size_t StfsContainerDevice::BlockToOffset(uint64_t block_index) const {
  // For every level there is a hash table
  // Level 0: hash table of next 170 blocks
  // Level 1: hash table of next 170 hash tables
  // Level 2: hash table of next 170 level 1 hash tables
  // And so on...
  uint64_t block = block_index;
  for (uint32_t i = 0; i < kBlocksHashLevelAmount; i++) {
    const uint32_t level_base = kBlocksPerHashLevel[i];
    block += ((block_index + level_base) / level_base) * blocks_per_hash_table_;
    if (block_index < level_base) {
      break;
    }
  }

  return xe::round_up(size_t(header_->content_header.header_size.get()),
                      kBlockSize) +
         (block << 12);
}

uint32_t StfsContainerDevice::BlockToHashBlockNumber(
    uint32_t block_index, uint32_t hash_level) const {
  if (hash_level == 2) {
    return block_step_[1];
  }

  if (block_index < kBlocksPerHashLevel[hash_level]) {
    return hash_level == 0 ? 0 : block_step_[hash_level - 1];
  }

  uint32_t block =
      (block_index / kBlocksPerHashLevel[hash_level]) * block_step_[hash_level];

  if (hash_level == 0) {
    block +=
        ((block_index / kBlocksPerHashLevel[1]) + 1) * blocks_per_hash_table_;

    if (block_index < kBlocksPerHashLevel[1]) {
      return block;
    }
  }

  return block + blocks_per_hash_table_;
}

size_t StfsContainerDevice::BlockToHashBlockOffset(uint32_t block_index,
                                                   uint32_t hash_level) const {
  const uint64_t block = BlockToHashBlockNumber(block_index, hash_level);
  return xe::round_up(size_t(header_->content_header.header_size.get()),
                      kBlockSize) +
         (block << 12);
}

const uint8_t StfsContainerDevice::GetAmountOfHashLevelsToCheck(
    uint32_t total_block_count) const {
  for (uint8_t level = 0; level < kBlocksHashLevelAmount; level++) {
    if (total_block_count < kBlocksPerHashLevel[level]) {
      return level;
    }
  }
  XELOGE("GetAmountOfHashLevelsToCheck - Invalid total_block_count: {}",
         total_block_count);
  return 0;
}

const StfsHashEntry* StfsContainerDevice::GetBlockHash(
    uint32_t block_index) const {
  const auto& descriptor = header_->content_metadata.volume_descriptor.stfs;
  const bool read_only = header_->is_package_readonly();
  const int highest =
      read_only ? 0
                : GetAmountOfHashLevelsToCheck(descriptor.total_block_count);
  size_t secondary =
      !read_only && descriptor.flags.bits.root_active_index ? kBlockSize : 0;

  // The mapping is read-only and already lives for the entire mount. Walk
  // directly through the selected tables without copying every hash page.
  for (int level = highest; level >= 0; --level) {
    const size_t offset =
        BlockToHashBlockOffset(block_index, level) + secondary;
    if (offset > data_->size() ||
        sizeof(StfsHashTable) > data_->size() - offset) {
      return nullptr;
    }
    const auto* table =
        reinterpret_cast<const StfsHashTable*>(data_->data() + offset);
    const uint32_t divisor = level ? kBlocksPerHashLevel[level - 1] : 1;
    const auto* record =
        &table->entries[(block_index / divisor) % kBlocksPerHashLevel[0]];
    if (!level) {
      return record;
    }
    secondary = record->levelN_active_index() ? kBlockSize : 0;
  }
  return nullptr;
}

const uint8_t StfsContainerDevice::GetBlocksPerHashTableFromContainerHeader()
    const {
  const XContentContainerHeader* header = GetContainerHeader();
  if (!header) {
    XELOGE(
        "VFS: SetBlocksPerHashTableBasedOnContainerHeader - Missing "
        "Container "
        "Header!");
    return 0;
  }

  if (header->is_package_readonly()) {
    return 1;
  }

  return 2;
}

}  // namespace vfs
}  // namespace xe
