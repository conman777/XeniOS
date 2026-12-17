/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "third_party/catch/include/catch.hpp"
#include "xenia/config.h"
#include "xenia/emulator.h"
#include "xenia/vfs/devices/disc_image_device.h"
#include "xenia/vfs/devices/xcontent_container_device.h"
#include "xenia/vfs/file.h"

namespace xe::test {
namespace {
// ART and the native bridge may open unrelated descriptors while these
// tests run. Count only descriptors referring to the fixture's inode.
size_t OpenHandlesFor(const std::filesystem::path& file) {
  size_t count = 0;
  for (const auto& fd : std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code ec;
    if (std::filesystem::equivalent(fd.path(), file, ec)) {
      ++count;
    }
  }
  return count;
}
}  // namespace

TEST_CASE("Launch metadata handles inaccessible paths without throwing",
          "[android_launch][files]") {
  namespace fs = std::filesystem;
  // A component beyond NAME_MAX gives stat a real error even as root.
  const auto path =
      fs::temp_directory_path() / (std::string(512, 'g') + ".iso");
  std::error_code ec;
  CHECK_FALSE(fs::exists(path, ec));
  REQUIRE(ec);
  CHECK(config::LoadGameConfigForFile(path) == 0);
}

TEST_CASE("Truncated game headers release the file handle",
          "[android_launch][files]") {
  namespace fs = std::filesystem;
  const auto path =
      fs::temp_directory_path() /
      ("short-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       ".xex");
  struct Cleanup {
    fs::path path;
    ~Cleanup() {
      std::error_code ec;
      fs::remove(path, ec);
    }
  } cleanup{path};
  Emulator emulator({}, {}, {}, {});
  REQUIRE(std::ofstream(path, std::ios::binary) << "XEX");
  {
    std::ifstream probe(path, std::ios::binary);
    REQUIRE(probe);
    REQUIRE(OpenHandlesFor(path) == 1);
  }
  REQUIRE(OpenHandlesFor(path) == 0);
  for (int n = 0; n < 32; ++n) {
    REQUIRE(emulator.GetFileSignature(path) ==
            Emulator::FileSignatureType::Unknown);
  }
  CHECK(OpenHandlesFor(path) == 0);
  REQUIRE(std::ofstream(path, std::ios::binary) << "XEX2");
  CHECK(emulator.GetFileSignature(path) == Emulator::FileSignatureType::XEX2);
  REQUIRE(std::ofstream(path, std::ios::binary) << "LIVE");
  CHECK(emulator.GetFileSignature(path) == Emulator::FileSignatureType::LIVE);
  REQUIRE(std::ofstream(path, std::ios::binary) << "tail\x16\x9F\x52\xD6");
  CHECK(emulator.GetFileSignature(path) == Emulator::FileSignatureType::ZAR);
}

namespace {
namespace fs = std::filesystem;
struct TestPackage {
  TestPackage() {
    auto name = (fs::temp_directory_path() / "xenia-pkg-XXXXXX").string();
    REQUIRE(mkdtemp(name.data()) != nullptr);
    root = name;
    path = root / "test";
    parts = root / "test.data";
    header.content_header.magic = vfs::XContentPackageType::kLive;
    header.content_header.header_size = 0xA000;
    header.content_metadata.volume_type = vfs::XContentVolumeType::kSvod;
    header.content_metadata.data_file_count = 2;
  }

  ~TestPackage() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }

  void WriteHeader() const {
    std::ofstream output(path, std::ios::binary);
    REQUIRE(
        output.write(reinterpret_cast<const char*>(&header), sizeof(header)));
  }

  std::unique_ptr<vfs::XContentContainerDevice> Open() const {
    return vfs::XContentContainerDevice::CreateContentDevice("game:", path);
  }

  // Two hash pages, volume descriptor, directory, then two data sectors.
  void WriteSvod() const {
    WriteHeader();
    REQUIRE(fs::create_directory(parts));
    std::ofstream part(parts / "Data0000", std::ios::binary);
    part.seekp(0x2000);
    part << "MICROSOFT*XBOX*MEDIA";
    const uint32_t descriptor[] = {1, 0x800, 0, 0};
    part.write(reinterpret_cast<const char*>(descriptor), sizeof(descriptor));
    part.seekp(0x2800);
    const uint32_t node[] = {0, 2, 0x1000};
    part.write(reinterpret_cast<const char*>(node), sizeof(node));
    part.put(0).put(11) << "default.xex";
    part.seekp(0x3000);
    REQUIRE(part << std::string(0x800, 'A') << std::string(0x800, 'B'));
    REQUIRE(std::ofstream(parts / "Data0001", std::ios::binary) << "tail");
  }

  void WriteStfs() {
    header.content_metadata.data_file_count = 0;
    header.content_metadata.volume_type = vfs::XContentVolumeType::kStfs;
    auto& desc = header.content_metadata.volume_descriptor.stfs;
    desc.descriptor_length = sizeof(desc);
    desc.flags.bits.read_only_format = 1;
    desc.file_table_block_count = 1;
    desc.total_block_count = 2;
    WriteHeader();
    std::ofstream out(path, std::ios::binary | std::ios::app);
    out << std::string(0xA000 - sizeof(header), '\0');
    vfs::StfsHashTable hashes{};
    hashes.entries[0].set_level0_next_block(0xFFFFFF);
    hashes.entries[1].set_level0_next_block(0xFFFFFF);
    out.write(reinterpret_cast<const char*>(&hashes), sizeof(hashes));
    vfs::StfsDirectoryBlock directory{};
    auto& entry = directory.entries[0];
    std::memcpy(entry.name, "default.xex", 11);
    entry.flags.name_length = 11;
    entry.set_valid_data_blocks(1);
    entry.set_allocated_data_blocks(1);
    entry.set_start_block_number(1);
    entry.directory_index = 0xFFFF;
    entry.length = 4;
    out.write(reinterpret_cast<const char*>(&directory), sizeof(directory));
    REQUIRE(out << "XEX2" << std::string(0x1000 - 4, '\0'));
  }

  fs::path root, path, parts;
  vfs::XContentContainerHeader header{};
};
}  // namespace

TEST_CASE("Reading and mounting package headers releases file handles",
          "[android_launch][files][packages]") {
  TestPackage package;
  package.WriteHeader();
  REQUIRE(OpenHandlesFor(package.path) == 0);
  for (int n = 0; n < 16; ++n) {
    REQUIRE(vfs::XContentContainerDevice::ReadContainerHeader(package.path));
    auto device = package.Open();
    REQUIRE(device);
    CHECK_FALSE(device->Initialize());  // Missing companion directory.
  }
  CHECK(OpenHandlesFor(package.path) == 0);
}

TEST_CASE("Package reads respect EOF and fragment boundaries",
          "[android_launch][files][packages]") {
  TestPackage package;
  package.WriteSvod();
  SECTION("Android media markers do not replace a data fragment") {
    REQUIRE(std::ofstream(package.parts / ".nomedia"));
  }
  SECTION("A small title has one separate data fragment") {
    fs::remove(package.parts / "Data0001");
    package.header.content_metadata.data_file_count = 1;
    package.WriteHeader();
  }
  auto device = package.Open();
  REQUIRE(device);
  REQUIRE(device->Initialize());
  vfs::Device* mount = device.get();
  auto* entry = mount->ResolvePath("default.xex");
  REQUIRE(entry);
  vfs::File* handle = nullptr;
  REQUIRE(entry->Open(0, &handle) == X_STATUS_SUCCESS);
  auto close = [](vfs::File* f) { f->Destroy(); };
  std::unique_ptr<vfs::File, decltype(close)> file(handle, close);
  std::array<uint8_t, 4> bytes{};
  size_t read = 0;
  REQUIRE(file->ReadSync(bytes, 0x7FE, &read) == X_STATUS_SUCCESS);
  CHECK(read == bytes.size());
  CHECK(std::string(bytes.begin(), bytes.end()) == "AABB");
  CHECK(file->ReadSync(bytes, 0xFFF, &read) == X_STATUS_SUCCESS);
  CHECK(read == 1);
  CHECK(file->ReadSync(bytes, 0x1000, &read) == X_STATUS_END_OF_FILE);
  CHECK(read == 0);
  fs::resize_file(package.parts / "Data0000", 0x3801);
  CHECK(file->ReadSync(bytes, 0x800, &read) == X_STATUS_UNSUCCESSFUL);
  CHECK(read == 1);
}

TEST_CASE("Incomplete Games on Demand packages fail to mount",
          "[android_launch][files][packages]") {
  TestPackage package;
  package.WriteSvod();
  const auto data = package.parts / "Data0000";
  SECTION("No fragments") {
    package.header.content_metadata.data_file_count = 0;
    package.WriteHeader();
    fs::remove(data);
    fs::remove(package.parts / "Data0001");
  }
  SECTION("Volume missing") {
    std::fstream(data, std::ios::in | std::ios::out | std::ios::binary)
        .seekp(0x2000)
        .put('!');
  }
  SECTION("Truncated data block") { fs::resize_file(data, 0x3800); }
  SECTION("Root refers to a missing fragment") {
    std::fstream(data, std::ios::in | std::ios::out | std::ios::binary)
        .seekp(0x2017)
        .put(1);
  }
  SECTION("Child refers back to the same directory") {
    std::fstream dir(data, std::ios::in | std::ios::out | std::ios::binary);
    dir.seekp(0x2804).put(1);
    dir.seekp(0x280C).put(0x10);
  }
  auto device = package.Open();
  REQUIRE(device);
  CHECK_FALSE(device->Initialize());
}

TEST_CASE("Arcade package block and directory bounds",
          "[android_launch][files][stfs]") {
  TestPackage package;
  package.WriteStfs();
  SECTION("A complete title mounts") {
    auto device = package.Open();
    REQUIRE(device);
    REQUIRE(device->Initialize());
    vfs::Device* mount = device.get();
    auto* entry = mount->ResolvePath("default.xex");
    REQUIRE(entry);
    CHECK(entry->size() == 4);
    return;
  }
  SECTION("Header only") { fs::resize_file(package.path, 0xA000); }
  SECTION("Missing data block") { fs::resize_file(package.path, 0xC000); }
  SECTION("Invalid directory parent") {
    std::fstream(package.path, std::ios::in | std::ios::out | std::ios::binary)
        .seekp(0xB000 + offsetof(vfs::StfsDirectoryEntry, directory_index))
        .put(0)
        .put(0);
  }
  SECTION("Truncated directory name") {
    std::fstream(package.path, std::ios::in | std::ios::out | std::ios::binary)
        .seekp(0xB000 + 40)
        .put(41);
  }
  auto device = package.Open();
  REQUIRE(device);
  CHECK_FALSE(device->Initialize());
}

TEST_CASE("Disc directory entries stay inside the image",
          "[android_launch][files][gdfx]") {
  TestPackage image;
  constexpr size_t root = 34 * 2048;
  std::ofstream output(image.path, std::ios::binary);
  output.seekp(32 * 2048);
  output << "MICROSOFT*XBOX*MEDIA";
  const uint32_t descriptor[] = {34, 0x800};
  output.write(reinterpret_cast<const char*>(descriptor), sizeof(descriptor));
  output.seekp(root);
  const uint32_t node[] = {0, 35, 4};
  output.write(reinterpret_cast<const char*>(node), sizeof(node));
  output.put(0).put(11) << "default.xex";
  output.seekp(35 * 2048);
  output << "XEX2";
  bool valid = false;
  SECTION("Complete ISO") { valid = true; }
  SECTION("Missing tail of a file") { output.seekp(root + 8).put(5); }
  SECTION("Outside directory") { output.seekp(root + 2).put(0).put(2); }
  SECTION("Entry name exceeds the directory") {
    output.seekp(32 * 2048 + 24).put(16).put(0);
  }
  SECTION("Directory refers to itself") {
    output.seekp(root + 4).put(34);
    output.seekp(root + 8).put(0).put(8);
    output.seekp(root + 12).put(0x10);
  }
  output.close();
  REQUIRE(output);
  vfs::DiscImageDevice device("game:", image.path);
  REQUIRE(device.Initialize() == valid);
  if (valid) {
    auto* entry = device.ResolvePath("default.xex");
    REQUIRE(entry);
    CHECK(entry->size() == 4);
  }
}

}  // namespace xe::test
