param(
  [string]$SourceRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path,
  [string]$Compiler = 'g++',
  [string]$OutputDirectory = (Join-Path ([IO.Path]::GetTempPath()) 'xenios-vulkan-frame-tests')
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$source = [IO.File]::ReadAllText((Join-Path $SourceRoot 'src/xenia/gpu/vulkan/vulkan_command_processor.cc'))
function Get-CodeBetween([string]$start, [string]$end, [int]$from = 0) {
  $begin = $source.IndexOf($start, $from)
  if ($begin -lt 0) { throw "Can't find $start" }
  $stop = $source.IndexOf($end, $begin)
  if ($stop -lt 0) { throw "Can't find $end" }
  return $source.Substring($begin, $stop - $begin)
}
# Exercise the actual Vulkan write dispatch and the Android swap accounting
# with a recording register file, texture cache and pipeline cache.
$write = Get-CodeBetween 'void VulkanCommandProcessor::WriteRegister(' 'void VulkanCommandProcessor::SparseBindBuffer('
$swap = Get-CodeBetween 'if (guest_output_refreshed)' 'uint64_t now_ms = ' ($source.IndexOf('bool guest_output_refreshed ='))
$source = [IO.File]::ReadAllText((Join-Path $SourceRoot 'src/xenia/gpu/vulkan/deferred_command_buffer.h'))
$bind = Get-CodeBetween 'uint32_t BindIndexBufferForDraw(' 'void CmdVkBindPipeline('
$source = [IO.File]::ReadAllText((Join-Path $SourceRoot 'src/xenia/gpu/vulkan/deferred_command_buffer.cc'))
$reset = Get-CodeBetween 'command_stream_.clear();' 'render_pass_args_offset_ =' ($source.IndexOf('void DeferredCommandBuffer::Reset()'))
$source = [IO.File]::ReadAllText((Join-Path $SourceRoot 'src/xenia/gpu/vulkan/vulkan_pipeline_cache.cc'))
$warmup = Get-CodeBetween 'void VulkanPipelineCache::ProcessStoredPipelineWarmup()' '#endif  // XE_PLATFORM_ANDROID'
$test = @'
#include <atomic>
#include <array>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>
using VkBuffer = uint64_t;
using VkDeviceSize = uint64_t;
constexpr VkBuffer VK_NULL_HANDLE = 0;
enum VkIndexType { VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32 };
struct Recording {
  enum class Command { kVkBindIndexBuffer };
  struct ArgsVkBindIndexBuffer { VkBuffer buffer; VkDeviceSize offset; VkIndexType index_type; };
  std::vector<ArgsVkBindIndexBuffer> command_stream_;
  ArgsVkBindIndexBuffer bound_index_buffer_ = {};
  void* WriteCommand(Command, size_t) {
    command_stream_.emplace_back();
    return &command_stream_.back();
  }
  void Reset() { @@RESET@@ }
  @@BIND@@
};
#define XE_GPU_REGISTER(address, type, name) constexpr uint32_t XE_GPU_REG_##name = address;
#include "xenia/gpu/register_table.inc"
#undef XE_GPU_REGISTER
struct SpirvShaderTranslator {
  enum { kConstantBufferFloatVertex, kConstantBufferFloatPixel,
         kConstantBufferBoolLoop, kConstantBufferFetch };
};
namespace cvars { bool halo_android_diagnostics; }
std::atomic<uint64_t> g_android_guest_frame_count{0};
struct Cache {
  unsigned writes = 0, last = 0, warmups = 0, invalid = 0;
  void TextureFetchConstantWritten(unsigned slot) { ++writes; last = slot; invalid |= 1u << slot; }
  void EndPostRestoreWarmup() { ++warmups; }
};
namespace xe {
template<typename T> T load_and_swap(const T* p) { return __builtin_bswap32(*p); }
struct RingBuffer {
  uint32_t data[4096] = {};
  uint32_t off = 0;
  uint32_t capacity() const { return sizeof(data); }
  uint32_t read_offset() const { return off; }
  uintptr_t read_ptr() const { return uintptr_t(data) + off; }
  void AdvanceRead(size_t count) { off = uint32_t((off + count) % capacity()); }
  template<typename T> T ReadAndSwap() {
    auto v = load_and_swap(reinterpret_cast<const T*>(read_ptr()));
    AdvanceRead(sizeof(T));
    return v;
  }
};
}
struct CommandProcessor {
  struct Registers { uint32_t values[0x5000] = {}; } regs;
  Registers* register_file_ = &regs;
  unsigned callbacks = 0;
  void WriteRegister(unsigned index, uint32_t value) {
    ++callbacks;
    if (index < 0x5000) regs.values[index] = value;
  }
};
struct VulkanCommandProcessor : CommandProcessor {
  bool frame_open_ = true;
  uint64_t current_float_constant_map_vertex_[4] = {};
  uint64_t current_float_constant_map_pixel_[4] = {};
  uint32_t current_constant_buffers_up_to_date_ = 15;
  Cache cache, *texture_cache_ = &cache, *pipeline_cache_ = &cache;
  void WriteRegister(uint32_t index, uint32_t value);
  void WriteRegistersFromMem(uint32_t index, uint32_t* data, uint32_t count);
  void WriteRegisterRangeFromRing(xe::RingBuffer* ring, uint32_t index, uint32_t count);
  void Swap(bool guest_output_refreshed) {
    @@SWAP@@
    }
  }
};
@@WRITE@@
struct VulkanShader {
  struct VulkanTranslation { bool is_valid() const { return true; } } translated;
  VulkanTranslation* GetTranslation(uint64_t) { return &translated; }
};
struct VulkanPipelineCache {
  struct Description {
    uint64_t vertex_shader_hash, pixel_shader_hash;
    uint64_t vertex_shader_modification = 0, pixel_shader_modification = 0;
    uint32_t render_pass_key = 0;
    bool operator<(const Description& rhs) const {
      return vertex_shader_hash < rhs.vertex_shader_hash;
    }
  };
  struct Entry { uint64_t last_used_sequence = 0; };
  std::map<Description, Entry> pipelines_;
  std::map<uint64_t, VulkanShader*> shaders_;
  std::deque<Description> storage_warmup_;
  std::atomic<size_t> creation_queue_size_{0};
  std::atomic<bool> post_restore_sync_active_{false};
  std::vector<uint64_t> compiled;
  void TryRecoverUnqueuedPipeline(std::pair<const Description, Entry>& pair,
                                  VulkanShader::VulkanTranslation* vs,
                                  VulkanShader::VulkanTranslation* ps,
                                  uint32_t mask, uint32_t pass, bool warmup) {
    if (!vs || bool(ps) != bool(pair.first.pixel_shader_hash) || !warmup ||
        mask || pass != pair.first.render_pass_key) std::abort();
    ++creation_queue_size_;
    compiled.push_back(pair.first.vertex_shader_hash);
  }
  void ProcessStoredPipelineWarmup();
};
@@WARMUP@@
int main() {
  unsigned failures = 0;
  auto check = [&](bool ok, const char* reason) {
    if (!ok && ++failures <= 6) std::printf("FAIL: %s\n", reason);
  };
  VulkanCommandProcessor cp;
  for (bool diagnostics : {false, true}) {
    cvars::halo_android_diagnostics = diagnostics;
    const auto before = g_android_guest_frame_count.load();
    cp.Swap(false);
    check(g_android_guest_frame_count == before, "counted a rejected refresh");
    cp.Swap(true);
    check(g_android_guest_frame_count == before + 1, "missed or double-counted a refresh");
  }
  check(cp.cache.warmups == 2, "post-restore warmup on failed refresh");
  for (unsigned reg = 0x4000; reg <= 0x4927; ++reg) {
    if (reg >= 0x48C0 && reg < 0x4900) continue;
    unsigned slot = ((reg - 0x4000) >> 2) & 255;
    unsigned mask = reg < 0x4400 ? 1 : reg < 0x4800 ? 2 : reg < 0x48C0 ? 8 : 4;
    auto map = reg < 0x4400 ? cp.current_float_constant_map_vertex_
                            : cp.current_float_constant_map_pixel_;
    map[slot >> 6] = uint64_t(1) << (slot & 63);
    for (uint32_t value : {0x80000000u, 0x7FC00001u, 0x7FC00002u, 0u}) {
      cp.current_constant_buffers_up_to_date_ = 15;
      cp.cache.writes = 0;
      cp.WriteRegister(reg, value);
      check(cp.regs.values[reg] == value, "changed constant not stored");
      check(cp.current_constant_buffers_up_to_date_ == (15u ^ mask), "wrong buffer dirtied");
      check(cp.cache.writes == (mask == 8) &&
            (mask != 8 || cp.cache.last == (reg - 0x4800) / 6), "wrong texture invalidated");
      cp.current_constant_buffers_up_to_date_ = 15;
      cp.WriteRegister(reg, value);
      check(cp.current_constant_buffers_up_to_date_ == 15, "unchanged constant dirtied buffer");
      check(cp.cache.writes == (mask == 8), "unchanged texture invalidated");
    }
    map[slot >> 6] = 0;
  }
  cp.current_constant_buffers_up_to_date_ = 15;
  cp.WriteRegister(0x4000, 1);
  cp.WriteRegister(0x4400, 1);
  check(cp.current_constant_buffers_up_to_date_ == 15, "unused float constant dirtied buffer");
  cp.callbacks = 0;
  for (unsigned reg : {XE_GPU_REG_SCRATCH_REG0, XE_GPU_REG_COHER_STATUS_HOST,
                       XE_GPU_REG_DC_LUT_RW_INDEX, 0x48C0u, 0xFFFFFFFFu}) {
    cp.WriteRegister(reg, 0);
    cp.WriteRegister(reg, 0);
  }
  check(cp.callbacks == 10, "lost a side effect or out-of-bounds check");
  xe::RingBuffer ring;
  for (uint32_t i = 0; i < 4096; ++i) ring.data[i] = 1 + i * 0x5ab5ad7u;
  for (uint32_t start : {0x3fffu, 0x4000u, 0x4001u, 0x40FCu, 0x43F8u, 0x4400u,
                         0x47FCu, 0x4800u, 0x4806u, 0x48BAu, 0x48BFu, 0x4900u}) {
    for (uint32_t count : {0u, 1u, 3u, 4u, 6u, 8u, 12u, 16u, 24u, 64u, 192u, 2048u}) {
      for (int mode = 0; mode < 3; ++mode) {
        VulkanCommandProcessor bulk, ref;
        for (auto* target : {&bulk, &ref}) {
          for (int i = 0; i < 4; ++i) {
            target->current_float_constant_map_vertex_[i] = 0x8000000000000001ull;
            target->current_float_constant_map_pixel_[i] = 0x4000000000000002ull;
          }
        }
        for (int repeat = 0; repeat < 3; ++repeat) {
          ring.off = mode == 2 ? ring.capacity() - 12 : 0;
          uint32_t origin = ring.off / 4;
          if (repeat == 2 && count) ring.data[(origin + count / 2) % 4096] ^= 1;
          ref.current_constant_buffers_up_to_date_ = bulk.current_constant_buffers_up_to_date_ = 15;
          ref.cache.invalid = bulk.cache.invalid = bulk.cache.writes = 0;
          for (uint32_t i = 0; i < count; ++i)
            ref.WriteRegister(start+i, __builtin_bswap32(ring.data[(origin+i) % 4096]));
          if (!mode) {
            bulk.WriteRegistersFromMem(start, ring.data, count);
          } else {
            bulk.WriteRegisterRangeFromRing(&ring, start, count);
            check(ring.off == ((origin + count) * 4) % ring.capacity(), "incorrect packet length");
          }
          check(!std::memcmp(&bulk.regs, &ref.regs, sizeof(ref.regs)), "wrong packet register data");
          check(bulk.current_constant_buffers_up_to_date_ == ref.current_constant_buffers_up_to_date_,
                "packet dirtied wrong shader stage");
          check(bulk.cache.invalid == ref.cache.invalid, "packet invalidated wrong texture slots");
          if (mode != 2 && start == 0x4800 && count && count % 6 == 0 && count <= 192) {
            check(bulk.cache.writes <= count / 6, "multiple invalidations per texture slot");
          }
        }
      }
    }
  }
  Recording recording;
  for (int pass = 0; pass < 2; ++pass) {
    recording.Reset();
    auto draw = [&](VkBuffer buffer, uint64_t offset, VkIndexType type, uint32_t count) {
      const auto first = recording.BindIndexBufferForDraw(buffer, offset, type, count);
      if (recording.command_stream_.empty()) {
        check(false, "new command buffer omitted the first bind");
        return;
      }
      const auto& bound = recording.command_stream_.back();
      const uint64_t stride = type == VK_INDEX_TYPE_UINT16 ? 2 : 4;
      check(bound.buffer == buffer && bound.index_type == type &&
            bound.offset + first * stride == offset, "index address or format changed");
      check(uint64_t(first) + count <= UINT32_MAX, "first index overflow");
    };
    for (uint32_t i = 0; i < 4096; ++i) {
      draw(7, uint64_t((i * 8011u) % 65536) * 2, VK_INDEX_TYPE_UINT16, 48);
    }
    check(recording.command_stream_.size() == 1, "redundant index buffer bindings");
    draw(7, 0, VK_INDEX_TYPE_UINT32, 12);
    draw(8, 0, VK_INDEX_TYPE_UINT32, 12);
    draw(8, 32, VK_INDEX_TYPE_UINT32, 3);
    check(recording.command_stream_.size() == 3, "did not track buffer/format changes");
    draw(8, uint64_t(UINT32_MAX) * 4, VK_INDEX_TYPE_UINT32, 3);
    draw(8, uint64_t(UINT32_MAX) * 8, VK_INDEX_TYPE_UINT32, 3);
    draw(7, 12, VK_INDEX_TYPE_UINT16, 6);
  }
  VulkanPipelineCache startup;
  VulkanShader shader;
  for (unsigned i = 1; i <= 1193; ++i) {
    VulkanPipelineCache::Description desc{i, i % 2, 1, 2, i};
    startup.storage_warmup_.push_back(desc);
    if (i != 3) startup.pipelines_[desc].last_used_sequence = i == 5 ? 1 : 0;
    if (i != 4) startup.shaders_[i] = &shader;
  }
  startup.creation_queue_size_ = 12;
  startup.ProcessStoredPipelineWarmup();
  check(startup.compiled.empty(), "disk cache displaced live compiles");
  startup.creation_queue_size_ = 0;
  startup.post_restore_sync_active_ = true;
  startup.ProcessStoredPipelineWarmup();
  check(startup.compiled.empty(), "warmup interfered with synchronous restore");
  startup.post_restore_sync_active_ = false;
  for (int batch = 0; batch < 1193 && !startup.storage_warmup_.empty(); ++batch) {
    startup.creation_queue_size_ = 0;
    startup.ProcessStoredPipelineWarmup();
    check(startup.creation_queue_size_ <= 4, "unbounded warmup batch");
  }
  check(startup.storage_warmup_.empty(), "didn't finish warming the cache");
  check(startup.compiled.size() == 1190, "recompiled or lost a cached pipeline");
  for (uint64_t i = 0; i < startup.compiled.size(); ++i) {
    check(startup.compiled[i] == i + (i < 2 ? 1 : 4), "compiled missing or active entry");
  }
  if (failures) { std::printf("%u failed checks\n", failures); return 1; }
  std::puts("PASS: refresh accounting, shader constants, special registers, index buffer reuse and deferred pipeline warmup");
}
'@
$cpp = Join-Path $OutputDirectory 'frame_work.cc'
$exe = Join-Path $OutputDirectory 'frame_work.exe'
$test = $test.Replace('@@SWAP@@', $swap).Replace('@@WRITE@@', $write)
$test = $test.Replace('@@WARMUP@@', $warmup)
[IO.File]::WriteAllText($cpp, $test.Replace('@@BIND@@', $bind).Replace('@@RESET@@', $reset))
& $Compiler '-std=c++17' '-O2' "-I$SourceRoot/src" $cpp '-o' $exe
if ($LASTEXITCODE) { throw 'Compiling Vulkan frame tests failed' }
& $exe
if ($LASTEXITCODE) { throw 'Vulkan frame tests failed' }
