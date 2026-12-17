/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_CPU_PPC_PPC_VMX_ESTIMATES_H_
#define XENIA_CPU_PPC_PPC_VMX_ESTIMATES_H_

#include <cmath>
#include <cstdint>
#include <cstring>

namespace xe::cpu::ppc {

// Native math calls can run with a different denormal mode than JIT code.
// Handle the VMX special cases by bits. For ordinary lanes the host library
// approximates the Xenon estimate, whose last bits are implementation-specific.
inline float VmxEstimateFromBits(uint32_t bits) {
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

inline float VmxLog2(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t magnitude = bits & 0x7FFFFFFF;
  if (magnitude < 0x00800000) {
    return VmxEstimateFromBits(0xFF800000);  // Both signed zeros give -inf.
  }
  if (magnitude > 0x7F800000) {
    return VmxEstimateFromBits(bits | 0x00400000);  // Quiet the input NaN.
  }
  if (bits >> 31) {
    return VmxEstimateFromBits(0x7FC00000);
  }
  return std::log2(value);
}

inline float VmxExp2(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t magnitude = bits & 0x7FFFFFFF;
  if (magnitude > 0x7F800000) {
    return VmxEstimateFromBits(bits | 0x00400000);
  }
  if (value < -126.0f) {
    return 0.0f;  // Flush subnormal results.
  }
  return std::exp2(value);
}

}  // namespace xe::cpu::ppc

#endif  // XENIA_CPU_PPC_PPC_VMX_ESTIMATES_H_
