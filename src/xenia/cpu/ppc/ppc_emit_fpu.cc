/*
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/cpu/ppc/ppc_emit-private.h"

#include "xenia/base/assert.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/ppc/ppc_hir_builder.h"

#include <stddef.h>

namespace xe {
namespace cpu {
namespace ppc {

// TODO(benvanik): remove when enums redefined.
using namespace xe::cpu::hir;

using xe::cpu::hir::RoundMode;
using xe::cpu::hir::Value;

namespace {

constexpr uint32_t kFX = 0x80000000u;
constexpr uint32_t kFEX = 0x40000000u;
constexpr uint32_t kVX = 0x20000000u;
constexpr uint32_t kVXSNAN = 0x01000000u;
constexpr uint32_t kVXISI = 0x00800000u;
constexpr uint32_t kVXIDI = 0x00400000u;
constexpr uint32_t kVXZDZ = 0x00200000u;
constexpr uint32_t kVXIMZ = 0x00100000u;
constexpr uint32_t kVXVC = 0x00080000u;
constexpr uint32_t kVXSQRT = 0x00000200u;
constexpr uint32_t kVXCVI = 0x00000100u;
constexpr uint32_t kInvalidCauses = 0x01F80700u;
constexpr uint32_t kExceptions = 0x1E000000u | kInvalidCauses;
constexpr uint32_t kEnables = 0xF8u;

Value* SummarizeExceptions(PPCHIRBuilder& f, Value* bits) {
  bits = f.And(bits, f.LoadConstantUint32(~(kFEX | kVX)));
  Value* invalid = f.IsTrue(f.And(bits, f.LoadConstantUint32(kInvalidCauses)));
  bits = f.Or(bits, f.Shl(f.ZeroExtend(invalid, INT32_TYPE), 29));
  // VX, OX, UX, ZX and XX are 22 positions above their enables.
  Value* enabled =
      f.And(f.And(f.Shr(bits, 22), bits), f.LoadConstantUint32(kEnables));
  return f.Or(bits, f.Shl(f.ZeroExtend(f.IsTrue(enabled), INT32_TYPE), 30));
}

Value* RaiseExceptions(PPCHIRBuilder& f, Value* bits, Value* raised) {
  // FX is sticky. Clearing FX without clearing an individual cause must
  // not re-raise FX until another exception bit transitions from 0 to 1.
  Value* newly_set = f.IsTrue(f.And(f.Not(bits), raised));
  bits =
      f.Or(f.Or(bits, raised), f.Shl(f.ZeroExtend(newly_set, INT32_TYPE), 31));
  return SummarizeExceptions(f, bits);
}

Value* Magnitude(PPCHIRBuilder& f, Value* v) {
  return f.And(f.Cast(v, INT64_TYPE), f.LoadConstantUint64(0x7FFFFFFFFFFFFFFF));
}

Value* IsSignalingNan(PPCHIRBuilder& f, Value* v) {
  auto* offset =
      f.Sub(Magnitude(f, v), f.LoadConstantUint64(0x7FF0000000000001ull));
  return f.CompareULT(offset, f.LoadConstantUint64(0x0007FFFFFFFFFFFFull));
}

Value* ResultClass(PPCHIRBuilder& f, Value* result, bool single) {
  // FPRF is C, <, >, =, ?. Classify by bits so a negative zero remains
  // distinct and single-precision subnormals widened to double are detected.
  auto* magnitude = Magnitude(f, result);
  auto* sign = f.Truncate(f.Shr(f.Cast(result, INT64_TYPE), 63), INT8_TYPE);
  auto* infinity = f.LoadConstantUint64(0x7FF0000000000000ull);
  auto* minimum = f.LoadConstantUint64(single ? 0x3810000000000000ull
                                              : 0x0010000000000000ull);
  auto* order =
      f.Select(sign, f.LoadConstantUint32(8), f.LoadConstantUint32(4));
  auto* flags =
      f.Or(order, f.ZeroExtend(f.CompareEQ(magnitude, infinity), INT32_TYPE));
  flags = f.Or(
      flags,
      f.Shl(f.ZeroExtend(f.CompareULT(magnitude, minimum), INT32_TYPE), 4));
  auto* zero =
      f.Select(sign, f.LoadConstantUint32(18), f.LoadConstantUint32(2));
  flags = f.Select(f.IsFalse(magnitude), zero, flags);
  return f.Select(f.CompareUGT(magnitude, infinity), f.LoadConstantUint32(17),
                  flags);
}

enum class FPOp { kAddSub, kMultiply, kDivide, kFma, kSqrt, kRound };

void BeginArithmetic(PPCHIRBuilder& f) {
  if (f.track_fp_status()) {
    f.ClearFPExceptions();
  }
}

void FinishArithmetic(PPCHIRBuilder& f, const InstrData& i, Value* result,
                      FPOp op, bool single, Value* a, Value* b = nullptr,
                      Value* c = nullptr) {
  f.StoreFPR(i.A.FRT, result);
  if (!f.track_fp_status()) {
    return;
  }
  Value* host = f.GetFPExceptions(result);
  auto* cause = f.LoadConstantUint32(kVXSNAN);
  switch (op) {
    case FPOp::kAddSub:
    case FPOp::kFma:
      cause = f.LoadConstantUint32(kVXISI);
      break;
    case FPOp::kMultiply:
      cause = f.LoadConstantUint32(kVXIMZ);
      break;
    case FPOp::kDivide:
      cause = f.Select(f.IsFalse(Magnitude(f, a)), f.LoadConstantUint32(kVXZDZ),
                       f.LoadConstantUint32(kVXIDI));
      break;
    case FPOp::kSqrt:
      cause = f.LoadConstantUint32(kVXSQRT);
      break;
    case FPOp::kRound:
      break;
  }
  if (op != FPOp::kRound) {
    Value* signaling = IsSignalingNan(f, a);
    if (b) signaling = f.Or(signaling, IsSignalingNan(f, b));
    if (c) signaling = f.Or(signaling, IsSignalingNan(f, c));
    cause = f.Select(signaling, f.LoadConstantUint32(kVXSNAN), cause);
  }
  auto* raised = f.Select(f.IsTrue(f.And(host, f.LoadConstantUint32(1))), cause,
                          f.LoadZeroInt32());
  if (op == FPOp::kFma) {
    // PowerPC reports zero times infinity even when the addend is a
    // quiet NaN (which can suppress the host invalid exception). If the
    // addend is signaling, both VXIMZ and VXSNAN must be recorded.
    auto* ma = Magnitude(f, a);
    auto* mc = Magnitude(f, c);
    auto* inf = f.LoadConstantUint64(0x7FF0000000000000ull);
    auto* invalid_product = f.Or(f.And(f.IsFalse(ma), f.CompareEQ(mc, inf)),
                                 f.And(f.IsFalse(mc), f.CompareEQ(ma, inf)));
    auto* product_causes =
        f.Select(IsSignalingNan(f, b), f.LoadConstantUint32(kVXIMZ | kVXSNAN),
                 f.LoadConstantUint32(kVXIMZ));
    raised = f.Select(invalid_product, product_causes, raised);
  }
  // Map host divide-by-zero, overflow, underflow, inexact to ZX, OX, UX, XX.
  raised = f.Or(raised, f.Shl(f.And(host, f.LoadConstantUint32(2)), 25));
  raised = f.Or(raised, f.Shl(f.And(host, f.LoadConstantUint32(4)), 26));
  raised = f.Or(raised, f.Shl(f.And(host, f.LoadConstantUint32(8)), 24));
  raised = f.Or(raised, f.Shl(f.And(host, f.LoadConstantUint32(16)), 21));
  Value* bits = f.And(f.LoadFPSCR(), f.LoadConstantUint32(~0x0007F000u));
  // FI reports inexact for this result. Host status lacks the FR direction.
  bits = f.Or(bits, f.Shl(f.And(host, f.LoadConstantUint32(16)), 13));
  bits = f.Or(bits, f.Shl(ResultClass(f, result, single), 12));
  f.StoreFPSCR(RaiseExceptions(f, bits, raised));
  if (i.A.Rc) {
    f.CopyFPSCRToCR1();
  }
}

}  // namespace

// Floating-point arithmetic (A-8)

int InstrEmit_faddx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* b = f.LoadFPR(i.A.FRB);
  Value* result = f.Add(a, b);
  FinishArithmetic(f, i, result, FPOp::kAddSub, false, a, b);
  return 0;
}

int InstrEmit_faddsx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* b = f.LoadFPR(i.A.FRB);
  Value* result = f.ToSingle(f.Add(a, b));
  FinishArithmetic(f, i, result, FPOp::kAddSub, true, a, b);
  return 0;
}

int InstrEmit_fdivx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* b = f.LoadFPR(i.A.FRB);
  Value* result = f.Div(a, b);
  FinishArithmetic(f, i, result, FPOp::kDivide, false, a, b);
  return 0;
}

int InstrEmit_fdivsx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* b = f.LoadFPR(i.A.FRB);
  Value* result = f.ToSingle(f.Div(a, b));
  FinishArithmetic(f, i, result, FPOp::kDivide, true, a, b);
  return 0;
}

int InstrEmit_fmulx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* b = f.LoadFPR(i.A.FRC);
  Value* result = f.Mul(a, b);
  FinishArithmetic(f, i, result, FPOp::kMultiply, false, a, b);
  return 0;
}

int InstrEmit_fmulsx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* b = f.LoadFPR(i.A.FRC);
  Value* result = f.ToSingle(f.Mul(a, b));
  FinishArithmetic(f, i, result, FPOp::kMultiply, true, a, b);
  return 0;
}

int InstrEmit_fsubx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* b = f.LoadFPR(i.A.FRB);
  Value* result = f.Sub(a, b);
  FinishArithmetic(f, i, result, FPOp::kAddSub, false, a, b);
  return 0;
}

int InstrEmit_fsubsx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* b = f.LoadFPR(i.A.FRB);
  Value* result = f.ToSingle(f.Sub(a, b));
  FinishArithmetic(f, i, result, FPOp::kAddSub, true, a, b);
  return 0;
}

// Estimate instructions don't raise XX for the inexact division used to
// implement them. Test the guest operand for special cases, including when
// the reciprocal square root is implemented by a lookup table.
static void FinishEstimate(PPCHIRBuilder& f, const InstrData& i, Value* source,
                           Value* result, bool square_root) {
  if (!f.track_fp_status()) {
    f.StoreFPR(i.A.FRT, result);
    return;
  }
  Value* bits = f.LoadFPSCR();
  auto* magnitude = Magnitude(f, source);
  auto* zero = f.IsFalse(magnitude);
  auto* ni = f.IsTrue(f.And(bits, f.LoadConstantUint32(4)));
  auto* tiny =
      f.CompareULT(magnitude, f.LoadConstantUint64(0x0010000000000000ull));
  zero = f.Or(zero, f.And(ni, tiny));
  auto* invalid = IsSignalingNan(f, source);
  auto* raised =
      f.Select(invalid, f.LoadConstantUint32(kVXSNAN), f.LoadZeroInt32());
  if (square_root) {
    auto* negative =
        f.CompareSLT(f.Cast(source, INT64_TYPE), f.LoadZeroInt64());
    auto* number =
        f.CompareULE(magnitude, f.LoadConstantUint64(0x7FF0000000000000ull));
    auto* bad_root = f.And(f.And(negative, number), f.IsFalse(zero));
    invalid = f.Or(invalid, bad_root);
    raised = f.Select(bad_root, f.LoadConstantUint32(kVXSQRT), raised);
  } else {
    auto* host = f.GetFPExceptions(result);
    raised = f.Or(raised, f.Shl(f.And(host, f.LoadConstantUint32(4)), 26));
    raised = f.Or(raised, f.Shl(f.And(host, f.LoadConstantUint32(8)), 24));
  }
  raised = f.Select(zero, f.LoadConstantUint32(0x04000000u), raised);
  // Enabled invalid and zero-divide exceptions leave FRT and FPRF unchanged.
  auto* ve = f.IsTrue(f.And(bits, f.LoadConstantUint32(0x80)));
  auto* ze = f.IsTrue(f.And(bits, f.LoadConstantUint32(0x10)));
  auto* suppress = f.Or(f.And(ve, invalid), f.And(ze, zero));
  f.StoreFPR(i.A.FRT, f.Select(suppress, f.LoadFPR(i.A.FRT), result));
  auto* classified = f.Or(f.And(bits, f.LoadConstantUint32(~0x0007F000u)),
                          f.Shl(ResultClass(f, result, !square_root), 12));
  f.StoreFPSCR(
      RaiseExceptions(f, f.Select(suppress, bits, classified), raised));
  if (i.A.Rc) {
    f.CopyFPSCRToCR1();
  }
}

int InstrEmit_fresx(PPCHIRBuilder& f, const InstrData& i) {
  // FRB is double. Rounding it first can turn a large finite number into
  // infinity even when its reciprocal fits into a single-precision result.
  BeginArithmetic(f);
  auto* source = f.LoadFPR(i.A.FRB);
  auto* result =
      f.Convert(f.Convert(f.Recip(source), FLOAT32_TYPE), FLOAT64_TYPE);
  FinishEstimate(f, i, source, result, false);
  return 0;
}

int InstrEmit_frsqrtex(PPCHIRBuilder& f, const InstrData& i) {
  auto* source = f.LoadFPR(i.A.FRB);
  FinishEstimate(f, i, source, f.RSqrt(source), true);
  return 0;
}

int InstrEmit_fselx(PPCHIRBuilder& f, const InstrData& i) {
  // if (frA) >= 0.0
  // then frD <- (frC)
  // else frD <- (frB)
  Value* ge = f.CompareSGE(f.LoadFPR(i.A.FRA), f.LoadZeroFloat64());
  Value* v = f.Select(ge, f.LoadFPR(i.A.FRC), f.LoadFPR(i.A.FRB));
  f.StoreFPR(i.A.FRT, v);
  if (i.A.Rc) {
    f.CopyFPSCRToCR1();
  }
  return 0;
}

static int InstrEmit_fsqrt(PPCHIRBuilder& f, const InstrData& i, bool single) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRB);
  Value* v = f.Sqrt(a);
  if (single) {
    v = f.ToSingle(v);
  }
  FinishArithmetic(f, i, v, FPOp::kSqrt, single, a);
  return 0;
}

int InstrEmit_fsqrtx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fsqrt(f, i, false);
}

int InstrEmit_fsqrtsx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fsqrt(f, i, true);
}

// Floating-point multiply-add (A-9)

static int InstrEmit_fma(PPCHIRBuilder& f, const InstrData& i, bool subtract,
                         bool negate, bool single) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.A.FRA);
  Value* c = f.LoadFPR(i.A.FRC);
  Value* b = f.LoadFPR(i.A.FRB);
  const uint32_t flags = negate ? ARITHMETIC_NEGATE_RESULT : 0;
  Value* v = subtract ? f.MulSub(a, c, b, flags) : f.MulAdd(a, c, b, flags);
  if (single) {
    v = f.ToSingle(v);
  }
  FinishArithmetic(f, i, v, FPOp::kFma, single, a, b, c);
  return 0;
}

int InstrEmit_fmaddx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fma(f, i, false, false, false);
}

int InstrEmit_fmaddsx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fma(f, i, false, false, true);
}

int InstrEmit_fmsubx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fma(f, i, true, false, false);
}

int InstrEmit_fmsubsx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fma(f, i, true, false, true);
}

int InstrEmit_fnmaddx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fma(f, i, false, true, false);
}

int InstrEmit_fnmaddsx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fma(f, i, false, true, true);
}

int InstrEmit_fnmsubx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fma(f, i, true, true, false);
}

int InstrEmit_fnmsubsx(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fma(f, i, true, true, true);
}

// Floating-point rounding and conversion (A-10)

int InstrEmit_fcfidx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  auto* source = f.LoadFPR(i.X.RB);
  auto* value = f.Convert(f.Cast(source, INT64_TYPE), FLOAT64_TYPE);
  FinishArithmetic(f, i, value, FPOp::kRound, false, source);
  return 0;
}

static int EmitConvertToInteger(PPCHIRBuilder& f, const InstrData& i, bool word,
                                RoundMode round_mode) {
  auto* source = f.LoadFPR(i.X.RB);
  auto* integer = f.Convert(source, word ? INT32_TYPE : INT64_TYPE, round_mode);
  if (word) {
    integer = f.SignExtend(integer, INT64_TYPE);
  }
  // ARM returns zero for a NaN. Xenon returns the most negative integer,
  // sign-extending word results in the floating-point register as usual.
  auto* indefinite = f.LoadConstantUint64(word ? 0xFFFFFFFF80000000ull
                                               : 0x8000000000000000ull);
  auto* nan = f.IsNan(source);
  integer = f.Select(nan, indefinite, integer);
  auto* result = f.Cast(integer, FLOAT64_TYPE);
  f.StoreFPR(i.X.RT, result);
  if (!f.track_fp_status()) {
    return 0;
  }
  Value* invalid;
  if (word) {
    // Compare with a wider conversion in the same rounding mode. This also
    // handles fractional values next to INT32_MIN/MAX on hosts that saturate
    // without raising the invalid exception.
    auto* wide = f.Convert(source, INT64_TYPE, round_mode);
    invalid = f.Or(nan, f.CompareNE(wide, integer));
  } else {
    // At the 64-bit bounds a double has no fractional bits. Include NaNs
    // and both infinities, but allow exactly -2^63. Some ARM translation
    // layers saturate this conversion without reporting a host exception.
    auto* limit = f.LoadConstantUint64(0x43E0000000000000ull);
    invalid = f.Or(f.CompareUGT(Magnitude(f, source), limit),
                   f.CompareEQ(f.Cast(source, INT64_TYPE), limit));
  }
  // Any valid conversion of a double to an integer round-trips exactly to
  // the rounded value. Compare magnitudes so -0 converts without inexact.
  auto* rounded = Magnitude(f, f.Convert(integer, FLOAT64_TYPE));
  auto* input = Magnitude(f, source);
  auto* inexact = f.And(f.IsFalse(invalid), f.CompareNE(rounded, input));
  auto* causes = f.Select(IsSignalingNan(f, source),
                          f.LoadConstantUint32(kVXCVI | kVXSNAN),
                          f.LoadConstantUint32(kVXCVI));
  auto* raised =
      f.Select(invalid, causes, f.Shl(f.ZeroExtend(inexact, INT32_TYPE), 25));
  // A fractional double can only round to an exactly representable integer.
  // FR indicates rounding away from zero. Neither FR nor FI survives invalid.
  auto* rounded_up = f.And(inexact, f.CompareUGT(rounded, input));
  auto* bits = f.And(f.LoadFPSCR(), f.LoadConstantUint32(~0x00060000u));
  bits = f.Or(bits, f.Shl(f.ZeroExtend(inexact, INT32_TYPE), 17));
  bits = f.Or(bits, f.Shl(f.ZeroExtend(rounded_up, INT32_TYPE), 18));
  f.StoreFPSCR(RaiseExceptions(f, bits, raised));
  if (i.X.Rc) {
    f.CopyFPSCRToCR1();
  }
  return 0;
}

int InstrEmit_fctidx(PPCHIRBuilder& f, const InstrData& i) {
  return EmitConvertToInteger(f, i, false, ROUND_DYNAMIC);
}

int InstrEmit_fctidzx(PPCHIRBuilder& f, const InstrData& i) {
  return EmitConvertToInteger(f, i, false, ROUND_TO_ZERO);
}

int InstrEmit_fctiwx(PPCHIRBuilder& f, const InstrData& i) {
  return EmitConvertToInteger(f, i, true, ROUND_DYNAMIC);
}

int InstrEmit_fctiwzx(PPCHIRBuilder& f, const InstrData& i) {
  return EmitConvertToInteger(f, i, true, ROUND_TO_ZERO);
}

int InstrEmit_frspx(PPCHIRBuilder& f, const InstrData& i) {
  BeginArithmetic(f);
  Value* a = f.LoadFPR(i.X.RB);
  Value* v = f.Convert(a, FLOAT32_TYPE, ROUND_DYNAMIC);
  v = f.Convert(v, FLOAT64_TYPE);
  FinishArithmetic(f, i, v, FPOp::kRound, true, a);
  return 0;
}

// Floating-point compare (A-11)

int InstrEmit_fcmpx_(PPCHIRBuilder& f, const InstrData& i, bool ordered) {
  // if (FRA) is a NaN or (FRB) is a NaN then
  //   c <- 0b0001
  // else if (FRA) < (FRB) then
  //   c <- 0b1000
  // else if (FRA) > (FRB) then
  //   c <- 0b0100
  // else {
  //   c <- 0b0010
  // }
  // FPCC <- c
  // CR[4*BF:4*BF+3] <- c
  // if (FRA) is an SNaN or (FRB) is an SNaN then
  //   VXSNAN <- 1

  const uint32_t crf = i.X.RT >> 2;
  Value* ra = f.LoadFPR(i.X.RA);
  Value* rb = f.LoadFPR(i.X.RB);

  Value* nan = f.Or(f.IsNan(ra), f.IsNan(rb));
  f.StoreContext(offsetof(PPCContext, cr0) + (4 * crf) + 3, nan);
  Value* not_nan = f.Xor(nan, f.LoadConstantInt8(0x01));

  Value* lt = f.And(not_nan, f.CompareSLT(ra, rb));
  f.StoreContext(offsetof(PPCContext, cr0) + (4 * crf) + 0, lt);
  Value* gt = f.And(not_nan, f.CompareSGT(ra, rb));
  f.StoreContext(offsetof(PPCContext, cr0) + (4 * crf) + 1, gt);
  Value* eq = f.And(not_nan, f.CompareEQ(ra, rb));
  f.StoreContext(offsetof(PPCContext, cr0) + (4 * crf) + 2, eq);

  if (f.track_fp_status()) {
    auto* fpcc = f.Or(f.Shl(f.ZeroExtend(lt, INT32_TYPE), 15),
                      f.Shl(f.ZeroExtend(gt, INT32_TYPE), 14));
    fpcc = f.Or(fpcc, f.Shl(f.ZeroExtend(eq, INT32_TYPE), 13));
    fpcc = f.Or(fpcc, f.Shl(f.ZeroExtend(nan, INT32_TYPE), 12));
    auto* bits =
        f.Or(f.And(f.LoadFPSCR(), f.LoadConstantUint32(~0xF000u)), fpcc);
    auto* signaling = f.Or(IsSignalingNan(f, ra), IsSignalingNan(f, rb));
    auto* raised =
        f.Select(signaling, f.LoadConstantUint32(kVXSNAN), f.LoadZeroInt32());
    if (ordered) {
      // For an SNaN, the ordered comparison raises VXVC only if VE is off.
      auto* enabled = f.IsTrue(f.And(bits, f.LoadConstantUint32(0x80)));
      auto* invalid = f.And(nan, f.IsFalse(f.And(signaling, enabled)));
      raised = f.Or(raised, f.Select(invalid, f.LoadConstantUint32(kVXVC),
                                     f.LoadZeroInt32()));
    }
    f.StoreFPSCR(RaiseExceptions(f, bits, raised));
  }
  return 0;
}
int InstrEmit_fcmpo(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fcmpx_(f, i, true);
}
int InstrEmit_fcmpu(PPCHIRBuilder& f, const InstrData& i) {
  return InstrEmit_fcmpx_(f, i, false);
}

// Floating-point status and control register.

namespace {

// PowerPC numbers the most significant bit zero. VX and FEX are summaries,
// never directly writable. FX is sticky, but mtfsf/mtfsfi can set it directly
// without raising it as a side effect of changing another field.
void WriteFPSCR(PPCHIRBuilder& f, Value* source, uint32_t mask, bool record,
                bool raise_fx = false) {
  mask &= ~(kFEX | kVX);
  if (mask) {
    Value* old = f.LoadFPSCR();
    Value* bits = f.Or(f.And(old, f.LoadConstantUint32(~mask)),
                       f.And(source, f.LoadConstantUint32(mask)));
    if (raise_fx && (mask & kExceptions)) {
      // mtfsb1 targets exactly one bit. Only a new exception raises FX.
      Value* newly_set = f.IsFalse(f.And(old, f.LoadConstantUint32(mask)));
      bits = f.Or(bits, f.Shl(f.ZeroExtend(newly_set, INT32_TYPE), 31));
    }
    if (mask & (kExceptions | kEnables)) {
      bits = SummarizeExceptions(f, bits);
    }
    f.StoreFPSCR(bits);
    if (mask & 7) {
      f.SetRoundingMode(f.And(bits, f.LoadConstantUint32(7)));
    }
  }
  if (record) {
    f.CopyFPSCRToCR1();
  }
}

}  // namespace

int InstrEmit_mcrfs(PPCHIRBuilder& f, const InstrData& i) {
  const uint32_t crfd = i.X.RT >> 2;
  const uint32_t shift = 4 * (7 - (i.X.RA >> 2));
  Value* field = f.And(f.Shr(f.LoadFPSCR(), shift), f.LoadConstantUint32(15));
  f.StoreCR(crfd, f.Shl(f.ZeroExtend(field, INT64_TYPE), 4 * (7 - crfd)));
  // Transfer the original value, then clear just the exception bits.
  WriteFPSCR(f, f.LoadZeroInt32(), (0xFu << shift) & (kExceptions | kFX),
             false);
  return 0;
}

int InstrEmit_mffsx(PPCHIRBuilder& f, const InstrData& i) {
  Value* v = f.Cast(f.ZeroExtend(f.LoadFPSCR(), INT64_TYPE), FLOAT64_TYPE);
  f.StoreFPR(i.X.RT, v);
  if (i.X.Rc) {
    f.CopyFPSCRToCR1();
  }
  return 0;
}

int InstrEmit_mtfsb0x(PPCHIRBuilder& f, const InstrData& i) {
  WriteFPSCR(f, f.LoadZeroInt32(), 0x80000000u >> i.X.RT, i.X.Rc);
  return 0;
}

int InstrEmit_mtfsb1x(PPCHIRBuilder& f, const InstrData& i) {
  const uint32_t bit = 0x80000000u >> i.X.RT;
  WriteFPSCR(f, f.LoadConstantUint32(bit), bit, i.X.Rc, true);
  return 0;
}

int InstrEmit_mtfsfx(PPCHIRBuilder& f, const InstrData& i) {
  // FM bit 7 selects the highest nibble, bit 0 the lowest.
  const uint32_t fields = i.XFL.L ? 0xFF : i.XFL.FM;
  uint32_t mask = 0;
  for (uint32_t j = 0; j < 8; ++j) {
    if (fields & (1u << j)) {
      mask |= 0xFu << (4 * j);
    }
  }
  auto* bits = f.Truncate(f.Cast(f.LoadFPR(i.XFL.RB), INT64_TYPE), INT32_TYPE);
  WriteFPSCR(f, bits, mask, i.XFL.Rc);
  return 0;
}

int InstrEmit_mtfsfix(PPCHIRBuilder& f, const InstrData& i) {
  const uint32_t shift = 28 - (i.X.RT & 28);
  // U occupies the high four bits of the X-format RB field.
  const uint32_t value = (uint32_t(i.X.RB) >> 1) << shift;
  WriteFPSCR(f, f.LoadConstantUint32(value), 0xFu << shift, i.X.Rc);
  return 0;
}

// Moves and sign changes copy the summary to CR1 only in record form.
int InstrEmit_fabsx(PPCHIRBuilder& f, const InstrData& i) {
  f.StoreFPR(i.X.RT, f.Abs(f.LoadFPR(i.X.RB)));
  if (i.X.Rc) {
    f.CopyFPSCRToCR1();
  }
  return 0;
}

int InstrEmit_fmrx(PPCHIRBuilder& f, const InstrData& i) {
  f.StoreFPR(i.X.RT, f.LoadFPR(i.X.RB));
  if (i.X.Rc) {
    f.CopyFPSCRToCR1();
  }
  return 0;
}

int InstrEmit_fnabsx(PPCHIRBuilder& f, const InstrData& i) {
  f.StoreFPR(i.X.RT, f.Neg(f.Abs(f.LoadFPR(i.X.RB))));
  if (i.X.Rc) {
    f.CopyFPSCRToCR1();
  }
  return 0;
}

int InstrEmit_fnegx(PPCHIRBuilder& f, const InstrData& i) {
  f.StoreFPR(i.X.RT, f.Neg(f.LoadFPR(i.X.RB)));
  if (i.X.Rc) {
    f.CopyFPSCRToCR1();
  }
  return 0;
}

void RegisterEmitCategoryFPU() {
  XEREGISTERINSTR(faddx);
  XEREGISTERINSTR(faddsx);
  XEREGISTERINSTR(fdivx);
  XEREGISTERINSTR(fdivsx);
  XEREGISTERINSTR(fmulx);
  XEREGISTERINSTR(fmulsx);
  XEREGISTERINSTR(fresx);
  XEREGISTERINSTR(frsqrtex);
  XEREGISTERINSTR(fsubx);
  XEREGISTERINSTR(fsubsx);
  XEREGISTERINSTR(fselx);
  XEREGISTERINSTR(fsqrtx);
  XEREGISTERINSTR(fsqrtsx);
  XEREGISTERINSTR(fmaddx);
  XEREGISTERINSTR(fmaddsx);
  XEREGISTERINSTR(fmsubx);
  XEREGISTERINSTR(fmsubsx);
  XEREGISTERINSTR(fnmaddx);
  XEREGISTERINSTR(fnmaddsx);
  XEREGISTERINSTR(fnmsubx);
  XEREGISTERINSTR(fnmsubsx);
  XEREGISTERINSTR(fcfidx);
  XEREGISTERINSTR(fctidx);
  XEREGISTERINSTR(fctidzx);
  XEREGISTERINSTR(fctiwx);
  XEREGISTERINSTR(fctiwzx);
  XEREGISTERINSTR(frspx);
  XEREGISTERINSTR(fcmpo);
  XEREGISTERINSTR(fcmpu);
  XEREGISTERINSTR(mcrfs);
  XEREGISTERINSTR(mffsx);
  XEREGISTERINSTR(mtfsb0x);
  XEREGISTERINSTR(mtfsb1x);
  XEREGISTERINSTR(mtfsfx);
  XEREGISTERINSTR(mtfsfix);
  XEREGISTERINSTR(fabsx);
  XEREGISTERINSTR(fmrx);
  XEREGISTERINSTR(fnabsx);
  XEREGISTERINSTR(fnegx);
}

}  // namespace ppc
}  // namespace cpu
}  // namespace xe
