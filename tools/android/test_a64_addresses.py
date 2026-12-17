"""Execute the AArch64 guest-address sequences on any host with Unicorn 2.

Requires Python 3, the unicorn package, a C++20 compiler and the Oaknut submodule.
Only the operand and host page-size inputs are stubbed. Oaknut emits real ARM64
code, which runs with a nonzero upper half in the emulated guest register.
"""

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

from unicorn import Uc, UC_ARCH_ARM64, UC_MODE_ARM
from unicorn.arm64_const import (UC_ARM64_REG_X0, UC_ARM64_REG_X9,
                                 UC_ARM64_REG_X28)


ROOT = Path(__file__).resolve().parents[2]
MEMBASE = 0x0000001200000000
MASK = 0xFFFFFFFF
GUESTS = (0, 1, 4, 0xFFF, 0x1000, 0x80000000, 0xDFFFF000, 0xDFFFFFFC,
          0xE0000000, 0xE0000004, 0xE1234567, 0xFFCFFFFC, 0xFFD00000, 0xFFFFF000,
          0xFFFFFFFC, MASK)
OFFSETS = (None, 0, 1, -1, 4, -4, 0xFFF, -0xFFF, 0x1000, -0x1000, 0x1001,
           0x7FFF, -0x8000, 0x20000000, -0x20000000, -0x80000000)


PREAMBLE = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <oaknut/oaknut.hpp>
using namespace oaknut;
using namespace oaknut::util;
#define assert_true assert
namespace xe::memory {
  unsigned granularity;
  unsigned allocation_granularity() { return granularity; }
}
struct A64Emitter : VectorCodeGenerator {
  using VectorCodeGenerator::VectorCodeGenerator;
  static XReg GetMembaseReg() { return X28; }
};
struct Operand {
  bool is_constant;
  uint32_t value;
  uint32_t constant() const { assert(is_constant); return value; }
  XReg reg() const { assert(!is_constant); return X9; }
};
"""

DRIVER = r"""
int main() {
  unsigned fixed, addr, has_offset, displacement, dest;
  while (std::scanf("%u%u%u%u%u%u", &xe::memory::granularity, &fixed, &addr,
                    &has_offset, &displacement, &dest) == 6) {
    std::vector<uint32_t> words;
    A64Emitter e(words);
    Operand guest{bool(fixed), addr};
    const auto out = dest == 0 ? W0 : dest == 1 ? W1 : dest == 3 ? W3 : W4;
    if (has_offset) {
      ComputeMemoryAddressOffset(e, guest, Operand{true, displacement}, out);
    } else {
      ComputeMemoryAddress(e, guest, out);
    }
    for (uint32_t word : words) std::printf("%08x", unsigned(word));
    std::puts("");
  }
}
"""


def emit(compiler, cases):
    source = (ROOT / "src/xenia/cpu/backend/a64/a64_seq_memory.cc").read_text()
    first = source.index("template <typename T>", source.index("kStvrSwapMask"))
    last = source.index("// ============", first)
    with tempfile.TemporaryDirectory() as temp:
        cpp = Path(temp) / "addresses.cc"
        exe = Path(temp) / "addresses.exe"
        cpp.write_text(PREAMBLE + source[first:last] + DRIVER)
        subprocess.run([compiler, "-std=c++20", "-I", ROOT / "third_party/oaknut/include",
                        cpp, "-o", exe], check=True)
        inputs = "".join(f"{page} {int(fixed)} {guest} {int(offset is not None)} "
                         f"{(offset or 0) & MASK} {dest}\n"
                         for page, fixed, guest, offset, dest in cases)
        result = subprocess.run([exe], input=inputs, text=True,
                                stdout=subprocess.PIPE, check=True)
    for line in result.stdout.splitlines():
        yield b"".join(struct.pack("<I", int(line[i:i+8], 16))
                       for i in range(0, len(line), 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="clang++")
    args = parser.parse_args()
    cases = [(page, fixed, guest, offset, dest)
             for page in (4096, 16384, 65536)
             for fixed in (False, True)
             for guest in GUESTS
             for offset in OFFSETS
             for dest in (0, 1, 3, 4)]
    programs = list(emit(args.compiler, cases))
    if len(programs) != len(cases) or not all(programs):
        raise RuntimeError("Missing ARM64 code")
    cpu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
    pc = 0x100000
    cpu.mem_map(pc, (sum(map(len, programs)) + 4095) & ~4095)
    cpu.mem_write(pc, b"".join(programs))
    bad_address = slow = 0
    counts = {}
    for case, program in zip(cases, programs):
        page, fixed, guest, offset, dest = case
        target = UC_ARM64_REG_X0 + dest
        cpu.reg_write(UC_ARM64_REG_X9, 0xDEADBEEF00000000 | guest)
        cpu.reg_write(UC_ARM64_REG_X28, MEMBASE)
        cpu.reg_write(target, 0xBAD)
        cpu.emu_start(pc, pc + len(program), count=len(program) // 4)
        pc += len(program)
        got = cpu.reg_read(target)
        # Memory::LookupHeap ends the 4 KB physical heap at 0xFFD00000.
        # Apply the host offset only after the 32-bit guest add wraps.
        address = (guest + (offset or 0)) & MASK
        if page > 4096 and 0xE0000000 <= address < 0xFFD00000:
            address += 4096
        if got != MEMBASE + address:
            if bad_address < 4:
                print(f"{case}: got {got:#x}, expected {MEMBASE + address:#x}")
            bad_address += 1
        if cpu.reg_read(UC_ARM64_REG_X28) != MEMBASE or (
                cpu.reg_read(UC_ARM64_REG_X9) != (0xDEADBEEF00000000 | guest)):
            raise RuntimeError(f"Clobbered input for {case}")
        if not fixed and page == 4096:
            count = len(program) // 4
            counts[offset] = count
            displacement = abs(offset or 0)
            if not displacement:
                slow += count > 1
            elif displacement <= 4095 or (displacement & ~0xFFF000) == 0:
                slow += count > 2
    print(f"4 KB host, register base, ARM64 instructions by offset: {counts}")
    print(f"{len(cases)} cases, {bad_address} wrong addresses, "
          f"{slow} excess instruction counts")
    return int(bool(bad_address or slow))


if __name__ == "__main__":
    raise SystemExit(main())
