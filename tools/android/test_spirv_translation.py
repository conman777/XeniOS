"""Validate newly translated shaders with the Windows xe-spirv-offline harness.

The built-in programs are synthetic Xenos microcode. Pass dump directories
to also translate each recorded variant from its matching native-endian ucode.
"""

import argparse
import concurrent.futures
import pathlib
import re
import struct
import subprocess
import tempfile


def programs(temp, dumps):
    # EXEC_END at instruction 1, count 1, followed by NOP. The single ALU
    # instruction exports max(c0, c0) to oPos (62) or oC0 (0). The pixel
    # modification enables RT0 with both premultiplication factors set to One.
    # Expected pixel shader interface is (sample mask, alpha test, FragCoord).
    for stage, dest, modification, expected in (
        ("vert", 62, "0000000000000000", None),
        ("frag", 0, "0842000000000000", (True, True, True)),    # Dynamic coverage
        ("frag", 0, "0842400000000000", (False, False, False)), # Early depth
        ("frag", 0, "0842800000000000", (False, True, False)),  # Alpha test only
        ("frag", 0, "0843000000000000", (False, False, False)), # No coverage
        ("frag", 1, "1042000000000000", (False, False, False)), # Writes RT1 only
    ):
        path = temp / f"minimal_{dest}.{stage}"
        path.write_bytes(struct.pack("<6I", 0x1001, 0x2000, 0,
                                     0xF8000 | dest, 0, 0x02000000))
        yield path, modification, expected

    seen = set()
    for folder in dumps:
        found = False
        for path in sorted(folder.glob("shader_*.vulkan.bin.*")):
            match = re.fullmatch(r"shader_([0-9A-F]+)_([0-9A-F]+)\.vulkan\.bin\.(vert|frag)",
                                 path.name)
            if not match:
                continue
            found = True
            if match.groups() in seen:
                continue
            seen.add(match.groups())
            key, modification, stage = match.groups()
            source = folder / f"shader_{key}.ucode.bin.{stage}"
            if not source.is_file():
                raise FileNotFoundError(source)
            yield source.resolve(), modification, None
        if not found:
            raise ValueError(f"No Vulkan shader dump variants in {folder}")


def pixel_features(data):
    # Inspect the validated module. OpDecorate BuiltIn uses decoration 11.
    words = struct.unpack(f"<{len(data) // 4}I", data)
    builtins = set()
    has_kill = False
    offset = 5
    while offset < len(words):
        count, opcode = divmod(words[offset], 65536)
        if not count or offset + count > len(words):
            raise ValueError("Invalid SPIR-V instruction length")
        if opcode == 71 and words[offset + 2] == 11:
            builtins.add(words[offset + 3])
        if opcode == 252:  # OpKill
            has_kill = True
        offset += count
    return 20 in builtins, has_kill, 15 in builtins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--translator", type=pathlib.Path, required=True)
    parser.add_argument("--validator", default="spirv-val")
    parser.add_argument("--spirv14", action="store_true")
    parser.add_argument("dumps", nargs="*", type=pathlib.Path)
    args = parser.parse_args()
    translator = args.translator.resolve(strict=True)
    target = "vulkan1.1spv1.4" if args.spirv14 else "vulkan1.0"
    with tempfile.TemporaryDirectory(prefix="xenios-spirv-") as temp:
        root = pathlib.Path(temp)

        def check(case):
            path, mod, expected = case
            output = root / f"{path.name}.{mod}.spv"
            cmd = [str(translator), f"--in={path}", f"--out={output}",
                   f"--modification={mod}", "--spirv_structurize_forward_jumps_nested=true",
                   "--spirv_guest_zero_multiply_nan_to_zero=true",
                   "--spirv_guest_zero_multiply_fast=true",
                   "--spirv_fast_finite_zero_multiply=true",
                   "--spirv_shared_memory_batched_fetch=true",
                   "--spirv_specialize_texture_sign=true", "--spirv_memexport_function=true",
                   "--spirv_specialize_memexport=true",
                   "--spirv_reduce_transcendental_precision=false"]
            if args.spirv14:
                cmd.append("--spirv14=true")
            for invocation in (cmd, [args.validator, "--target-env", target, str(output)]):
                result = subprocess.run(invocation, cwd=root, capture_output=True,
                                        text=True, timeout=60)
                if result.returncode:
                    return f"{output.name}\n{result.stdout}{result.stderr}"
            data = output.read_bytes()
            magic, version = struct.unpack_from("<II", data)
            if magic != 0x07230203 or version != (0x10400 if args.spirv14 else 0x10000):
                return f"{output.name} has the wrong SPIR-V header"
            if expected is not None:
                actual = pixel_features(data)
                if actual != expected:
                    return f"{output.name}: mask, kill, FragCoord = {actual}, expected {expected}"
            return None

        cases = list(programs(root, args.dumps))
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            errors = [e for e in pool.map(check, cases) if e]
        print(f"{target}: {len(cases) - len(errors)}/{len(cases)} valid shaders")
        for error in errors[:5]:
            print(error)
        return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
