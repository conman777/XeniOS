"""Verify the packaged 64-bit Android libraries use 16 KiB ELF load alignment.

Run against the actual APK, including optional driver helper libraries.
Compressed entries are extracted at installation. For uncompressed libraries
also check their data offsets within the APK.
"""

import argparse
import struct
import zipfile


PAGE = 16384


def verify(apk):
    errors = []
    with zipfile.ZipFile(apk) as package, open(apk, "rb") as raw:
        libraries = [entry for entry in package.infolist()
                     if entry.filename.startswith("lib/") and entry.filename.endswith(".so")]
        if not libraries:
            raise ValueError("Missing native libraries")
        for entry in libraries:
            name = entry.filename
            data = package.read(entry)
            if data[:6] != b"\x7fELF\x02\x01":
                errors.append(f"{name}: expected little-endian 64-bit ELF")
                continue
            phoff, = struct.unpack_from("<Q", data, 32)
            stride, count = struct.unpack_from("<HH", data, 54)
            loads = []
            relro = []
            for index in range(count):
                kind, _, offset, vaddr, _, _, size, alignment = struct.unpack_from(
                    "<IIQQQQQQ", data, phoff + index * stride)
                if kind == 0x6474E552:  # PT_GNU_RELRO
                    relro.append((vaddr, vaddr + size))
                if kind != 1:  # PT_LOAD
                    continue
                loads.append((vaddr & -4096, (vaddr + size + 4095) & -4096))
                if alignment < PAGE or alignment % PAGE or (vaddr - offset) % PAGE:
                    errors.append(f"{name}: segment {index} is not 16 KiB aligned")
            if not loads:
                errors.append(f"{name}: no loadable segments")
            # With r25, rounding RELRO up to 16 KiB can leave a hole on 4 KiB
            # kernels. The dynamic linker must be able to protect the full span.
            for begin, end in relro:
                covered = begin
                for start, stop in sorted(loads):
                    if start <= covered:
                        covered = max(covered, stop)
                if covered < end:
                    errors.append(f"{name}: RELRO spans unmapped 4 KiB pages")
            if entry.compress_type == zipfile.ZIP_STORED:
                raw.seek(entry.header_offset + 26)
                name_len, extra_len = struct.unpack("<HH", raw.read(4))
                if (entry.header_offset + 30 + name_len + extra_len) % PAGE:
                    errors.append(f"{name}: uncompressed library is misaligned in APK")
    for error in errors:
        print(error)
    print(f"{len(libraries)} libraries checked, {len(errors)} alignment errors")
    return int(bool(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk")
    raise SystemExit(verify(parser.parse_args().apk))
