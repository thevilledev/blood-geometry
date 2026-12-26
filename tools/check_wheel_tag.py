#!/usr/bin/env python3
"""Checks that a wheel's tag is true for the shared library inside it.

    python tools/check_wheel_tag.py python/dist/*.whl

For each wheel: the tag is `py3-none-<platform>`; there is exactly one native library; on
Linux the `manylinux_X_Y` tag is at least the newest glibc the library needs, the library
links only against libc, and the architecture matches; the licence files are included.
Uses only the standard library, so it can run anywhere.
"""

from __future__ import annotations

import re
import struct
import sys
import zipfile

ELF_MACHINES = {62: "x86_64", 183: "aarch64"}
MACHO_ARM64 = 0x0100000C
#: Libraries every manylinux system has; a wheel may need these and nothing else.
ALLOWED_NEEDED = re.compile(rb"^(libc|libm|libdl|libpthread|librt|ld-linux[-\w]*)\.so[.\d]*$")


def glibc_needed(data: bytes) -> tuple[int, int]:
    versions = [(int(a), int(b)) for a, b in re.findall(rb"GLIBC_(\d+)\.(\d+)", data)]
    return max(versions, default=(0, 0))


def needed_libraries(data: bytes) -> list[bytes]:
    """Names that look like shared library dependencies in the ELF string table."""
    return sorted(set(re.findall(rb"\x00((?:lib|ld-)[\w+.-]+\.so(?:\.\d+)*)(?=\x00)", data)))


def check(path: str) -> list[str]:
    problems = []
    name = path.rsplit("/", 1)[-1]
    match = re.fullmatch(r"blood_geometry-([^-]+)-py3-none-(.+)\.whl", name)
    if not match:
        return [f"{name}: the tag is not py3-none-<platform>"]
    platform = match.group(2)
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        libs = [n for n in names if re.search(r"\.(so|dylib)(\.\d+)*$", n)]
        if len(libs) != 1:
            return [f"{name}: expected one native library, found {libs}"]
        data = wheel.read(libs[0])
        for wanted in ("_licenses/LICENSE", "_licenses/THIRD-PARTY-NOTICES.md", "_licenses/blood/LICENSE", "py.typed"):
            if not any(n.endswith(wanted) for n in names):
                problems.append(f"{name}: {wanted} is missing")

    if data[:4] == b"\x7fELF":
        machine = ELF_MACHINES.get(struct.unpack_from("<H", data, 18)[0], "unknown")
        tag = re.fullmatch(r"manylinux_(\d+)_(\d+)_(\w+)", platform)
        if not tag:
            problems.append(f"{name}: a Linux wheel needs a manylinux_X_Y tag, not {platform} (run auditwheel repair)")
        else:
            claimed = (int(tag.group(1)), int(tag.group(2)))
            needs = glibc_needed(data)
            if needs > claimed:
                problems.append(f"{name}: tagged for glibc {claimed[0]}.{claimed[1]} but the library needs {needs[0]}.{needs[1]}")
            if tag.group(3) != machine:
                problems.append(f"{name}: tagged {tag.group(3)} but the library is {machine}")
            print(f"{name}: needs glibc {needs[0]}.{needs[1]}, {machine}")
        for lib in needed_libraries(data):
            if not ALLOWED_NEEDED.match(lib):
                problems.append(f"{name}: the library depends on {lib.decode()}, which a manylinux system may lack")
    elif struct.unpack_from("<I", data, 0)[0] == 0xFEEDFACF:
        if struct.unpack_from("<I", data, 4)[0] != MACHO_ARM64:
            problems.append(f"{name}: the library is not arm64")
        if not re.fullmatch(r"macosx_(1[5-9]|[2-9]\d)_\d+_arm64", platform):
            problems.append(f"{name}: a macOS wheel must be tagged macosx_15_0_arm64 or newer, not {platform}")
        print(f"{name}: Mach-O arm64")
    else:
        problems.append(f"{name}: {libs[0]} is neither ELF nor 64-bit Mach-O")
    return problems


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    problems = [p for path in sys.argv[1:] for p in check(path)]
    for problem in problems:
        print("error:", problem, file=sys.stderr)
    if not problems:
        print("ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
