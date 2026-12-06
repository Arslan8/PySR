"""Compile an upstream translation unit and bind a thin native ABI adapter."""

import ctypes as ct
import subprocess
from pathlib import Path

from run import SOURCE_REV, git


def compile_library(source, out, implementation, wrapper, *, extra_flags=()):
    if git(source, "rev-parse", "HEAD") != SOURCE_REV or git(
        source, "status", "--porcelain", "--", "libraries"
    ):
        raise ValueError("unexpected ArduPilot source")
    out.mkdir(parents=True, exist_ok=True)
    paths = source / "libraries"
    flags = [
        "g++",
        "-std=gnu++17",
        "-O2",
        "-ffp-contract=off",
        "-fPIC",
        "-ffunction-sections",
        "-fdata-sections",
        "-D__AP_LINE__=__LINE__",
        "-DCONFIG_HAL_BOARD=3",
        "-DCONFIG_HAL_BOARD_SUBTYPE=-1",
        f"-I{paths}",
        *extra_flags,
    ]
    objects = []
    units = (
        (implementation,) if isinstance(implementation, (str, Path)) else implementation
    )
    for index, unit in enumerate(units or ()):
        obj = out / ("implementation.o" if index == 0 else f"implementation-{index}.o")
        subprocess.run(
            [*flags, "-fvisibility=hidden", "-c", paths / unit, "-o", obj],
            check=True,
        )
        objects.append(obj)
    lib = out / "functions.so"
    subprocess.run(
        [
            *flags,
            "-shared",
            Path(__file__).parent / wrapper,
            *objects,
            "-Wl,--gc-sections,-z,defs",
            "-o",
            lib,
        ],
        check=True,
    )
    native = ct.CDLL(str(lib.resolve()))

    def bind(name, ret, *args):
        f = getattr(native, name)
        f.restype, f.argtypes = ret, args
        return f

    return bind
