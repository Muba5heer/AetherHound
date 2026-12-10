#!/usr/bin/env python3
"""
build.py - Cross-platform builder for Backend/cpp/dsp_fast.cpp.

Compiles the C++17 DSP shared library into Backend/cpp/ when a C++ compiler
(g++, clang++, or MSVC cl) is available on PATH.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

CPP_DIR = Path(__file__).resolve().parent
SRC = CPP_DIR / "dsp_fast.cpp"


def target_name() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return "aether_dsp.dll"
    if sys_name == "Darwin":
        return "libaether_dsp.dylib"
    return "libaether_dsp.so"


def build() -> int:
    out = CPP_DIR / target_name()
    for compiler in ("g++", "clang++"):
        exe = shutil.which(compiler)
        if exe:
            cmd = [exe, "-O3", "-std=c++17", "-shared"]
            if platform.system() != "Windows":
                cmd.extend(["-fPIC", "-fvisibility=hidden"])
            cmd.extend(["-o", str(out), str(SRC)])
            print(f"[cpp/build] Running: {' '.join(cmd)}")
            return subprocess.run(cmd, check=False).returncode

    cl = shutil.which("cl")
    if cl and platform.system() == "Windows":
        cmd = [cl, "/O2", "/std:c++17", "/LD", str(SRC), f"/Fe:{out}"]
        print(f"[cpp/build] Running: {' '.join(cmd)}")
        return subprocess.run(cmd, cwd=str(CPP_DIR), check=False).returncode

    print(
        "[cpp/build] No C++ compiler (g++, clang++, or cl) found on PATH. "
        "Python/NumPy fallback will be used automatically.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(build())
