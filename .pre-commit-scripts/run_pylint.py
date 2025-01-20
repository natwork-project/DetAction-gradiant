#!/usr/bin/env python3
"""
run_pylint.py

Project: COM-NATWORK-PR-01531-DetAction

Maintainer Jorge Pose Eiroa (jpose@gradiant.org)
Created @ 20/01/25 15:51:45.427515

Copyright (c) 2025 Centro Tecnolóxico de Telecomunicacións de Galicia (GRADIANT)
All Rights Reserved
"""

import subprocess
import sys


def main():
    """Pylint runner for different OS"""

    if sys.platform in ["win32", "win64"]:
        cmd = (r".venv\Scripts\pylint.exe", *sys.argv[1:])
    else:
        cmd = (".venv/bin/pylint", *sys.argv[1:])
    return subprocess.call(cmd)


if __name__ == "__main__":
    exit(main())
