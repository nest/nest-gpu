#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Check of an installed nestgpu package (the CTest case install.import).

Usage: python check_installed_package.py <prefix> (exit 0 = passed). The
package must be imported from below <prefix>, not from a staged or other
installed copy, and the library's ABI layout table must match the ctypes
mirrors of the package.

Authors: JoseJVS.

"""

import os
import sys

import nestgpu


def main() -> int:
    prefix = os.path.realpath(sys.argv[1])
    location = os.path.realpath(nestgpu.__file__)
    if os.path.commonpath([prefix, location]) != prefix:
        print(f"nestgpu imported from {location}, not below {prefix}", file=sys.stderr)
        return 1
    nestgpu.spatial_api._check_abi_layout()
    print(f"nestgpu imported from {location}; ABI layout matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
