#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

NEST GPU Python API

"""

import sys as _sys

from . import nestgpu_api, spatial_api
from . import spatial_functors as spatial

# The functor expressions are used as nestgpu.spatial; registering the module
# under that name also makes "import nestgpu.spatial" work
_sys.modules[__name__ + ".spatial"] = spatial
from .nestgpu_api import *
from .spatial_api import *
