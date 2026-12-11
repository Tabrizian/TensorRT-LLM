# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic switch overrides for the DP8xTP4 target (hang bisection, off by default).

``TLLM_D8_SWITCHES`` = ``NAME=VALUE[;NAME=VALUE...]``: after a module of this package sets its constants it calls
``apply(globals(), __name__)``, which sets every listed ``NAME`` that module already defines (bool from 0/1/true/false,
int, else the string). Unset = no change. Each applied override is logged once per module.
"""

import os

from tensorrt_llm.logger import logger


def _parse(value: str, old):
    if isinstance(old, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(old, int):
        return int(value)
    return value


def apply(namespace: dict, module: str) -> None:
    spec = os.environ.get("TLLM_D8_SWITCHES", "").strip()
    if not spec:
        return
    for item in spec.split(";"):
        if "=" not in item:
            continue
        name, value = (s.strip() for s in item.split("=", 1))
        if name in namespace:
            new = _parse(value, namespace[name])
            logger.info(f"D8 switch override: {module}.{name} = {new!r} (was {namespace[name]!r})")
            namespace[name] = new
