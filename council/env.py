"""Minimal stdlib-only .env loader.

Reads KEY=VALUE pairs from a .env file into os.environ without overwriting
variables that are already set in the process environment.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def load_dotenv(path: Optional[Path] = None, override: bool = False) -> int:
    """Load environment variables from `path` (defaults to ./.env).

    Returns the number of variables set. Missing files are silently ignored
    so callers can invoke this unconditionally at startup.
    """
    env_path = path if path is not None else (Path.cwd() / ".env")
    if not env_path.is_file():
        return 0

    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0

    loaded = 0
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and (
            (value[0] == '"' and value[-1] == '"')
            or (value[0] == "'" and value[-1] == "'")
        ):
            value = value[1:-1]
        if override or key not in os.environ:
            os.environ[key] = value
            loaded += 1
    return loaded
