"""Executable module entry point for `python3 -m wedge_acoust_accum`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main


def _resolve_default_argv(argv: Sequence[str] | None) -> list[str]:
    if argv is not None:
        return list(argv)
    if len(sys.argv) > 1:
        return sys.argv[1:]
    default_cmd = os.environ.get("WEDGE_ACOUST_DEFAULT_CMD", "demo").strip() or "demo"
    return [default_cmd]


def run_module_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke the CLI entry point with clean error reporting and numeric exit status."""
    resolved = _resolve_default_argv(argv)
    try:
        return int(main(resolved))
    except KeyboardInterrupt:
        return 130
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 1


if __name__ == "__main__":
    raise SystemExit(run_module_entrypoint())
