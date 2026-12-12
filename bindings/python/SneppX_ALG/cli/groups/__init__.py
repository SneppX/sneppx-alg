"""Command groups. Each module exposes ``NAME``, ``HELP`` and ``register(subparsers)``."""

from . import init_cmds

GROUPS = (init_cmds,)
