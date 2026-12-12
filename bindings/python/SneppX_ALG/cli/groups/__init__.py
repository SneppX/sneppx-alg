"""Command groups. Each module exposes ``NAME``, ``HELP`` and ``register(subparsers)``."""

from . import init_cmds, sched_cmds

GROUPS = (init_cmds, sched_cmds)
