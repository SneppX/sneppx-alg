"""Command groups. Each module exposes ``NAME``, ``HELP`` and ``register(subparsers)``."""

from . import init_cmds, optim_cmds, sched_cmds

GROUPS = (init_cmds, optim_cmds, sched_cmds)
