"""Command groups. Each module exposes ``NAME``, ``HELP`` and ``register(subparsers)``."""

from . import ckpt_cmds, init_cmds, optim_cmds, sched_cmds

GROUPS = (ckpt_cmds, init_cmds, optim_cmds, sched_cmds)
