"""Command groups. Each module exposes ``NAME``, ``HELP`` and ``register(subparsers)``."""

from . import ckpt_cmds, init_cmds, optim_cmds, quant_cmds, sched_cmds

GROUPS = (ckpt_cmds, init_cmds, optim_cmds, quant_cmds, sched_cmds)
