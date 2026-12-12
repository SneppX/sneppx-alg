# Command-line interface

SneppX-ALG installs two equivalent commands: `sneppx-alg` and the short alias `sneppx`. The existing tools (`sneppx-train`, `sneppx-serve`, `sneppx-experiment`, `sneppx-eval`, `sneppx-quantize`, `sneppx-rlhf`, `sneppx-onnx`) keep working and are also available as subcommands.

```bash
sneppx-alg --help
sneppx-alg version
```

Every command accepts `--help`. Commands that print results accept `--json` for machine-readable output.

## Core commands

| Command | Purpose |
| --- | --- |
| `sneppx-alg version` | Print the installed version, Python version, platform and install method. Add `--check` to also look for a newer release. |
| `sneppx-alg update` | Update to the newest stable release. |
| `sneppx-alg doctor` | Check Python, required packages and that the commands are on `PATH`. Exits with 1 if a check fails. |
| `sneppx-alg info` | Show version, install method, license and links. |

### Updating

```bash
sneppx-alg update
```

If you already have the newest stable release, the command prints `Your SneppX-ALG is already up to date.` Otherwise it upgrades the package, starts a fresh process to read the installed version, and prints `Updated SneppX-ALG X -> Y` only after that check passes.

| Option | Effect |
| --- | --- |
| `--check` | Report only. Exit code 0 means up to date, 10 means an update is available. |
| `--pre` | Include alpha, beta and release-candidate versions. |
| `--version X` | Install exactly this version, including an older one. |
| `--dry-run` | Show the command that would run, without running it. |
| `-y`, `--yes` | Do not ask for confirmation. |
| `--json` | Machine-readable output. |

The command uses the installer that matches how SneppX-ALG was installed: pip, pipx or uv tool. It refuses to change editable (development) installs, container images and operating-system-managed Python, and prints instructions instead. On Windows the upgrade runs in a short background process after the command exits, so reopen the terminal afterwards.

## Parameter initializers

```bash
sneppx-alg init list
sneppx-alg init describe xavier_uniform
sneppx-alg init sample kaiming_normal --shape 256 512 --seed 0
sneppx-alg init gain relu
sneppx-alg init fan --shape 16 3 5 5
```

- `list` shows every initializer, `describe` shows its formula and signature.
- `sample` creates a tensor, initializes it and prints its mean, standard deviation, minimum and maximum. Use `--seed` for reproducible output and `--show` to print the values.
- `gain` prints the recommended gain for a nonlinearity such as `relu`, `tanh` or `leaky_relu` (use `--param` for the negative slope).
- `fan` prints fan-in and fan-out for a shape.

## Learning-rate schedulers

```bash
sneppx-alg sched list
sneppx-alg sched describe linear_warmup_cosine
sneppx-alg sched curve linear_warmup_cosine --lr 0.001 --steps 100 \
  --set total_steps=100 --set warmup_steps=10 --every 10 --plot
```

- `describe` lists the formula and which parameters are required.
- `curve` prints the learning rate for each epoch. Pass scheduler parameters with repeated `--set name=value`, thin the output with `--every N`, and draw bars with `--plot`.
- `reduce_on_plateau` reacts to a metric, so give one value per epoch with `--metrics`.

## Forwarded tools

`sneppx-alg train`, `serve`, `experiment`, `eval`, `quantize`, `rlhf` and `onnx` pass their remaining arguments to the matching tool, for example `sneppx-alg quantize --help`.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success, or already up to date. |
| 1 | The command failed or a check did not pass. |
| 2 | Invalid arguments. |
| 10 | `update --check` found a newer release. |
