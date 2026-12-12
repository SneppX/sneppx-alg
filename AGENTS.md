# SNEPPX Algo — Agent Guide

## Testing Scope

- Run Python unit tests per file (see the commands below). The complete suite, along with tests that need model weights, accelerators, or a running inference server, is exercised by CI and dedicated environments rather than by local per-commit checks.
- Local checks use the NumPy/Tensor backends. Any test under `tests/python/` that does not import model-serving or accelerator modules is suitable for local runs.
- **Core regression list** (run these for regression): `test_tensor.py`, `test_nn.py`, `test_optim.py`, `test_data.py`, `test_quantization.py`, `test_checkpoint.py`, `test_profiler.py`, `test_model_zoo.py`, `test_autograd_ops.py`, `test_autograd_grad_api.py`, `test_autograd_grad_mode.py`, `test_schedulers.py`, `test_amp.py`, `test_grad_checkpoint.py`, `test_tokenizer.py`, `test_data_loader.py`, `test_advanced_ops.py`, `test_augmentation.py`, `test_pruning.py`, `test_distillation.py`, `test_higher_order_ad.py`, `test_higher_order_ad2.py`, `test_higher_order_ad3.py`, `test_higher_order_ad4.py`, `test_higher_order_ad5.py`, `test_jvp_vjp.py`, `test_gap_fill.py`, `test_norm.py`, `test_functional_ns.py`, `test_state_dict.py`, `test_sparse.py`, `test_phase2_ops.py`, `test_losses.py`, `test_optimizers.py`, `test_nn_modules.py`, `test_ctc.py`, `test_init.py`, `test_scalar_ops.py`, `test_loss_diff.py`, `test_functional_diff.py`, `test_activation_autograd.py`, `test_trainable.py`, `test_conv2d_autograd.py`, `test_embedding_layernorm_autograd.py`.
- Do not add imports of `transformers`, `llama_cpp`, or `from_pretrained()` calls to the core regression tests. Keep them dependency-light and CPU-based.

## CI/CD Gate (CRITICAL — NON-NEGOTIABLE)

Every workflow in `.github/workflows/` must be green before **every** commit and push, in any repo or work session. If you cannot show that, do not commit.

1. **Read the live status first.** The workflow `.github/workflows/ci-status.yml` keeps the issue titled `CI status (automated)` up to date. Its comment marked `<!-- ci-status:main -->` lists every workflow for the head of `main` and starts with `Overall: green`, `Overall: pending` or `Overall: failing`. Read it before writing. Only `green` allows a new commit.
2. **Red or pending main.** Do not commit new features, docs or refactors. Diagnose the failure from the log tail in that comment, fix the cause, and commit only the fix, saying in the message which workflow it repairs. Wait for `pending` to finish before the next commit.
3. **Validate before you push.** Run every check that mirrors a workflow: all `pre-commit` hooks (ruff-format 0.5.0 with its default 88-column width, markdownlint, prettier, yamllint, actionlint, the secret scan), the Lint & Docs checks, the package validation build, the CI test suites, and the tests for what you changed. If a checker cannot run in your environment (for example no formatter is installed), you cannot be sure the commit will pass: stop, tell the maintainer exactly which check is missing, and do not push.
4. **Confirm after you push.** When the new run finishes, read the status comment again. If anything is red, fix it immediately and tell the maintainer. Never leave `main` red.
5. **Report honestly.** End every work message with the CI state you read (green, pending or failing, and which workflows) and which checks you ran. Sandbox or transcribed-code test results are not CI results and must be labelled that way.
6. **No shortcuts.** Never use `--no-verify`, `continue-on-error`, `|| true`, skipped or deleted tests, or loosened checks to get green. If the status cannot be read, say so and stop.

The `ci-status.yml` workflow was added on 2026-12-12 as a one-time exception with the maintainer's approval, because no available tool could read CI results before it existed.

**Local checks (match CI where feasible):**

```powershell
$env:PYTHONPATH = "bindings/python"
# Targeted per-file Python tests
py -3 -m pytest tests/python/test_readme_integrity.py tests/python/test_hf_safetensors.py tests/python/test_hf_integration.py tests/python/test_model_zoo.py tests/python/test_data_loader.py tests/python/test_tokenizer.py -q -p no:cacheprovider
# Convenience: .\scripts\precommit-gate.ps1
# Optional native build/test when toolchain is available (targeted):
# cmake --preset release; cmake --build --preset release; ctest --preset release -R <target>
```

CI jobs run CPU-based tests; tests that depend on accelerators or large model weights are mocked or skipped there.

## Python Execution

**Required env setup:**

```powershell
$env:PYTHONPATH = "bindings/python"
python -m pytest <file> -q -p no:cacheprovider
```

- `pyproject.toml` discovers packages under `bindings/python`
- `sneppx-train`, `sneppx-serve`, `sneppx-eval`, `sneppx-quantize`, `sneppx-rlhf` CLI scripts are registered via `pyproject.toml [project.scripts]`
- `sx.functional` name is **RESERVED** by the pre-existing autograd functional module (JVP/VJP) — do NOT shadow; use `F` alias instead (`from SneppX_ALG.interface_bindings import nn_functional` if raw module needed)
- `sx.nn_functional` is **NOT available** — only `F` is exported in `__all__`; import `from SneppX_ALG.interface_bindings import nn_functional` for the raw module

## Key Entry Points (bindings/python/SneppX_ALG/interface_bindings/)

| Module | Purpose |
|---|---|
| `tensor.py` | Tensor class with autograd, requires_grad, backward, autograd ops |
| `nn.py` | NN layers (Linear, Conv1d/2d/3d, RMSNorm, LayerNorm, BatchNorm1d/2d/3d, InstanceNorm1d/2d/3d, etc.), Module, ModuleList, ModuleDict |
| `optim.py` | Optimizers: SGD, Adam, AdamW, Adamax, RMSprop, Adagrad, Adadelta, Adamax, NAdam, Rprop, ASGD, LBFGS, SparseAdam |
| `autograd.py` | Tape-based AD: `no_grad`, `set_grad_enabled`, `enable_grad`, `Function` base class, `Context` |
| `autograd_ops.py` | Differentiable Functions: Add, Sub, Mul, Div, MatMul, Transpose, Sum, Mean, Relu, Sigmoid, Tanh, Sqrt, Exp, Log, Pow, Reshape, GetItem, Square, Reciprocal, Sign, Clamp, Remainder, Prod, LogSumExp, Trace, Diagonal, MinDim, MaxDim, Neg, etc. |
| `nn_functional.py` | `F.*` functional namespace (~70 ops): activations, linear/conv/pool norm, interpolation, pixel/channel shuffle, one_hot, pad_sequence |
| `sparse.py` | `SparseTensor` (COO/CSR/CSC/BSR), `sparse_mm`, `sparse_addmm`, `sparse_sum`, `sparse_softmax` |
| `grad_checkpoint.py` | `checkpoint`, `checkpoint_sequential`, `CheckpointFunction`, `GradientCheckpointer` |
| `init.py` | `zeros_`, `ones_`, `constant_`, `eye`, `uniform`, `normal`, `xavier_uniform`, `xavier_normal`, `kaiming_uniform`, `kaiming_normal`, `orthogonal`, `calculate_gain` |
| `advanced_ops.py` | conv1d/conv2d/conv3d, max/avg pool2d, adaptive pool, linear, instance/batch/layer/rms norm |

## Test Commands (run per file)

```powershell
$env:PYTHONPATH = "bindings/python"
python -m pytest tests/python/test_tensor.py -q -p no:cacheprovider
python -m pytest tests/python/test_autograd_grad_api.py -q -p no:cacheprovider
python -m pytest tests/python/test_autograd_grad_mode.py -q -p no:cacheprovider
python -m pytest tests/python/test_nn.py -q -p no:cacheprovider
python -m pytest tests/python/test_optim.py -q -p no:cacheprovider
python -m pytest tests/python/test_gap_fill.py -q -p no:cacheprovider
python -m pytest tests/python/test_losses.py -q -p no:cacheprovider
python -m pytest tests/python/test_optimizers.py -q -p no:cacheprovider
python -m pytest tests/python/test_nn_modules.py -q -p no:cacheprovider
python -m pytest tests/python/test_functional_ns.py -q -p no:cacheprovider
python -m pytest tests/python/test_state_dict.py -q -p no:cacheprovider
python -m pytest tests/python/test_sparse.py -q -p no:cacheprovider
python -m pytest tests/python/test_higher_order_ad.py -q -p no:cacheprovider
python -m pytest tests/python/test_higher_order_ad2.py -q -p no:cacheprovider
python -m pytest tests/python/test_higher_order_ad3.py -q -p no:cacheprovider
python -m pytest tests/python/test_higher_order_ad4.py -q -p no:cacheprovider
python -m pytest tests/python/test_higher_order_ad5.py -q -p no:cacheprovider
python -m pytest tests/python/test_jvp_vjp.py -q -p no:cacheprovider
python -m pytest tests/python/test_norm.py -q -p no:cacheprovider
python -m pytest tests/python/test_phase2_ops.py -q -p no:cacheprovider
python -m pytest tests/python/test_ctc.py -q -p no:cacheprovider
python -m pytest tests/python/test_init.py -q -p no:cacheprovider
python -m pytest tests/python/test_grad_checkpoint.py -q -p no:cacheprovider
```

## Build / CMake (optional; pure-Python path is default)

Toolchain availability is environment-specific. Check `cmake --version`, `ninja --version`, and the C/C++ compiler before deciding whether native tests can run locally. The GitHub Actions workflow `.github/workflows/ci.yml` installs CMake, Ninja, and build-essential, configures the native project, builds its configured targets, and runs the complete CTest suite. Local C tests are optional, but the CI native build and test result must be green before native changes are considered verified.

```powershell
# Install Ninja + a C compiler (choose ONE):
#   winget install Ninja.Ninja
#   winget install LLVM.LLVM        # provides clang/clang++ (C/C++ compiler)
# or install "Visual Studio 17 2022" Build Tools (provides cl.exe + Ninja via VS)

# Configure (debug) — use a stable Ninja release (1.12 or newer)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug

# Configure (release) — Visual Studio generator when Ninja is absent but VS Build Tools exist
cmake -B build/vs -G "Visual Studio 17 2022" -DCMAKE_BUILD_TYPE=Release -DSNEPPX_BUILD_TESTS=ON -DSNEPPX_BUILD_HTTP=ON -DSNEPPX_BUILD_CUDA=OFF

# Build all
cmake --build build --config Release

# Build specific target
cmake --build build --config Release --target neural_security_c

# Run tests
cd build && ctest -C Release --output-on-failure

# Run a specific test
ctest -C Release -R test_kyber --output-on-failure
```

> **Windows + Ninja tip.** Use a stable Ninja release (1.12 or newer); some development builds of Ninja bundled with Python virtual environments are unreliable. CMake resolves the x64 MASM assembler automatically (`ml64` next to `cl.exe`), so no manual `-DCMAKE_ASM_MASM_COMPILER` is required. If a stable Ninja is unavailable, use the Visual Studio generator (`cmake -B build -G "Visual Studio 17 2022"`).

## Coding Conventions

- `SNEPPX_` prefix for all public functions, types, and macros
- `void` in empty parameter lists: `int foo(void)` not `int foo()`
- Return `int` (0 success, -1 error) for most API functions
- `size_t` for lengths/counts, `uint8_t*` for byte buffers
- Python: `Tensor.data` is a **COPY** (storage in `self._data`); FD harness must rebuild perturbed Tensors, not mutate `.data`
- Python: `Module.__setattr__` auto-registers Tensor attrs as params with `requires_grad_(True)`
- Python: Conv1d `pad_width` axis-order bug fix: `pad_width = [(0,0)]*(ndim-npads) + list(reversed(pairs))` (torch tuple is last-dim-first)
- C: No VLAs (MSVC C11 doesn't support them — use `calloc`/`free`); No `__int128` on MSVC without `#ifndef NO_UINT128` guards
- Python: `sx.functional` is reserved — use `F` alias; `Tensor.reshape(*shape)` uses splat, not tuple

## Remote Branch and History Policy

- Treat the current remote `main` branch as the authoritative project state; historical commit IDs and local notes in this file are not a substitute for inspecting the live branch.
- Before writing, read the current branch head and the exact files being changed. Never overwrite a newer remote update with a stale snapshot.
- Preserve existing history. Do not force-push, rewrite shared history, or reset the default branch.
- Keep commits focused and meaningful, with tests or documentation that demonstrate the change.

## C Build Reality

- The CI workflow installs its native toolchain and runs the configured native build plus the complete CTest suite. Do not describe this job as best-effort or suppress its failures.
- Local native build capability depends on the developer environment. Verify the available compiler, CMake, and Ninja rather than assuming they are missing.
- Real C HTTP inference (`/v1/generate`, `/v1/completions`) remains an explicit reference scaffold (`mode:"reference_scaffold"`, `runtime:"c_reference_no_weights"`). Making it real requires a C tokenizer, safetensors/bin weight loader, C model forward/logits, and sampling; do not claim that it loads model weights.

## Critical Workflow: Lint → Typecheck → Test → Commit (GATE)

Before **every** commit in any repo/work session:

1. When a local checkout is available, run `.\\scripts\\precommit-gate.ps1` or the affected test subset. Run targeted native tests when the local toolchain supports them.
2. If work is performed through a remote GitHub API because no local checkout is available, do not claim local tests were run. Include regression coverage in the change, and do not push until the CI/CD Gate above is satisfied. After the push, read the CI status comment until every workflow has finished.
3. Treat failed checks as blockers: diagnose the failure, fix it, push a corrective commit, and rerun the checks. Never hide failures with `continue-on-error`, `|| true`, or `--no-verify` without explicit justification.
4. Preserve shared history. Never force-push or reset `main`; use the current branch head as the expected parent for direct updates.

## Release Stewardship (CRITICAL — Every Agent Must Follow)

Every AI agent working in this repo is responsible for telling the maintainer when a release is due. Agents **suggest** releases; they never publish one on their own.

**Versioning scheme** (full policy in `docs/versioning.md` and `RELEASING.md` once added):

- Canonical form is SemVer in the `VERSION` file: `MAJOR.MINOR.PATCH`, with optional `-alpha.N`, `-beta.N`, or `-rc.N`. Example: `2.0.0-alpha.1`.
- Python and PyPI use the PEP 440 form (`2.0.0a1`, `2.0.0b1`, `2.0.0rc1`). `scripts/sync_version.py` converts between the two. Never edit version strings by hand; run the script.
- Alpha and beta go to TestPyPI only. Release candidates and stable versions go to PyPI.
- A published version can never be replaced. A bad release is fixed with a new version.
- Versions before the new scheme (up to 1.5.3) keep their existing numbering. The new scheme starts at `2.0.0-alpha.1`.

**When to suggest a release.** At the end of a work session, check the changes since the last tag. Tell the maintainer a release is due when any of these is true:

1. A user-visible feature or fix has merged and is covered by passing CI.
2. A security fix has landed (suggest a patch release immediately).
3. A breaking change to a public API has landed (suggest a new major, or the next pre-release of one).
4. A milestone or phase of the current plan is complete (for example, all issues in a phase are closed).
5. A pre-release stage has met its exit criteria: alpha to beta when features are complete, beta to rc when no known blockers remain, rc to stable when the rc has had no new bugs.
6. Documentation-only or CI-only changes have piled up and the changelog has meaningful unreleased entries.

**How to suggest.** Put a short "Release suggestion" note at the end of your final message to the maintainer:

- Proposed next version and stage (for example, `2.0.0-alpha.2`).
- Why now: the specific changes since the last tag, in plain words.
- Readiness: CI status, whether `python scripts/sync_version.py --check` passes, whether `CHANGELOG.md` is updated.
- What is still missing, if anything.

If no release is due, say so in one line rather than omitting the note.

**What agents must do before a release can go out:**

1. Update `CHANGELOG.md` under the target version with the user-visible changes.
2. Run `python scripts/sync_version.py <new-version>` and then `--check`.
3. Confirm every required CI check is green on `main`.
4. Wait for the maintainer's approval. Only the maintainer creates the tag or the GitHub Release.

**Hard rules:**

- Never publish to PyPI or TestPyPI, create a tag, or create a GitHub Release without explicit maintainer approval in the current conversation.
- Never put file counts, line counts, or code-size figures in any public text (README, docs, release notes, changelog, release titles).
- Never describe unvalidated features as stable. Alpha status and known gaps must stay visible in the docs.
- Never reuse or try to overwrite a published version.

## Docs Site (Material 9.5.3 + mike)

- **Dark/light toggle** lives in `theme.palette` (list of two schemes: `default`/`indigo`/`deep purple` and `slate`/`indigo`/`amber`). It MUST be under `theme:` — `extra.palette` is silently ignored (was the original bug). Persistence is automatic (localStorage `__palette`).
- **Custom assets** are wired via `extra_css: [stylesheets/extra.css]` and `extra_javascript: [javascripts/extra.js]`.
  - `docs/stylesheets/extra.css`: scroll-reveal, word-by-word heading animation, `.sx-hero` gradient, `.sx-stat`/`.sx-card` polish, `.sx-progress` bar, dark-mode logo, and a `prefers-reduced-motion` kill-switch block.
  - `docs/javascripts/extra.js`: `IntersectionObserver` scroll reveal, heading word-splitter, stat count-up (`[data-count]` / `data-suffix`), fixed scroll progress bar. No external deps.
- **Home page** (`docs/index.md`) opens with an `md_in_html` hero (`.sx-hero`), stat counters, and four `.sx-card` links.
- **Announcement banner**: Material 9.5.x has NO `extra.announcement` support — override `{% block announce %}` in `overrides/main.html`, enabled via `theme.custom_dir: overrides`. (base.html renders the banner only when `self.announce()` is non-empty.)
- **404**: MkDocs renders a theme `404.html` template to `site/404.html`; `docs/404.md` only produces `404/index.html` (which is NOT what GitHub Pages serves). Correct mechanism = override `overrides/404.html` (`{% extends "main.html" %}` + `{% block content %}`; add `<style>` in `extrahead` to hide `.md-sidebar`). **GitHub Pages serves the root `gh-pages:404.html`** for any 404 in the project; mike does NOT refresh it, so after each deploy copy the built `1.5.0/404.html` over the root `404.html` (checkout `gh-pages`, `Copy-Item`, commit, push, back to `main`). The built page uses absolute `/sneppx-alg/<version>/…` asset paths, so it works at any URL.
- Deploy: `mike deploy 1.5.0 latest --update-aliases` then `git push origin gh-pages`. `python -m mike` fails (no `__main__`) — use the `mike` entrypoint. Verify by grepping the built `site/index.html` or `curl` the live latest URL with a cache-buster.
- **Feedback widget / RSS / version pill / hero art / Pyodide playground** are built. Social cards are not enabled yet because they need the Cairo system library.
  - `docs/javascripts/extra.js`: also page feedback widget (`localStorage` key `sx-feedback:<path>`) + version pill (fetches `../versions.json`).
  - `overrides/404.html`: custom 404 (theme-template override); `overrides/main.html`: `{% block announce %}` banner. Reuses `.sx-cards`/`.sx-card`, `.sx-404-art` (compass doodle), `.sx-404-url` pill; `extra.js` fills the requested URL + wires `.sx-404-search`.
  - `docs/index.md`: scheme-aware inline-SVG pipeline hero (`#sxarrow`, `.sx-art-*` classes; colors via `var(--md-primary-fg-color)` so dark/light both work).
  - **Playground**: `docs/playground.md` + `docs/javascripts/playground.js` + `docs/assets/sneppx_py.zip` (regen with Python `zipfile`, forward-slash arcnames, exclude `__pycache__`/`*.pyd`). Pyodide `v0.26.2` from jsDelivr loads NumPy then extracts the zip to `/sneppx` and `sys.path.insert`. Verified `import SneppX_ALG` works with all heavy deps absent (blocked via `sys.modules[m]=None`). `.gitignore` has `!docs/assets/sneppx_py.zip` to override `*.zip`.
