# Contributing to SneppX-ALG

> *Secure software grows through clear reviews, reproducible tests, and welcoming contribution paths. New contributors are welcome.*

This guide explains how to build, test, and contribute to SneppX-ALG. Contributor tiers describe trust and upstream permissions; they do not prevent anyone from proposing a change.

---

## Public contribution path

Anyone may report issues, join Discussions, fork this repository, and submit a pull request. You do not need a contributor-tier promotion to open a PR. Tiers describe additional trust and upstream permissions such as direct branch writes, review authority, and merge access.

## Quick Start

```bash
git clone https://github.com/SneppX/sneppx-alg.git
cd sneppx-alg
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSNEPPX_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## Contributor Tiers

SneppX-ALG uses a **five-tier merit-based system**. See `docs/CONTRIBUTOR_TIERS.md` for full details.

| Tier | Role | Can Submit PRs | Can Merge |
|------|------|---------------|-----------|
| T1 | Explorer | Yes (from a fork) | No |
| T2 | Contributor | Yes | No |
| T3 | Senior | Yes | No (can approve) |
| T4 | Maintainer | Yes | Yes |
| T5 | Core | Yes | Yes (full access) |

Source changes must follow the four-layer commenting standard in [docs/COMMENTING.md](docs/COMMENTING.md). The extended `sneppx-format --docs` check is provided by the optional `sneppx-toolkit[all]` developer tools; it is not installed by the base package.

No tier is required to submit a PR from a fork. Tier promotion is a separate process for contributors seeking additional upstream permissions.

---

## Contribution Workflow

### 1. Ideation

Open an issue describing the bug or feature. For significant changes (Tier 3+), write a Design Document first at `docs/proposals/<feature>.md`.

### 2. Fork and branch

Fork the repository on GitHub, clone your fork, and add the upstream remote:

```bash
git clone https://github.com/<your-account>/sneppx-alg.git
cd sneppx-alg
git remote add upstream https://github.com/SneppX/sneppx-alg.git
git checkout -b feature/<track>-<name>
```

Check the issue or ask a maintainer which base branch to target. Track prefixes: `python`, `c-core`, `security`, `cuda`, `algo`, `docs`, `infra`.

### 3. Develop and test

- Follow `docs/STYLE_GUIDE.md` and `docs/FORMATTING.md`.
- Install and run the configured hooks: `python -m pip install pre-commit` then `pre-commit run --all-files`.
- For a native CPU build, run the CMake and CTest commands in Quick Start.
- For a focused Python smoke test, set `PYTHONPATH=bindings/python` and run `python -m pytest tests/python/test_tensor.py -q -p no:cacheprovider`.
- Sign commits when required by the target branch or maintainer review policy (`git commit -S`).

### 4. Submit PR

Open a PR using the template at `docs/PR_TEMPLATE.md`. Reference the issue and design doc (if applicable).

### 5. Review

- Every PR receives correctness, style, and test review under `docs/CODE_REVIEW_GUIDE.md`.
- Tier-specific approval and review privileges apply to contributors who hold those tiers; they do not gate a first PR from a fork.
- Security-related changes require an L3 security review.
- Maintainers decide the required approvals and merge readiness.

### 6. Merge

Maintainer+ merges via squash or rebase. PR must have:

- All conversations resolved
- Signed commits
- Approval from required reviewers
- All tests passing locally

### 7. Post-Merge

- Update `CHANGELOG.md` if user-facing
- Name added to `AUTHORS` (first merged PR)

---

## Acceptance Criteria

Every PR must pass before merge:

```md
[ ] Builds without warnings
[ ] All tests pass
[ ] Linter clean
[ ] Test coverage ≥ 80% for new code
[ ] Signed commits
[ ] Documentation updated
[ ] Required approvals obtained
[ ] All conversations resolved
```

---

## Branching Strategy

See `docs/BRANCHING_STRATEGY.md` for the full branching model and branch naming conventions.

---

## Learning Paths

Choose your track and follow the roadmap in `docs/LEARNING_PATHS.md`:

- **Python** — Bindings, CLI, tests
- **C/C++ Core** — Kernel, tensor, optimizer, autodiff
- **Security** — Cryptography, hardening, formal verification
- **CUDA** — GPU kernels, flash attention, NCCL
- **Algorithms** — HSS, SER, ARC, NPE, FM
- **Documentation** — Technical writing, API docs
- **Infrastructure** — Build system, packaging, scripts

---

## Code Review

See `docs/CODE_REVIEW_GUIDE.md` for:

- Review checklist
- Per-subsystem review criteria
- Review levels (L1–L3)
- How to write good review comments

---

## Security

- All security-related PRs require an L3 security review
- Report vulnerabilities to <algoSNEPPX@gmail.com>
- See `SECURITY.md` for full security policy

---

## Governance

See `GOVERNANCE.md` for:

- BDFL model
- Maintainer responsibilities
- Promotion process

---

## Code of Conduct

See `CODE_OF_CONDUCT.md`. All contributors must follow it.

---

## License and contributor rights

The project's intended software license expression is **MIT OR Apache-2.0**:
recipients may choose either license. Eligible project-authored documentation
is separately licensed under **CC BY 4.0**. Read LICENSES.md and
docs/legal/licensing.md for exact scope and exclusions.

Contributors retain copyright. No copyright assignment is requested or implied.
However, the project must have an explicit, documented rights grant before it
can distribute a contribution under both software license alternatives or
under CC BY 4.0. The proposed grant and acceptance process is described in
docs/legal/contributor-agreement-draft.md.

**The contributor agreement remains DRAFT — NOT ADOPTED.** Until an operative
agreement has been approved, published, and affirmatively accepted, do not
assume a new contribution has been cleared for dual licensing or CC BY 4.0.
Contributions accepted under the existing MIT-only terms remain under those
terms unless their rights holders separately authorize additional licensing.
A pull-request checkbox, commit author field, or GitHub account identity is
not a substitute for an explicit rights grant.

Third-party code, dependencies, test vectors, and assets always retain their
upstream terms. The repository's project license does not relicense them.

---

**Questions?** Contact: <algoSNEPPX@gmail.com>
