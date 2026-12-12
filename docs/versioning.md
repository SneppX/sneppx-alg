# Versioning policy

SneppX-ALG follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Meaning of each number

- **Major** (`X.0.0`): changes that can break existing code.
- **Minor** (`1.X.0`): new features that keep existing code working.
- **Patch** (`1.5.X`): bug fixes and documentation corrections.

The project is in alpha. Public APIs can change in a minor release until a `2.0.0` stable release says otherwise; breaking changes are always listed in the [changelog](https://github.com/SneppX/sneppx-alg/blob/main/CHANGELOG.md).

## Two spellings of one version

The `VERSION` file uses SemVer. Python tooling uses PEP 440, so the same release has two spellings.

| Stage | SemVer (`VERSION`, git tag) | PEP 440 (pip, PyPI) |
| --- | --- | --- |
| Alpha | `2.0.0-alpha.1` | `2.0.0a1` |
| Beta | `2.0.0-beta.1` | `2.0.0b1` |
| Release candidate | `2.0.0-rc.1` | `2.0.0rc1` |
| Stable | `2.0.0` | `2.0.0` |

Git tags always carry a `v` prefix, for example `v2.0.0-rc.1`. `scripts/sync_version.py` translates between the forms, and CI fails if any file disagrees with `VERSION`.

## Pre-releases

- Alpha and beta builds are published to TestPyPI only.
- Release candidates and stable versions are published to PyPI.
- `pip install sneppx-alg` ignores pre-releases. Use `pip install --pre sneppx-alg` or `sneppx-alg update --pre` to opt in.

## Updating

`sneppx-alg update` installs the newest stable release. It prints `Your SneppX-ALG is already up to date.` when you are current, and refuses to touch editable or system-managed installs.

## History

Versions up to 1.5.3 were published before this policy. The new scheme continues from them, so the next major release is `2.0.0`, starting with `2.0.0-alpha.1`.
