# SneppX-bot

[**SneppX-bot on GitHub**](https://github.com/apps/sneppx-bot)

SneppX-bot is the GitHub App identity used by the SneppX organization for
repository automation. In this repository, its commit identity is
`SneppX-bot[bot]`.

## Responsibilities

Within SneppX-ALG, automation using this identity includes:

- Applying repository formatting after the formatting checks identify changes.
- Publishing and maintaining generated documentation.
- Updating CI status and repository telemetry reports.
- Performing narrowly scoped repository maintenance tasks.

The bot is an automation identity, not a human maintainer and not an autonomous
code reviewer. Changes made by it remain subject to the repository's tests,
workflow permissions, and maintainer review.

## Security model

- Workflows request short-lived GitHub App installation tokens.
- Tokens are scoped to the repository and the minimum permissions required by
  the individual job.
- Private-key material is stored in organization-level Actions secrets and is
  never committed to this repository.
- Read-only CI jobs should not receive write permissions.
- The built-in Actions `GITHUB_TOKEN` is retained only where GitHub requires it
  for routine workflow operations; it is not used as the author identity for
  SneppX-ALG automation commits.

## Activity

- [SneppX-ALG automation workflows](../../.github/workflows/)
- [SneppX-bot application page](https://github.com/apps/sneppx-bot)
- [Repository Actions history](https://github.com/SneppX/sneppx-alg/actions)

If an automated change is unexpected, review the originating workflow run and
the commit diff before accepting it.