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

## Commit-message policy

Every SneppX-bot workflow that creates a Git commit must use a task-specific
Conventional Commit subject in this form:

`type(scope): descriptive summary`

Examples:

- `style(format): apply repository formatters`
- `ci(report): publish CI health report for <commit>`
- `ci(metrics): refresh tracked code-size report for <commit>`
- `docs(site): synchronize root metadata for <version>`

The shared validator at
[`scripts/validate_bot_commit_message.py`](https://github.com/SneppX/sneppx-alg/blob/main/scripts/validate_bot_commit_message.py)
rejects malformed or underspecified subjects and rejects `[skip ci]` / `[no ci]`
directives. Workflow jobs must validate the subject before committing. The
validator is covered by
[`tests/python/test_bot_commit_message.py`](https://github.com/SneppX/sneppx-alg/blob/main/tests/python/test_bot_commit_message.py).

CI-report automation excludes its own SneppX-bot-authored report commits from
report generation to prevent a report/CI feedback loop. Report-only commits are
excluded from source build, documentation, formatting, and package-validation
push triggers. Secret scanning and CodeQL analysis remain enabled for report
changes.

This is workflow-side enforcement for commits created by the configured bot jobs.
GitHub does not provide a custom pre-receive commit-message hook for direct
pushes, so this does not impose the same rule on arbitrary human or external
app commits. Historical commits are preserved; their messages are not rewritten.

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

- [SneppX-ALG automation workflows](https://github.com/SneppX/sneppx-alg/tree/main/.github/workflows)
- [SneppX-bot application page](https://github.com/apps/sneppx-bot)
- [Repository Actions history](https://github.com/SneppX/sneppx-alg/actions)

If an automated change is unexpected, review the originating workflow run and
the commit diff before accepting it.
