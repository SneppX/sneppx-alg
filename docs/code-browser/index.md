---
title: Repository
description: Browse the main source branch, version tags, directories, files, and commit history in SneppX-ALG.
---

<link rel="stylesheet" href="/sneppx-alg/stylesheets/git-browser.css">
<div id="git-browser-root" data-git-browser></div>

The read-only source browser indexes the default `main` branch and version tags. The generated `gh-pages` website branch and temporary validation/automation branches are intentionally excluded: they are deployment artifacts, not maintained source branches. GitHub remains the source of truth.

## Direct routes

| Route | Contents |
|---|---|
| [Main branch](/sneppx-alg/tree/main/) | Browse the default branch |
| [Indexed branches](/sneppx-alg/branches/) | List the indexed source branches (currently `main`) |
| [All tags](/sneppx-alg/tags/) | Browse release and development tags |
| [Main commit history](/sneppx-alg/commits/main/) | Inspect the complete indexed history |
| [Repository search](/sneppx-alg/search/) | Search indexed source lines on `main` |

## URL structure

- \`/tree/{branch}/{path}\` lists the contents of a directory.
- \`/blob/{branch}/{path}\` displays a tracked file with line numbers.
- \`/tag/{tag}/tree/{path}\` browses a tagged snapshot.
- \`/tag/{tag}/blob/{path}\` displays a file from a tagged snapshot.
- \`/commit/{sha}\` displays commit metadata and changed files.
- \`/commits/{branch}/\` lists the branch's indexed commit history.

Branch names containing slashes are supported. For example, \`/tree/ci-gated/self-audit-integrity/\`.

## Source and revision integrity

Directory listings, file paths, object IDs, the `main` branch head, tags, and commit history are generated from Git during deployment. Source files are retrieved using the immutable commit SHA associated with the selected branch or tag. GitHub links open the corresponding commit, file history, blame view, or branch comparison.

The browser is read-only. It does not create a second editable copy of the source tree.
