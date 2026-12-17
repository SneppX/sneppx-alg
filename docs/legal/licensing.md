---
description: "Software and documentation license scope, contributor permissions, third-party exclusions, and distribution requirements."
---

# Licensing and copyright

This policy separates software licensing from documentation licensing. It is
project information, not legal advice. The license texts and this policy must
be read together; where a file carries a more specific third-party notice, that
notice controls the material it identifies.

## Software: MIT OR Apache-2.0

Project-authored software is offered under **MIT OR Apache-2.0**. A recipient
may choose either license independently; the licenses are alternatives, not
cumulative conditions.

- [MIT License](https://github.com/SneppX/sneppx-alg/blob/main/LICENSE)
- [Apache License 2.0](https://github.com/SneppX/sneppx-alg/blob/main/LICENSE-APACHE)

The MIT option preserves the permissions already granted under the MIT License.
The Apache-2.0 option includes an express contributor patent grant and carries
additional redistribution, notice, and patent-litigation provisions. The
Apache license does not grant rights to project trademarks. Project logos,
social-preview artwork, and other branding assets are excluded from this new
MIT OR Apache-2.0 grant unless a file-level notice expressly licenses them.
This does not revoke any rights already granted under the existing MIT license.

The root Python package, standalone Python bindings, Model Hub package, Cargo
workspace, and Rust crates use the same SPDX expression. Each distributable
package must include the complete MIT and Apache license texts in its own
license-file inventory. Package metadata is not a substitute for the actual
license texts.

## Documentation: CC BY 4.0

Only eligible project-authored Markdown and reStructuredText documentation
pages under docs/ (excluding docs/legal/, policy files, and any page or passage
identified as third-party or otherwise excluded below), together with original
diagrams that are individually identified as project-authored, are covered by
[Creative Commons Attribution 4.0 International](https://github.com/SneppX/sneppx-alg/blob/main/LICENSE-DOCS).

When sharing covered material, provide appropriate credit, link to the license,
and indicate whether changes were made. The license grants only rights the
licensor is authorized to grant; it does not grant patent or trademark rights.

### Documentation exclusions

CC BY 4.0 does not apply to:

- Source code, executable examples, code blocks intended to be copied and run,
  API comments, docstrings, headers, scripts, configuration, or other software.
  Those remain under MIT OR Apache-2.0 where project-authored and cleared.
- Third-party excerpts, quotations beyond applicable exceptions, copied
  diagrams, screenshots, photographs, logos, fonts, icons, datasets, and
  externally sourced media. Each retains its own license and attribution.
- NIST ACVP vectors and other test data supplied under upstream terms.
- Dependency documentation, generated API content containing third-party
  material, and vendored code.
- License texts, legal notices, contributor agreements, security policies,
  privacy notices, and governance instruments, unless a separate notice
  expressly says otherwise.
- Project names, logos, marks, and branding. Copyright licenses do not grant
  trademark or endorsement rights.

Where a page mixes prose and executable examples, the prose may be CC BY 4.0
while code remains software-licensed. Use nearby notices to make that boundary
clear. Do not assume that an entire page or directory has one license merely
because it is published in the documentation site.

## Third-party materials and dependencies

Third-party dependencies, assets, datasets, generated outputs, and copied
material retain their upstream license terms. Preserve copyright, attribution,
patent, and NOTICE requirements. A dependency's license is not replaced by
the repository's MIT OR Apache-2.0 expression.

Uncleared branding images are retained in the repository for site rendering
but are excluded from Python source distributions and CPack source archives
until their provenance and redistribution rights are confirmed.

The dependency audit is a dated snapshot, not a permanent warranty of the
current dependency graph. Re-run the SBOM and license inventory for every
release candidate and inspect optional extras, platform-specific packages,
native SDKs, and packaged artifacts. In particular, do not assume that
optional NVIDIA packages or SDK/EULA components are covered by this project
license or may be redistributed.

## Contributor rights

Contributors retain copyright in their work. No copyright assignment is
required or implied by this policy.

The project must obtain an explicit, documented grant before distributing a
third-party contribution under both software license choices or applying CC BY
4.0 to documentation. The grant must clearly distinguish the software
MIT-or-Apache choice from the documentation CC BY grant, include an appropriate
patent grant for Apache-2.0 distribution, and exclude material the contributor
does not own or control.

The contributor agreement in
[contributor-agreement-draft.md](contributor-agreement-draft.md) remains
**DRAFT — NOT ADOPTED** until approved after qualified legal review. This
draft does not itself grant rights, change the terms for past contributions,
or authorize maintainers to relicense contributions. Until an operative
agreement is adopted and accepted, external contributions remain governed by
the terms expressly accepted for those contributions. Do not infer dual-license
permission from a GitHub author name, a pull-request checkbox, or a commit
attribution.

## Existing MIT grants and effective scope

Nothing in this policy revokes, narrows, or replaces rights already granted
under the MIT License. Existing copies and recipients retain those permissions.

A licensing migration applies only to material for which the relevant rights
have been established. Material with unresolved ownership, upstream terms, or
third-party restrictions must be excluded from the new license scope until
cleared. Do not represent the whole repository as cleared merely because its
root metadata contains an SPDX expression.

## Trademarks

The software and documentation licenses do not grant permission to use
SneppX, SneppX-ALG, logos, or other marks in a way that suggests endorsement.
Any separate trademark policy governs those uses.

## Release and packaging checklist

Before publishing a package or release:

1. Verify all relevant copyright holders and contribution grants.
2. Confirm that every source file, generated file, asset, and archive entry is
   either project-owned or accompanied by compatible rights and notices.
3. Regenerate the dependency SBOM and license inventory for the exact release.
4. Confirm each Python wheel and source distribution includes complete MIT and
   Apache license texts and all required third-party notices.
5. Confirm each Rust crate archive contains the license texts required by its
   declared SPDX expression.
6. Confirm documentation artifacts identify CC BY-covered prose and retain
   separate notices for code and third-party material.
7. Validate SPDX metadata, CFF metadata, archive contents, and documentation
   links against the exact release commit.
8. Record the effective commit and scope. Do not publish a release until the
   relevant CI workflows pass and release authorization is separately granted.
