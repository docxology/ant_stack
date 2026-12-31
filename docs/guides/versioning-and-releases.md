# Versioning and releases

The planned development edition is **2026.12.30**. The calendar date
identifies a source revision. The [3.0.1 standards record](../releases/v3.0.1.md)
keeps its original date. Earlier tags and retained publication artifacts keep
their own identities.

## Prepare a development version

1. Use a real date in `YYYY.MM.DD` format. Match `pyproject.toml`,
   `antstack_core.__version__`, the private `package.json`, `CITATION.cff`,
   `codemeta.json` and `docs/manuscript/config.yaml`.
2. Add one planned heading above the historical versions in the
   [changelog](../../CHANGELOG.md) and update the
   [release notes](../../RELEASE_NOTES.md). Leave `date-released` absent.
3. Run `uv lock` and review the editable project entry. Keep dependency
   pins intact. Run the [metadata checks](../verification.md).
4. Verify the [installed package](../validation.md) before publishing.
   Python packaging normalizes leading zeros in numeric components.
   Check that the installed distribution and import agree, especially for
   dates with single-digit months or days.

## Publish an edition

Finish the [release checks](../../CONTRIBUTING.md), rebuild the affected
documentation and verify each release artifact. Replace the planned heading
with the actual publication date, record it in the citation, update the
manuscript status and add release notes under `docs/releases/`. Tag only
with maintainer authorization. Never move or delete existing tags or minted DOIs.
