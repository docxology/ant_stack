# Verification — ant_stack

Run these checks from a clean checkout:

```bash
uv lock --check
uv run pytest -q tests/antstack_core/test_version_metadata.py
uv run pytest -q
```

| Surface | Verified by |
| --- | --- |
| Tests | `uv run pytest -q` |
| Manuscript sources | files listed in `docs/manuscript/config.yaml` exist, are non-empty, and contain no unresolved placeholders |
| Documentation | `docs/` pages and local links resolve |
| Versioning | The [metadata tests](../tests/antstack_core/test_version_metadata.py) compare the package, private tooling, lock, citation, CodeMeta, manuscript and changelog. See the [version policy](guides/versioning-and-releases.md). |

## Expected results

Tests pass and the repository satisfies the required checks of
`docs/repository-standard.md`. Record exact command output when changing
results, figures, or manuscript claims.
