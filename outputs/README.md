# Canonical Run Outputs and Reproducibility Evidence

## Purpose
Default canonical root for generated Ant Stack run artifacts.

## Local commands
```bash
uv run run-all-antstack --config configs/run_all_antstack.example.yaml
```

## Notes
- Each `run-all-antstack` run writes to `outputs/<run_id>/` by default.
- Expected run subfolders are `data/raw`, `data/derived`, `statistics`, `visualizations/static`, `visualizations/animations`, `reports`, `papers`, `logs`, and `provenance`.
- Each complete run includes a root `manifest.json` and provenance files under `provenance/`.
- Keep this directory for intentional, reproducible outputs only; remove transient caches and bytecode.

## Qualified 3.0 Analytical Capsules

- [CI capsule `ci-42548062547-1`](ci-42548062547-1/manifest.json): source `422c71e5a402d31e7b2a2676423a2651277509ce`, all seven configured tasks and 52 declared artifacts.
- [Native capsule `release-v3-0-0-20261109`](release-v3-0-0-20261109/manifest.json): the independently qualified native source `47fc8bcbbb2fbc99e46828101c1eb9a09a820e65`. Its analytical CSV was compared with the CI capsule across all 300 rows, with zero observed numeric differences.

Each capsule remains immutable and retains its own source/runtime provenance. A capsule's explicitly labelled copied historical manuscript is not a new full-paper render. Current reviewed full manuscripts and their input/resource identities are identified separately by [manuscript provenance](../papers/manuscripts.provenance.json); deterministic analytical replay is not empirical replication or byte-identical PDF/plot output.

## Historical runs

The [CI report](ci-42548062547-1/reports/complexity_energetics_generated.md)
and [native release report](release-v3-0-0-20261109/reports/complexity_energetics_generated.md)
provide newer examples with working local images. See the
[CI source report](ci-42548062547-1/papers/complexity_energetics/out/Generated.md)
and [release source report](release-v3-0-0-20261109/papers/complexity_energetics/out/Generated.md)
for their companion documents.

Each archive preserves all 82 tracked files in the corresponding directory
at [commit 82eb4118](https://github.com/docxology/ant_stack/tree/82eb4118b380b55c8b86fbf986d9ecc7067a308f/outputs).
The same two directory trees appear in tags `v3.0.0` and `v3.0.1`.
Keep these run IDs reserved. Choose a fresh ID for new work.

| Archive | Run date (UTC) | Producer | Original bytes |
| --- | --- | --- | ---: |
| [example-run](example-run/example-run.tar.gz) | 2026-08-28 | 2.0.0 | 7,324,134 |
| [test-run](test-run/test-run.tar.gz) | 2026-05-18 | 1.0.0 | 7,273,115 |

From the repository root, compare `shasum -a 256 outputs/*-run/*.tar.gz`
with the SHA-256 values below. List the paths with
`tar -tzf outputs/example-run/example-run.tar.gz`. To inspect the files,
extract only into a fresh directory, keeping the `outputs/<run_id>/` prefix.

```text
5c7c8a141ccaad6db63ad5bbb281b70266796f1690c6cae32b340924445b4c55  outputs/example-run/example-run.tar.gz
4603b3de3c075ff2a28c6f2d4cd9479ecef41e0ca34a838bf1399fbd57802490  outputs/test-run/test-run.tar.gz
```

The archives preserve the original Git paths, modes and bytes. Archive
headers omit host identity and use a fixed timestamp. The
[archive tests](../tests/antstack_core/test_run_archives.py) compare every
member with a fingerprint of the original tree without extracting files.

Both runs recorded uncommitted producer changes. Their reports contain
machine-specific image paths. The old manifests also differ from the
stored bytes in four distinct files for `example-run` and five for
`test-run`. In each run, three CSV hashes match with CRLF line endings
and the recorded log hash matches the prefix before the final 120 bytes.
The `test-run` input manifest at `data/raw/complexity_energetics_manifest.yaml`
is one byte shorter than recorded. These differences remain in the archives.
