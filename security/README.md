# Dependency-audit allowlist

`allowlist.toml` lists audit findings that CI tolerates until a dated expiry. The `audit` job
in `.github/workflows/ci.yml` passes the unexpired IDs to pip-audit (`--ignore-vuln`) and
audit-ci (`allowlist`) via `scripts/check_allowlist.py`, which:

- **fails** the job when an entry's `expires` is today or earlier;
- prints a GitHub `::warning::` for entries expiring within 14 days (CI also runs weekly, so
  these surface without a PR).

Policy: fix a finding in-branch when a patch-level bump (same major.minor) suffices and the
tests still pass. Otherwise allowlist it with an `owner_branch` that will resolve it.
Metric-affecting packages (nltk, numpy, scipy, numba, librosa) stay pinned even with a patch
fix, until M3 bumps them behind a metric-parity check.

## Regenerate after changing dependencies

Run the audits **without** ignore flags, writing JSON outside the repo, then regenerate:

```bash
OUT="$(mktemp -d)"
uv export --locked --no-hashes --no-emit-project \
  | sed -E 's/==([0-9][0-9.]*)\+cpu/==\1/' \
  | uv run pip-audit -r /dev/stdin --no-deps --disable-pip --strict --format json -o "$OUT/pip.json"
(cd frontend && npm audit --json > "$OUT/npm.json")
uv run python scripts/generate_allowlist.py --pip-audit "$OUT/pip.json" --npm-audit "$OUT/npm.json"
```

Both audits exit non-zero when they find anything; that is expected here. The generator:

- keeps `added` and `expires` for IDs already listed, and dates new IDs today + 60 days;
- drops IDs the audits no longer report and prints them as `stale ... dropped`;
- warns about non-metric pip findings that a patch-level bump would fix (apply the bump
  instead of allowlisting, unless it breaks tests).

Review the diff before committing; never hand-edit IDs.

## Renew an entry

When a fix is still unavailable near expiry, renew deliberately: edit that entry's `expires`
(at most 60 days ahead) and, if the situation changed, its `reason`. Regeneration preserves
the edited dates.
