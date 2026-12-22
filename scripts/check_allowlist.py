"""Emit audit ignore arguments from security/allowlist.toml, failing on expired entries.

Usage: python scripts/check_allowlist.py --ecosystem {pip,npm}

Prints the audit arguments for unexpired entries on one line.
pip: ``--ignore-vuln <id>`` per entry.
npm: audit-ci 8 takes only ``--config``, so the base config (frontend/audit-ci.json) plus an
``allowlist`` of the entry ids is written to --out (default: a fresh temp dir, outside the
repo) and ``--config <out>`` is printed.
Entries expiring within 14 days print a GitHub ``::warning::`` to stderr without failing.
Exits 1, printing the problem to stderr, if any entry for the ecosystem is expired
(``expires`` <= today) or malformed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "security" / "allowlist.toml"
DEFAULT_NPM_BASE = ROOT / "frontend" / "audit-ci.json"
ECOSYSTEMS = ("pip", "npm")
WARN_WINDOW = timedelta(days=14)
STR_FIELDS = ("id", "owner_branch", "reason")
DATE_FIELDS = ("added", "expires")


class AllowlistError(Exception):
    """Base class for allowlist failures."""


class ExpiredAllowlistEntry(AllowlistError):
    """One or more allowlist entries are past their expiry date."""


class InvalidAllowlistEntry(AllowlistError):
    """An allowlist entry is missing a required field or has a field of the wrong type."""


@dataclass(frozen=True)
class Entry:
    id: str
    added: date
    expires: date
    owner_branch: str
    reason: str


def _parse_entry(ecosystem: str, index: int, raw: object) -> Entry:
    where = f"[[{ecosystem}]] #{index + 1}"
    if not isinstance(raw, dict):
        raise InvalidAllowlistEntry(f"{where}: expected a table")
    missing = [f for f in (*STR_FIELDS, *DATE_FIELDS) if f not in raw]
    if missing:
        raise InvalidAllowlistEntry(f"{where}: missing field(s) {', '.join(missing)}")
    for f in STR_FIELDS:
        if not isinstance(raw[f], str) or not raw[f].strip():
            raise InvalidAllowlistEntry(f"{where}: '{f}' must be a non-empty string")
    for f in DATE_FIELDS:
        # TOML dates only; a quoted string would silently skip expiry comparison.
        if type(raw[f]) is not date:
            raise InvalidAllowlistEntry(f"{where}: '{f}' must be a TOML date (YYYY-MM-DD, unquoted)")
    return Entry(raw["id"], raw["added"], raw["expires"], raw["owner_branch"], raw["reason"])


def load(path: Path) -> dict[str, list[Entry]]:
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    unknown = set(data) - set(ECOSYSTEMS)
    if unknown:
        raise InvalidAllowlistEntry(f"unknown top-level table(s): {', '.join(sorted(unknown))}")
    return {eco: [_parse_entry(eco, i, raw) for i, raw in enumerate(data.get(eco, []))] for eco in ECOSYSTEMS}


def _selected(entries: dict[str, list[Entry]], ecosystem: str) -> list[Entry]:
    if ecosystem not in ECOSYSTEMS:
        raise ValueError(f"unknown ecosystem {ecosystem!r}; expected one of {sorted(ECOSYSTEMS)}")
    return entries.get(ecosystem, [])


def ignore_ids(entries: dict[str, list[Entry]], ecosystem: str, today: date) -> list[str]:
    """IDs to ignore for ``ecosystem``; raises ExpiredAllowlistEntry if any entry has expired."""
    selected = _selected(entries, ecosystem)
    expired = [e.id for e in selected if e.expires <= today]
    if expired:
        raise ExpiredAllowlistEntry(f"expired {ecosystem} allowlist entries: {', '.join(expired)}")
    return [e.id for e in selected]


def expiring_soon(entries: dict[str, list[Entry]], ecosystem: str, today: date) -> list[Entry]:
    """Unexpired entries for ``ecosystem`` that expire within WARN_WINDOW of ``today``."""
    return [e for e in _selected(entries, ecosystem) if today < e.expires <= today + WARN_WINDOW]


def main(argv: list[str] | None = None, today: date | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecosystem", required=True, choices=ECOSYSTEMS)
    parser.add_argument("--file", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_NPM_BASE, help="npm only: audit-ci base config")
    parser.add_argument("--out", type=Path, help="npm only: generated audit-ci config (default: in a temp dir)")
    args = parser.parse_args(argv)
    today = today or date.today()
    try:
        entries = load(args.file)
        ids = ignore_ids(entries, args.ecosystem, today)
    except AllowlistError as exc:
        print(f"allowlist check failed: {exc}", file=sys.stderr)
        return 1
    # stderr, not stdout: CI captures stdout as the audit arguments. GitHub still renders it.
    for e in expiring_soon(entries, args.ecosystem, today):
        days = (e.expires - today).days
        print(
            f"::warning title=Allowlist entry expiring::{args.ecosystem} {e.id} expires {e.expires} (in {days} days)",
            file=sys.stderr,
        )
    if args.ecosystem == "pip":
        print(" ".join(f"--ignore-vuln {id_}" for id_ in ids))
    else:
        config = json.loads(args.base_config.read_text())
        config["allowlist"] = ids
        out = args.out or Path(tempfile.mkdtemp(prefix="audit-ci-")) / "audit-ci.json"
        out.write_text(json.dumps(config, indent=2) + "\n")
        print(f"--config {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
