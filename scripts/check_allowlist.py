"""Emit audit ignore arguments from security/allowlist.toml, failing on expired entries.

Usage: python scripts/check_allowlist.py --ecosystem {pip,npm}

Prints the audit arguments for unexpired entries on one line.
pip: ``--ignore-vuln <id>`` per entry.
npm: audit-ci 8 takes only ``--config``, so the base config (frontend/audit-ci.jsonc) plus an
``allowlist`` of the entry ids is written to --out and ``--config <out>`` is printed.
Exits 1, printing the problem to stderr, if any entry for the ecosystem is expired
(``expires`` <= today) or malformed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "security" / "allowlist.toml"
DEFAULT_NPM_BASE = ROOT / "frontend" / "audit-ci.jsonc"
DEFAULT_NPM_OUT = ROOT / "frontend" / "audit-ci.generated.json"
FLAGS = {"pip": "--ignore-vuln", "npm": "--allowlist"}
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
    unknown = set(data) - set(FLAGS)
    if unknown:
        raise InvalidAllowlistEntry(f"unknown top-level table(s): {', '.join(sorted(unknown))}")
    return {eco: [_parse_entry(eco, i, raw) for i, raw in enumerate(data.get(eco, []))] for eco in FLAGS}


def ignore_args(entries: dict[str, list[Entry]], ecosystem: str, today: date) -> list[str]:
    if ecosystem not in FLAGS:
        raise ValueError(f"unknown ecosystem {ecosystem!r}; expected one of {sorted(FLAGS)}")
    selected = entries.get(ecosystem, [])
    expired = [e.id for e in selected if e.expires <= today]
    if expired:
        raise ExpiredAllowlistEntry(f"expired {ecosystem} allowlist entries: {', '.join(expired)}")
    return [arg for e in selected for arg in (FLAGS[ecosystem], e.id)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecosystem", required=True, choices=sorted(FLAGS))
    parser.add_argument("--file", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_NPM_BASE, help="npm only: audit-ci base config")
    parser.add_argument("--out", type=Path, default=DEFAULT_NPM_OUT, help="npm only: generated audit-ci config")
    args = parser.parse_args(argv)
    try:
        out = ignore_args(load(args.file), args.ecosystem, today=date.today())
    except AllowlistError as exc:
        print(f"allowlist check failed: {exc}", file=sys.stderr)
        return 1
    if args.ecosystem == "npm":
        config = json.loads(args.base_config.read_text())
        config["allowlist"] = out[1::2]
        args.out.write_text(json.dumps(config, indent=2) + "\n")
        out = ["--config", str(args.out)]
    print(" ".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
