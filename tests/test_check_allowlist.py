"""Tests for scripts/check_allowlist.py (dated audit allowlist)."""

import json
from datetime import date
from pathlib import Path

import pytest

from scripts.check_allowlist import (
    ExpiredAllowlistEntry,
    InvalidAllowlistEntry,
    ignore_args,
    load,
    main,
)

TODAY = date(2026, 12, 18)


def entry(id_: str, expires: str = "2099-01-01") -> str:
    return (
        f"id = '{id_}'\nadded = 2026-12-18\nexpires = {expires}\nowner_branch = 'chore/backend-deps'\nreason = 'test'\n"
    )


def write_raw(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "allowlist.toml"
    p.write_text(text)
    return p


def write_allowlist(tmp_path: Path, pip: list[str] | None = None, npm: list[str] | None = None) -> Path:
    text = "".join(f"[[pip]]\n{e}\n" for e in pip or []) + "".join(f"[[npm]]\n{e}\n" for e in npm or [])
    return write_raw(tmp_path, text)


def test_pip_args(tmp_path: Path) -> None:
    p = write_allowlist(tmp_path, pip=[entry("GHSA-1")])
    assert ignore_args(load(p), "pip", today=TODAY) == ["--ignore-vuln", "GHSA-1"]


def test_npm_args(tmp_path: Path) -> None:
    p = write_allowlist(tmp_path, npm=[entry("GHSA-9")])
    assert ignore_args(load(p), "npm", today=TODAY) == ["--allowlist", "GHSA-9"]


def test_expired_entry_fails(tmp_path: Path) -> None:
    p = write_allowlist(tmp_path, pip=[entry("GHSA-2", expires="2026-12-01")])
    with pytest.raises(ExpiredAllowlistEntry, match="GHSA-2"):
        ignore_args(load(p), "pip", today=TODAY)


def test_expiring_today_fails(tmp_path: Path) -> None:
    p = write_allowlist(tmp_path, pip=[entry("GHSA-3", expires="2026-12-18")])
    with pytest.raises(ExpiredAllowlistEntry):
        ignore_args(load(p), "pip", today=TODAY)


def test_other_ecosystem_expiry_does_not_fail(tmp_path: Path) -> None:
    p = write_allowlist(tmp_path, pip=[entry("GHSA-2", expires="2026-12-01")], npm=[entry("GHSA-9")])
    assert ignore_args(load(p), "npm", today=TODAY) == ["--allowlist", "GHSA-9"]


def test_missing_field_rejected(tmp_path: Path) -> None:
    with pytest.raises(InvalidAllowlistEntry):
        load(write_raw(tmp_path, "[[pip]]\nid='X'\n"))


def test_string_date_rejected(tmp_path: Path) -> None:
    text = entry("X").replace("expires = 2099-01-01", "expires = '2099-01-01'")
    with pytest.raises(InvalidAllowlistEntry):
        load(write_raw(tmp_path, f"[[pip]]\n{text}"))


def test_empty_file_gives_no_args(tmp_path: Path) -> None:
    assert ignore_args(load(write_raw(tmp_path, "")), "pip", today=TODAY) == []


def test_unknown_ecosystem_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ecosystem"):
        ignore_args(load(write_raw(tmp_path, "")), "gem", today=TODAY)


def test_main_prints_args_on_one_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_allowlist(tmp_path, pip=[entry("A"), entry("B")])
    assert main(["--ecosystem", "pip", "--file", str(p)]) == 0
    assert capsys.readouterr().out == "--ignore-vuln A --ignore-vuln B\n"


def test_main_exits_1_and_lists_expired(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_allowlist(tmp_path, pip=[entry("OLD", expires="2020-01-01")])
    assert main(["--ecosystem", "pip", "--file", str(p)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "OLD" in captured.err


def test_main_npm_writes_audit_ci_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_allowlist(tmp_path, npm=[entry("GHSA-9"), entry("GHSA-8")])
    base = tmp_path / "base.jsonc"
    base.write_text('{"moderate": true}')
    out = tmp_path / "generated.json"
    argv = ["--ecosystem", "npm", "--file", str(p), "--base-config", str(base), "--out", str(out)]
    assert main(argv) == 0
    assert capsys.readouterr().out == f"--config {out}\n"
    assert json.loads(out.read_text()) == {"moderate": True, "allowlist": ["GHSA-9", "GHSA-8"]}


def test_main_npm_expired_writes_nothing(tmp_path: Path) -> None:
    p = write_allowlist(tmp_path, npm=[entry("OLD", expires="2020-01-01")])
    out = tmp_path / "generated.json"
    assert main(["--ecosystem", "npm", "--file", str(p), "--out", str(out)]) == 1
    assert not out.exists()
