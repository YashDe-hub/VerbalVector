"""Tests for scripts/generate_allowlist.py (allowlist regeneration from audit JSON)."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from scripts.check_allowlist import Entry, load
from scripts.generate_allowlist import (
    Finding,
    collect_npm,
    collect_pip,
    has_patch_fix,
    main,
    render,
    stale_ids,
)

TODAY = date(2026, 12, 21)


def pip_report(*deps: tuple[str, str, list[tuple[str, list[str]]]]) -> dict[str, Any]:
    return {
        "dependencies": [
            {"name": name, "version": ver, "vulns": [{"id": vid, "fix_versions": fixes} for vid, fixes in vulns]}
            for name, ver, vulns in deps
        ],
        "fixes": [],
    }


def npm_via(name: str, ghsa: str, severity: str = "moderate") -> dict[str, Any]:
    return {"name": name, "url": f"https://github.com/advisories/{ghsa}", "severity": severity}


def npm_report(*vulns: tuple[str, list[Any]]) -> dict[str, Any]:
    return {
        "vulnerabilities": {name: {"name": name, "via": via, "nodes": [f"node_modules/{name}"]} for name, via in vulns}
    }


def npm_lock(**versions: str) -> dict[str, Any]:
    return {"packages": {f"node_modules/{name}": {"version": ver} for name, ver in versions.items()}}


def existing_entry(id_: str, added: date, expires: date) -> Entry:
    return Entry(id_, added, expires, "chore/backend-deps", "old reason")


# --- collect_pip -------------------------------------------------------------------------------


def test_collect_pip_reads_ids_versions_and_fixes() -> None:
    report = pip_report(("aiohttp", "3.11.16", [("PYSEC-1", ["3.13.4"])]), ("idna", "3.10", []))
    assert collect_pip(report) == [Finding("pip", "PYSEC-1", "aiohttp", "3.11.16", ("3.13.4",))]


def test_collect_pip_skips_dependencies_without_vulns_key() -> None:
    report = {"dependencies": [{"name": "torch", "version": "2.6.0", "skip_reason": "not on PyPI"}]}
    assert collect_pip(report) == []


# --- collect_npm -------------------------------------------------------------------------------


def test_collect_npm_takes_own_moderate_plus_advisories_with_lockfile_version() -> None:
    report = npm_report(
        ("axios", [npm_via("axios", "GHSA-aaaa", "high")]),
        # A string `via` is a transitive pointer to another package's advisory, not a new one.
        ("form-data", ["axios", npm_via("form-data", "GHSA-bbbb", "critical")]),
        ("@eslint/plugin-kit", [npm_via("@eslint/plugin-kit", "GHSA-low", "low")]),
    )
    lock = npm_lock(axios="1.9.0", **{"form-data": "4.0.2", "@eslint/plugin-kit": "0.2.8"})
    assert collect_npm(report, lock) == [
        Finding("npm", "GHSA-aaaa", "axios", "1.9.0", ()),
        Finding("npm", "GHSA-bbbb", "form-data", "4.0.2", ()),
    ]


def test_collect_npm_ignores_advisory_named_for_a_different_package() -> None:
    report = npm_report(("vite", [npm_via("esbuild", "GHSA-cccc")]))
    assert collect_npm(report, npm_lock(vite="6.3.1")) == []


def test_collect_npm_skips_vulns_without_installed_nodes() -> None:
    report = {"vulnerabilities": {"x": {"name": "x", "via": [npm_via("x", "GHSA-dddd")], "nodes": []}}}
    assert collect_npm(report, npm_lock()) == []


# --- render ------------------------------------------------------------------------------------


def test_render_round_trips_through_check_allowlist_load(tmp_path: Path) -> None:
    findings = [
        Finding("pip", "CVE-1", "pillow", "11.1.0", ("12.0.0",)),
        Finding("npm", "GHSA-aaaa", "axios", "1.9.0", ()),
    ]
    out = tmp_path / "allowlist.toml"
    out.write_text(render(findings, {}, TODAY))
    loaded = load(out)
    assert [e.id for e in loaded["pip"]] == ["CVE-1"]
    assert [e.id for e in loaded["npm"]] == ["GHSA-aaaa"]
    assert loaded["npm"][0].owner_branch == "chore/frontend-majors"


def test_render_new_ids_get_today_and_sixty_day_expiry(tmp_path: Path) -> None:
    out = tmp_path / "allowlist.toml"
    out.write_text(render([Finding("pip", "CVE-1", "pillow", "11.1.0", ())], {}, TODAY))
    (entry,) = load(out)["pip"]
    assert (entry.added, entry.expires) == (TODAY, date(2027, 2, 19))


def test_render_preserves_dates_of_existing_ids(tmp_path: Path) -> None:
    existing = {"pip": [existing_entry("CVE-1", date(2026, 12, 18), date(2027, 2, 16))], "npm": []}
    out = tmp_path / "allowlist.toml"
    out.write_text(render([Finding("pip", "CVE-1", "pillow", "11.1.0", ())], existing, TODAY))
    (entry,) = load(out)["pip"]
    assert (entry.added, entry.expires) == (date(2026, 12, 18), date(2027, 2, 16))


@pytest.mark.parametrize(
    ("package", "owner", "reason_part"),
    [
        ("torch", "chore/torch-speechbrain", "torch 2.6.0"),
        ("speechbrain", "chore/torch-speechbrain", "speechbrain 2.6.0"),
        ("deepgram-sdk", "chore/deepgram-sdk-7", "deepgram-sdk 2.6.0"),
        ("pillow", "chore/backend-deps", "pillow 2.6.0"),
        ("NumPy", "chore/backend-deps", "metric-affecting; bump in M3 with metric-parity check"),
        ("librosa", "chore/backend-deps", "metric-affecting; bump in M3 with metric-parity check"),
    ],
)
def test_render_assigns_owner_and_reason_by_package(tmp_path: Path, package: str, owner: str, reason_part: str) -> None:
    out = tmp_path / "allowlist.toml"
    out.write_text(render([Finding("pip", "CVE-1", package, "2.6.0", ())], {}, TODAY))
    (entry,) = load(out)["pip"]
    assert entry.owner_branch == owner
    assert reason_part in entry.reason


def test_render_reason_lists_fix_versions_when_known(tmp_path: Path) -> None:
    out = tmp_path / "allowlist.toml"
    out.write_text(render([Finding("pip", "CVE-1", "pillow", "11.1.0", ("12.1.0", "11.3.0"))], {}, TODAY))
    assert "fixed in 12.1.0, 11.3.0" in load(out)["pip"][0].reason


@pytest.mark.parametrize(
    ("version", "fixes", "expected"),
    [
        ("2.32.3", ("2.32.4",), True),
        ("2.32.3", ("2.33.0",), False),
        ("0.6.1", ("0.4.0", "0.6.2"), True),
        ("1.0", (), False),
    ],
)
def test_has_patch_fix(version: str, fixes: tuple[str, ...], expected: bool) -> None:
    assert has_patch_fix(Finding("pip", "CVE-1", "requests", version, fixes)) is expected


def test_render_reason_flags_an_unapplied_patch_fix(tmp_path: Path) -> None:
    out = tmp_path / "allowlist.toml"
    out.write_text(render([Finding("pip", "CVE-1", "requests", "2.32.3", ("2.32.4",))], {}, TODAY))
    assert load(out)["pip"][0].reason.startswith("patch-level fix not applied")


def test_render_reason_without_patch_fix(tmp_path: Path) -> None:
    out = tmp_path / "allowlist.toml"
    out.write_text(render([Finding("pip", "CVE-1", "pillow", "11.1.0", ("12.0.0",))], {}, TODAY))
    assert load(out)["pip"][0].reason == (
        "no patch-level fix; resolved by the chore/backend-deps upgrade; fixed in 12.0.0. Affects pillow 11.1.0."
    )


def test_render_merges_an_id_reported_for_several_packages(tmp_path: Path) -> None:
    findings = [
        Finding("pip", "CVE-1", "torchaudio", "2.6.0", ()),
        Finding("pip", "CVE-1", "torch", "2.6.0", ()),
    ]
    out = tmp_path / "allowlist.toml"
    out.write_text(render(findings, {}, TODAY))
    (entry,) = load(out)["pip"]
    assert "torch 2.6.0, torchaudio 2.6.0" in entry.reason


def test_render_is_deterministic_and_sorted() -> None:
    a = Finding("pip", "CVE-2", "pillow", "11.1.0", ())
    b = Finding("pip", "CVE-1", "pillow", "11.1.0", ())
    text = render([a, b], {}, TODAY)
    assert text == render([b, a], {}, TODAY)
    assert text.index('"CVE-1"') < text.index('"CVE-2"')


# --- stale_ids ---------------------------------------------------------------------------------


def test_stale_ids_lists_allowlisted_ids_the_audit_no_longer_reports() -> None:
    existing = {
        "pip": [existing_entry("CVE-1", TODAY, TODAY), existing_entry("CVE-GONE", TODAY, TODAY)],
        "npm": [existing_entry("GHSA-GONE", TODAY, TODAY)],
    }
    findings = [Finding("pip", "CVE-1", "pillow", "11.1.0", ())]
    assert stale_ids(findings, existing) == {"pip": ["CVE-GONE"], "npm": ["GHSA-GONE"]}


# --- main --------------------------------------------------------------------------------------


def test_main_warns_about_unapplied_patch_fixes_except_metric_packages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pip_json = tmp_path / "pip.json"
    report = pip_report(("requests", "2.32.3", [("CVE-R", ["2.32.4"])]), ("numpy", "2.1.3", [("CVE-N", ["2.1.4"])]))
    pip_json.write_text(json.dumps(report))
    npm_json = tmp_path / "npm.json"
    npm_json.write_text(json.dumps({"vulnerabilities": {}}))
    argv = ["--pip-audit", str(pip_json), "--npm-audit", str(npm_json), "--file", str(tmp_path / "a.toml")]
    assert main(argv, today=TODAY) == 0
    err = capsys.readouterr().err
    assert "CVE-R: requests 2.32.3 has a patch-level fix (2.32.4)" in err
    assert "CVE-N" not in err


def test_main_writes_allowlist_and_reports_stale(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pip_json = tmp_path / "pip.json"
    pip_json.write_text(json.dumps(pip_report(("pillow", "11.1.0", [("CVE-1", [])]))))
    npm_json = tmp_path / "npm.json"
    npm_json.write_text(json.dumps(npm_report(("axios", [npm_via("axios", "GHSA-aaaa")]))))
    lock = tmp_path / "package-lock.json"
    lock.write_text(json.dumps(npm_lock(axios="1.9.0")))
    out = tmp_path / "allowlist.toml"
    out.write_text(
        "[[pip]]\nid = 'CVE-GONE'\nadded = 2026-12-18\nexpires = 2027-02-16\n"
        "owner_branch = 'chore/backend-deps'\nreason = 'x'\n"
    )
    argv = ["--pip-audit", str(pip_json), "--npm-audit", str(npm_json), "--npm-lock", str(lock), "--file", str(out)]
    assert main(argv, today=TODAY) == 0
    loaded = load(out)
    assert [e.id for e in loaded["pip"]] == ["CVE-1"]
    assert [e.id for e in loaded["npm"]] == ["GHSA-aaaa"]
    err = capsys.readouterr().err
    assert "stale pip entry CVE-GONE" in err
    assert "patch-level fix" not in err
    assert "pip: 1 ids" in err
