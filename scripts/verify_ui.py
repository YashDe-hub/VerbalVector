"""Drive the frontend headlessly: upload an audio file, wait for the outcome, screenshot it.

Playwright is not a project dependency; run it as an ephemeral overlay (see
.claude/skills/verify/SKILL.md for the pinned version):

    uv run --with playwright==<ver> python scripts/verify_ui.py talk.wav --shot out/result.png
    uv run --with playwright==<ver> python scripts/verify_ui.py talk.wav --shot out/fail.png --expect error

Exit 0 when the page reaches the expected outcome ("result": the results view with its
"Analyze Another" button; "error": the red "Error: ..." banner), 1 otherwise. Prints the
visible outcome text either way, and always saves the screenshot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

RESULT_TEXT = "Analyze Another"
ERROR_PREFIX = "Error:"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--url", default="http://localhost:5173")
    parser.add_argument("--shot", type=Path, required=True, help="screenshot path (.png)")
    parser.add_argument("--expect", choices=("result", "error"), default="result")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    args = parser.parse_args(argv)

    args.shot.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(args.url)
        page.locator('input[type="file"]').first.set_input_files(str(args.audio))

        result = page.get_by_text(RESULT_TEXT).first
        error = page.get_by_text(ERROR_PREFIX).first
        outcome = "timeout"
        try:
            result.or_(error).wait_for(timeout=args.timeout_s * 1000)
            outcome = "result" if result.is_visible() else "error"
        except PlaywrightTimeout:
            pass

        page.screenshot(path=str(args.shot), full_page=True)
        if outcome == "error":
            print(f"outcome: error — {error.locator('xpath=..').inner_text()}")
        elif outcome == "result":
            print("outcome: result")
            print(page.locator("main, body").first.inner_text()[:1500])
        else:
            print(f"outcome: timeout after {args.timeout_s}s")
        print(f"screenshot: {args.shot}")
        browser.close()

    return 0 if outcome == args.expect else 1


if __name__ == "__main__":
    sys.exit(main())
