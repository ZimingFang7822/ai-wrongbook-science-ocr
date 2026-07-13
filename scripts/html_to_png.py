"""Batch render reconstructed HTML files to PNG images using Playwright."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def find_html_files(root_dir: Path) -> list[Path]:
    """Recursively find all *_reconstructed.html files under root_dir."""
    return sorted(root_dir.rglob("*_reconstructed.html"))


def render_html_to_png(html_path: Path, page) -> bool:
    """Render a single HTML file to PNG. Returns True on success."""
    png_path = html_path.with_name(html_path.stem + "_rendered.png")
    file_url = html_path.resolve().as_uri()
    try:
        page.goto(file_url, wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(500)
        page.screenshot(path=str(png_path), full_page=True, type="png")
        print(f"  OK   {html_path.parent.name}/{html_path.name}")
        return True
    except Exception as exc:
        print(f"  FAIL {html_path.parent.name}/{html_path.name}: {exc}")
        return False


def main():
    batch_dir = Path(
        r"D:\py\fzm\ai-wrongbook-demo\ai-wrongbook-demo\ai-wrongbook-demo\data\demo\generated\batch_test"
    )
    if not batch_dir.exists():
        print(f"Directory not found: {batch_dir}")
        sys.exit(1)

    html_files = find_html_files(batch_dir)
    print(f"Found {len(html_files)} HTML files to render.\n")

    ok_count = 0
    fail_count = 0

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 1600})
        for html_path in html_files:
            if render_html_to_png(html_path, page):
                ok_count += 1
            else:
                fail_count += 1
        browser.close()

    print(f"\nDone: {ok_count} succeeded, {fail_count} failed out of {len(html_files)} total.")


if __name__ == "__main__":
    main()
