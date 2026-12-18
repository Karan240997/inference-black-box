"""Test the exported static artifact in Chromium, with networking disabled.

python -m pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py

Optional: set CHROMIUM_BINARY to an already-installed Chromium executable.
"""
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def assert_totals(page, fifo, deadline):
    cards = page.locator("#cards article")
    expect(cards.nth(0)).to_contain_text(fifo)
    expect(cards.nth(1)).to_contain_text(deadline)


def exercise(browser, entry, size, keyboard):
    context = browser.new_context(
        offline=True,
        service_workers="block",
        viewport={"width": size[0], "height": size[1]},
    )
    page = context.new_page()
    requests = []
    failures = []
    page.on("request", lambda req: requests.append(req.url) if req.url.startswith(("https://", "http://")) else None)
    page.on("requestfailed", lambda req: failures.append(req.url))
    page.on("pageerror", lambda exc: failures.append(str(exc)))
    page.goto(entry.as_uri())
    expect(page).to_have_title("Inference Black Box | Replay console")
    worker_loss = page.get_by_role("radio", name="Worker loss")
    expect(worker_loss).to_be_checked()
    assert_totals(page, "17 / 72 offered on time", "42 / 72 offered on time")
    expect(page.locator("#cards article").nth(0)).to_contain_text("896 ms (n=46)")
    expect(page.locator("#cards article").nth(1)).to_contain_text("415 ms (n=42)")
    expect(page.locator("#chart")).to_contain_text("worker 0 offline")
    expect(page.locator("#clock-stats")).to_have_text("By this clock: 72 offered · FIFO 17 on time · Deadline 42 on time")
    for tenant in ("premium", "standard"):
        expect(page.locator("#tenants")).to_contain_text(tenant)

    if keyboard:
        page.keyboard.press("Tab")
        expect(page.get_by_role("link", name="Skip to replay")).to_be_focused()
        page.keyboard.press("Tab")
        expect(page.get_by_role("link", name="BLACK BOX / INFERENCE SYSTEMS")).to_be_focused()
        page.keyboard.press("Tab")
        expect(worker_loss).to_be_focused()
        page.keyboard.press("ArrowLeft")
    else:
        page.get_by_text("Traffic burst", exact=True).click()
    expect(page.get_by_role("radio", name="Traffic burst")).to_be_checked()
    assert_totals(page, "27 / 72 offered on time", "45 / 72 offered on time")
    expect(page.locator("#chart")).not_to_contain_text("worker 0 offline")

    page.get_by_label("Plot").select_option("queue")
    expect(page.get_by_role("img", name="Waiting requests across the replay")).to_be_visible()
    expect(page.locator("#chart-note")).to_contain_text("Running requests are not included")
    page.get_by_label("Plot").select_option("tokens")
    expect(page.get_by_role("img", name="Cumulative on-time first tokens across the replay")).to_be_visible()
    page.get_by_label("Tenant").select_option("standard")
    page.get_by_label("View").select_option("changed")
    count = page.locator("#request-count")
    expect(count).not_to_contain_text("0 of 72")
    request_buttons = page.locator("#requests button")
    expect(request_buttons.first).to_be_visible()
    first_id = request_buttons.first.inner_text()
    request_buttons.first.focus()
    page.keyboard.press("Enter")
    expect(request_buttons.first).to_be_focused()
    expect(page.locator("#request-detail h3")).to_contain_text(first_id)
    expect(page.locator("#request-detail h3")).to_contain_text("standard")
    expect(page.locator("#request-detail")).to_contain_text("Offered")

    clock = page.get_by_role("slider", name="REPLAY CLOCK")
    clock.focus()
    page.keyboard.press("Home")
    expect(clock).to_have_value("0")
    expect(page.locator("#clock-stats")).to_have_text("By this clock: 1 offered · FIFO 0 on time · Deadline 0 on time")
    expect(page.locator("#trace-fifo")).to_have_text("No events yet at this clock position.")
    assert_totals(page, "27 / 72 offered on time", "45 / 72 offered on time")
    page.keyboard.press("End")
    expect(clock).to_have_value("2800")
    expect(page.locator("#trace-fifo")).to_contain_text("Offered")

    play = page.get_by_role("button", name="Play replay")
    play.click()
    pause = page.get_by_role("button", name="Pause replay")
    expect(pause).to_be_visible()
    pause.click()
    expect(play).to_be_visible()
    play.click()
    expect(play).to_be_visible(timeout=7000)
    expect(clock).to_have_value("2800")

    page.get_by_text("Steady traffic", exact=True).click()
    assert_totals(page, "39 / 40 offered on time", "39 / 40 offered on time")
    page.get_by_label("View").select_option("changed")
    expect(count).to_contain_text("0 of 40 matched")
    expect(page.locator("#request-detail")).to_contain_text("No requests match")
    page.get_by_label("View").select_option("all")
    page.get_by_role("button", name="Next").click()
    expect(page.locator("#page")).to_have_text("2 / 5")
    page.get_by_role("button", name="Prev").click()
    expect(page.locator("#page")).to_have_text("1 / 5")
    # When the focused button disables itself, keep keyboard navigation in the pager.
    next_page, prev_page = page.locator("#next"), page.locator("#prev")
    next_page.focus()
    for n in range(2, 6):
        page.keyboard.press("Enter")
        expect(page.locator("#page")).to_have_text(f"{n} / 5")
    expect(next_page).to_be_disabled()
    expect(prev_page).to_be_focused()
    for n in range(4, 0, -1):
        page.keyboard.press("Enter")
        expect(page.locator("#page")).to_have_text(f"{n} / 5")
    expect(prev_page).to_be_disabled()
    expect(next_page).to_be_focused()
    assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth"), "horizontal page overflow"
    assert not requests and not failures, (requests, failures)
    screenshot_dir = os.getenv("SCREENSHOT_DIR")
    if screenshot_dir:
        page.get_by_text("Worker loss", exact=True).click()
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(Path(screenshot_dir) / f"worker-loss-{size[0]}.png"), full_page=True)
    context.close()
    print(f"PASS offline Chromium {size[0]}×{size[1]} ({'keyboard' if keyboard else 'pointer'})")


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "web" / "index.html"
    entry = Path(os.getenv("REPLAY_ENTRY", str(default))).resolve()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, executable_path=os.getenv("CHROMIUM_BINARY"),
            args=["--disable-background-networking"],
        )
        print(f"Chromium {browser.version}")
        for size, keyboard in [((1280, 900), True), ((390, 844), False)]:
            exercise(browser, entry, size, keyboard)
        browser.close()
