"""Optional browser check: requires Playwright and Microsoft Edge on Windows."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check_source_divider(page, output):
    divider = page.locator(".source-divider")
    panel = page.locator(".st-key-source_panel")
    divider.wait_for()
    assert page.locator(".st-key-source_width_control").count() == 0
    bounds = divider.bounding_box()
    x, y = bounds["x"] + bounds["width"] / 2, bounds["y"] + 100
    page.mouse.dblclick(x, y)
    initial = panel.bounding_box()["width"]
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 150, y, steps=15)
    enlarged = panel.bounding_box()["width"]
    assert enlarged > initial + 100, (initial, enlarged)
    page.mouse.up()
    assert page.locator("body.source-resizing").count() == 0
    page.screenshot(path=str(output / "desktop-divider-drag.png"), full_page=True)
    saved = page.evaluate("localStorage.getItem('paperpilot.sourceWidth')")
    page.reload()
    divider.wait_for(timeout=45000)
    page.wait_for_timeout(500)
    assert abs(panel.bounding_box()["width"] - enlarged) < 2
    assert page.evaluate("localStorage.getItem('paperpilot.sourceWidth')") == saved
    divider.focus()
    divider.press("Home")
    assert divider.get_attribute("aria-valuenow") == "25"
    divider.press("End")
    assert divider.get_attribute("aria-valuenow") == "55"
    bounds = divider.bounding_box()
    page.mouse.dblclick(bounds["x"] + bounds["width"] / 2, bounds["y"] + 100)
    assert divider.get_attribute("aria-valuenow") == "32"
    assert abs(panel.bounding_box()["width"] - initial) < 2


def check_source_collapse(page, output):
    """The right panel must collapse like the left sidebar: no rail, floating button."""
    divider = page.locator(".source-divider")
    panel = page.locator(".st-key-source_panel")
    initial_width = panel.bounding_box()["width"]
    page.locator(".st-key-source_collapse button:visible").click()
    expand = page.locator(".st-key-source_expand_host button:visible")
    expand.wait_for()
    page.wait_for_timeout(300)
    box = panel.bounding_box()
    assert box is None or box["width"] <= 2, box
    assert not page.locator(".st-key-source_body").is_visible()
    assert not divider.is_visible()
    viewport = page.viewport_size
    button = expand.bounding_box()
    assert abs(button["x"] + button["width"] - (viewport["width"] - 16)) <= 6, button
    assert abs(button["y"] - 16) <= 6, button
    page.screenshot(path=str(output / "desktop-source-collapsed.png"))
    expand.click()
    page.locator(".st-key-source_collapse button:visible").wait_for()
    page.wait_for_timeout(300)
    assert abs(panel.bounding_box()["width"] - initial_width) < 2
    assert divider.is_visible()


def check_sidebar_controls(page):
    initial_width = page.locator(".st-key-source_panel").bounding_box()["width"]
    page.locator("[data-testid='stSidebarCollapseButton'] button:visible").click()
    expand = page.locator("[data-testid='stExpandSidebarButton']")
    expand.wait_for()
    expand.click()
    expect(page.locator("[data-testid='stSidebar']")).to_have_attribute("aria-expanded", "true")
    page.wait_for_timeout(400)
    assert abs(page.locator(".st-key-source_panel").bounding_box()["width"] - initial_width) < 2


def check_fixed_layout(page, output):
    page.mouse.move(350, 40)
    divider = page.locator(".source-divider")
    divider.evaluate("e => e.blur()")
    before = divider.evaluate("e => getComputedStyle(e, '::before').backgroundColor")
    bounds = divider.bounding_box()
    page.mouse.move(bounds["x"] + 7, bounds["y"] + 100)
    assert divider.evaluate("e => getComputedStyle(e, '::before').backgroundColor") == before
    assert divider.evaluate("e => getComputedStyle(e, '::before').width") == "3px"
    viewport = page.viewport_size
    prompt = page.locator('[data-testid="stChatInput"]')
    footer = page.locator(".st-key-sidebar_footer")
    for element in (prompt, footer):
        box = element.bounding_box()
        assert viewport["height"] - 40 <= box["y"] + box["height"] <= viewport["height"], box
    for selector in ('[data-testid="stSidebarContent"]', '[data-testid="stMain"]'):
        assert page.locator(selector).evaluate("e => e.scrollHeight <= e.clientHeight + 2"), selector
    sidebar = page.locator(".st-key-conversation_history")
    header_y = page.locator(".st-key-sidebar_header").bounding_box()["y"]
    footer_y = footer.bounding_box()["y"]
    sidebar.evaluate("e => e.scrollTop = e.scrollHeight")
    assert page.locator(".st-key-sidebar_header").bounding_box()["y"] == header_y
    assert footer.bounding_box()["y"] == footer_y
    sidebar.evaluate("e => e.scrollTop = 0")
    panel = page.locator(".st-key-source_panel")
    panel.evaluate("e => e.scrollTop = e.scrollHeight")
    pager = page.locator(".st-key-source_pagination")
    image = panel.locator("img").bounding_box()
    assert pager.bounding_box()["y"] >= image["y"] + image["height"]
    assert page.locator('.st-key-source_pagination [data-testid="stNumberInput"] button:visible').count() == 0
    expect(page.locator(".st-key-source_next button:visible")).to_have_count(1)
    page.locator(".st-key-source_next button:visible").click()
    page.wait_for_timeout(500)
    assert page.locator(".st-key-source_pagination input").input_value() == "2"
    page.locator(".st-key-source_previous button:visible").click()
    page.wait_for_timeout(500)
    assert page.locator(".st-key-source_pagination input").input_value() == "1"
    page.get_by_role("button", name="文献库管理").click()
    dialog = page.get_by_role("dialog")
    dialog.wait_for()
    bounds = dialog.bounding_box()
    assert abs(bounds["x"] + bounds["width"] / 2 - viewport["width"] / 2) < 3, bounds
    assert abs(bounds["y"] + bounds["height"] / 2 - viewport["height"] / 2) < 3, bounds
    dialog.locator('[data-testid="stFileUploader"]').wait_for()
    page.screenshot(path=str(output / "desktop-library-dialog.png"))
    page.keyboard.press("Escape")
    dialog.wait_for(state="hidden")
    card_history = page.locator('div[class*="st-key-conversation_"] button').filter(has_text="抽取论文核心信息")
    if card_history.count():
        card_history.first.click()
        page.wait_for_function("[...document.querySelectorAll('[role=tab]')]."
                               "some(e => e.textContent === '速读卡' && e.getAttribute('aria-selected') === 'true')")
        page.get_by_role("button", name="开启新对话").click()
        page.wait_for_function("[...document.querySelectorAll('[role=tab]')]."
                               "some(e => e.textContent === '问答' && e.getAttribute('aria-selected') === 'true')")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8502")
    parser.add_argument("--output", default="data/cache/ui-check")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # The throwaway browser profile lives in the gitignored cache folder and is
    # deleted after the run; it must never be packaged with the project.
    temporary = output / "browser-tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = str(temporary)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 960}, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(args.url)
            page.get_by_role("heading", name="原文核对", exact=True).wait_for(timeout=45000)
            page.locator(".st-key-source_panel img").wait_for(timeout=30000)
            check_source_divider(page, output)
            check_source_collapse(page, output)
            check_sidebar_controls(page)
            check_fixed_layout(page, output)
            page.screenshot(path=str(output / "desktop-chat.png"), full_page=True)
            assert page.locator('[data-testid="stException"]').count() == 0
            page.get_by_role("tab", name="速读卡", exact=True).click()
            page.get_by_role("heading", name="论文速读卡", exact=True).wait_for()
            page.screenshot(path=str(output / "desktop-card.png"), full_page=True)
            page.get_by_role("tab", name="方法对比", exact=True).click()
            page.get_by_role("heading", name="多篇方法对比", exact=True).wait_for()
            page.get_by_role("tab", name="文献综述", exact=True).click()
            page.get_by_role("heading", name="文献综述草稿", exact=True).wait_for()
            page.get_by_role("tab", name="问答", exact=True).click()
            history = page.locator('div[class*="st-key-conversation_"] button')
            history_count = history.count()
            if history_count:
                history.first.click()
                page.wait_for_timeout(1500)
                assert page.locator('[data-testid="stException"]').count() == 0
                if page.locator('[data-testid="stChatInput"]').is_visible():
                    prompt_y = page.locator('[data-testid="stChatInput"]').bounding_box()["y"]
                    page.locator(".st-key-chat_history").evaluate("e => e.scrollTop = 0")
                    page.locator(".st-key-chat_history").evaluate("e => e.scrollTop = e.scrollHeight")
                    assert page.locator('[data-testid="stChatInput"]').bounding_box()["y"] == prompt_y
                page.screenshot(path=str(output / "desktop-history.png"), full_page=True)
                citations = page.locator(".st-key-chat_history [data-testid='stExpander'] summary:visible")
                if citations.count():
                    citations.first.click()
                    locate = page.locator(".st-key-chat_history").get_by_role("button", name="定位原文")
                    if locate.count():
                        locate.first.click()
                        page.wait_for_timeout(1000)
                        assert page.locator('[data-testid="stException"]').count() == 0
                        page.screenshot(path=str(output / "desktop-citation.png"), full_page=True)
            page.get_by_role("button", name="开启新对话").click()
            page.get_by_role("heading", name="今天，从哪篇论文开始？").wait_for()
            assert page.locator(".source-divider").count() == 1
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(1000)
            collapse = page.locator('[data-testid="stSidebarCollapseButton"] button')
            collapse_bounds = collapse.first.bounding_box() if collapse.count() else None
            if collapse_bounds and 0 <= collapse_bounds["x"] <= 350:
                collapse.first.click()
            page.wait_for_timeout(700)
            prompt_box = page.locator('[data-testid="stChatInput"]').bounding_box()
            height = page.viewport_size["height"]
            assert height - 40 <= prompt_box["y"] + prompt_box["height"] <= height, prompt_box
            page.screenshot(path=str(output / "mobile-chat.png"), full_page=True)
            page.locator('[data-testid="stExpandSidebarButton"]').click()
            expect(page.locator('[data-testid="stSidebar"]')).to_have_attribute("aria-expanded", "true")
            page.screenshot(path=str(output / "mobile-sidebar-top.png"))
            page.locator('[data-testid="stSidebarCollapseButton"] button:visible').click()
            bounds = page.evaluate("""() => ({width: innerWidth,
                scrollWidth: document.documentElement.scrollWidth,
                source: document.querySelector('.st-key-source_panel').getBoundingClientRect().toJSON(),
                imageLoaded: [...document.querySelectorAll('.st-key-source_panel img')]
                  .some(img => img.complete && img.naturalWidth > 100)})""")
            assert bounds["scrollWidth"] <= bounds["width"] + 1, bounds
            assert bounds["imageLoaded"], bounds
            assert not page.locator(".source-divider").is_visible()
            page.set_viewport_size({"width": 1440, "height": 960})
            page.locator(".source-divider").wait_for()
            assert page.locator(".source-divider").get_attribute("aria-valuenow") == "32"
            assert not errors, errors
            print(json.dumps({"history_count": history_count, "mobile": bounds,
                              "screenshots": str(output), "browser_errors": errors}, ensure_ascii=True))
            browser.close()
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()
