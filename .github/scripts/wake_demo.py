"""Open the public demo and click Streamlit's wake-up button if the app is asleep."""
from playwright.sync_api import sync_playwright

URL = "https://nba-props-model.streamlit.app/"

with sync_playwright() as p:
    page = p.chromium.launch().new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_timeout(8_000)
    wake = page.get_by_role("button", name="Yes, get this app back up!")
    if wake.count():
        wake.first.click()
        print("App was asleep; wake-up requested.")
        page.wait_for_timeout(60_000)
    else:
        print("App is awake.")
