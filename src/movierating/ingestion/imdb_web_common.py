"""Shared IMDb web parsing, validation, and fail-closed access guard helpers (TV1)."""

import re
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup

ALLOWED_IMDB_HOSTS: frozenset[str] = frozenset({"www.imdb.com", "imdb.com"})

_VISIBLE_BLOCK_MARKERS: tuple[str, ...] = (
    "403 forbidden",
    "verify you are human",
    "human verification",
    "robot check",
    "automated access to imdbs",
    "type the characters you see in this image",
    "sorry, we just need to make sure you're not a robot",
    "enter the characters you see below",
)

_CHALLENGE_TITLE_MARKERS: tuple[str, ...] = (
    "403 forbidden",
    "robot check",
    "human verification",
    "verify you are human",
    "captcha",
    "access denied",
)


class AccessBlockedError(RuntimeError):
    """Raised when IMDb returns a block, CAPTCHA, or unexpected redirect; stops fail-closed."""


class VerificationAbortedError(AccessBlockedError):
    """Raised when interactive human verification is aborted by user; preserves checkpoint."""


class BrowserInitializationError(RuntimeError):
    """Raised when Selenium Chrome WebDriver fails to initialize (distinct from blocks/parsers)."""


class PageLoadError(TimeoutError):
    """Raised when IMDb page navigation or DOM readiness times out (distinct from parsers)."""


def clean_text(value: Any) -> Any:
    """Decode HTML entities and strip whitespace for string values."""
    return unescape(value).strip() if isinstance(value, str) else value


def imdb_id(value: Any, prefix: str = "tt") -> str | None:
    """Extract the first IMDb identifier matching `prefix\\d+` bounded cleanly."""
    match = re.search(rf"(?<![A-Za-z0-9]){prefix}\d+(?![A-Za-z0-9])", str(value or ""))
    return match.group() if match else None


def items(value: Any) -> list[Any]:
    """Normalize None, scalar, or list JSON values into a list."""
    if isinstance(value, list):
        return value
    return [value] if value is not None else []


def dig(obj: Any, *keys: str) -> Any:
    """Safely traverse nested dicts without raising TypeError/KeyError."""
    current = obj
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def json_objects(value: Any) -> Iterator[dict[str, Any]]:
    """Yield dict nodes recursively across JSON-LD `@graph` containers."""
    for obj in items(value):
        if isinstance(obj, dict):
            yield obj
            yield from json_objects(obj.get("@graph"))


def minutes(value: Any) -> int | None:
    """Parse ISO-8601 duration (`PT2H22M`) or human duration (`2h 37m`) into integer minutes."""
    raw = str(value or "").strip()
    iso_match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", raw)
    if iso_match and any(iso_match.groups()):
        hours, mins, secs = (int(group or 0) for group in iso_match.groups())
        return hours * 60 + mins + secs // 60
    human_match = re.fullmatch(r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?", raw.lower())
    if human_match and any(human_match.groups()):
        hours = int(human_match.group(1) or 0)
        mins = int(human_match.group(2) or 0)
        return hours * 60 + mins
    return None


def number(value: Any, integer: bool = False) -> int | float | None:
    """Parse finite non-negative numeric values safely; return None on invalid inputs."""
    try:
        parsed = float(str(value).replace(",", ""))
        if not 0 <= parsed < float("inf") or (integer and not parsed.is_integer()):
            return None
        return int(parsed) if integer else parsed
    except (ValueError, TypeError):
        return None


def validate_imdb_url(current_url: str | None) -> None:
    """Fail-closed guard ensuring Selenium did not redirect off IMDb domains."""
    if not current_url:
        return
    host = (urlparse(current_url).hostname or "").lower()
    if host and host not in ALLOWED_IMDB_HOSTS:
        raise AccessBlockedError(
            f"Unexpected redirect off IMDb host ({host}); stopping without bypass."
        )


def _strip_script_and_style_text(html: str) -> tuple[str, str, bool]:
    soup = BeautifulSoup(html, "html.parser")
    title_text = clean_text(soup.title.get_text(" ", strip=True)).lower() if soup.title else ""
    has_captcha_dom = bool(
        soup.select_one(
            "#captcha-container, [id*='captcha' i], form[action*='validatecaptcha' i], "
            "aws-waf-captcha, #challenge-container"
        )
    )
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    visible_text = soup.get_text(" ", strip=True).lower()
    return title_text, visible_text, has_captcha_dom


def detect_access_block(html: str, current_url: str | None = None) -> None:
    """Detect actual access denial/CAPTCHA gates while ignoring benign telemetry `<script>` tags."""
    validate_imdb_url(current_url)
    title_text, visible_text, has_captcha_dom = _strip_script_and_style_text(html)
    has_next_data = '"__next_data__"' in html[:16384].lower()

    for marker in _CHALLENGE_TITLE_MARKERS:
        if marker in title_text:
            raise AccessBlockedError(
                f"IMDb access blocked or challenge detected ('{marker}'); stopping without bypass."
            )
    for marker in _VISIBLE_BLOCK_MARKERS:
        if marker in visible_text:
            raise AccessBlockedError(
                f"IMDb access blocked or challenge detected ('{marker}'); stopping without bypass."
            )
    if (has_captcha_dom or ("captcha" in visible_text or "aws waf" in visible_text)) and not (
        has_next_data
    ):
        marker = "captcha" if ("captcha" in visible_text or has_captcha_dom) else "aws waf"
        raise AccessBlockedError(
            f"IMDb access blocked or challenge detected ('{marker}'); stopping without bypass."
        )


def save_block_diagnostics(
    driver: Any,
    diag_dir: Path,
    *,
    prefix: str,
    exc: Exception,
    url: str | None = None,
) -> dict[str, str | None]:
    """Persist blocked HTML and PNG screenshot safely before closing browser."""
    diag_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix)
    html_path = diag_dir / f"{safe_prefix}_blocked_{ts}.html"
    png_path = diag_dir / f"{safe_prefix}_blocked_{ts}.png"

    saved_html: str | None = None
    saved_png: str | None = None
    page_source = getattr(driver, "page_source", None)
    if isinstance(page_source, str) and page_source:
        html_path.write_text(page_source, encoding="utf-8")
        saved_html = str(html_path)
    if hasattr(driver, "save_screenshot"):
        try:
            if driver.save_screenshot(str(png_path)):
                saved_png = str(png_path)
        except Exception:
            saved_png = None
    return {
        "blocked_url": url or getattr(driver, "current_url", None),
        "error": str(exc),
        "blocked_html_path": saved_html,
        "blocked_screenshot_path": saved_png,
        "captured_at": ts,
    }


def extract_next_data_props(soup: BeautifulSoup) -> dict[str, Any]:
    """Return `props.pageProps` dict from `#__NEXT_DATA__` when present and valid."""
    node = soup.select_one("script#__NEXT_DATA__")
    if node is None:
        return {}
    try:
        import json

        payload = json.loads(node.get_text())
    except (ValueError, TypeError):
        return {}
    props = dig(payload, "props", "pageProps")
    return props if isinstance(props, dict) else {}


def create_chrome_driver(
    driver_factory: Any = None,
    *,
    headless: bool = False,
    page_load_timeout: int = 45,
) -> tuple[Any, type[Exception], bool]:
    """Initialize Chrome WebDriver reusing original `--start-maximized` setup cleanly."""
    if driver_factory is not None:
        try:
            driver = driver_factory()
        except Exception as exc:
            raise BrowserInitializationError(f"Mock driver initialization failed: {exc}") from exc
        return driver, TimeoutError, True

    try:
        from selenium import webdriver
        from selenium.common.exceptions import TimeoutException, WebDriverException
    except ImportError as exc:
        raise BrowserInitializationError(f"Selenium package unavailable: {exc}") from exc

    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    if headless:
        options.add_argument("--headless=new")
    try:
        driver = webdriver.Chrome(options=options)
        if hasattr(driver, "set_page_load_timeout"):
            driver.set_page_load_timeout(page_load_timeout)
    except WebDriverException as exc:
        raise BrowserInitializationError(f"Chrome WebDriver failed to start: {exc}") from exc
    return driver, TimeoutException, False


def wait_for_page_dom_ready(
    driver: Any,
    *,
    css_selectors: tuple[str, ...] = (),
    timeout: int = 30,
    timeout_exc: type[Exception] = TimeoutError,
    is_mock: bool = False,
) -> None:
    """Wait explicitly for DOM presence (original Selenium pattern), checking access blocks."""
    detect_access_block(getattr(driver, "page_source", ""), getattr(driver, "current_url", None))
    if is_mock:
        validate_imdb_url(getattr(driver, "current_url", None))
        return

    from selenium.common.exceptions import TimeoutException
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait

    def _dom_ready(browser: Any) -> bool:
        detect_access_block(browser.page_source, browser.current_url)
        if hasattr(browser, "execute_script"):
            state = browser.execute_script("return document.readyState")
            if state not in ("interactive", "complete"):
                return False
        if not css_selectors:
            return True
        if hasattr(browser, "find_elements"):
            for sel in css_selectors:
                if browser.find_elements(By.CSS_SELECTOR, sel):
                    return True
            return False
        return True

    try:
        WebDriverWait(driver, timeout).until(_dom_ready)
    except (timeout_exc, TimeoutException) as exc:
        detect_access_block(driver.page_source, driver.current_url)
        raise PageLoadError(f"Timed out waiting for IMDb DOM readiness after {timeout}s") from exc
    validate_imdb_url(getattr(driver, "current_url", None))


def assert_visible_for_interactive(interactive_verification: bool, headless: bool) -> None:
    """Fail fast if interactive human verification is requested alongside headless mode."""
    if interactive_verification and headless:
        raise ValueError(
            "Interactive human verification requires visible Chrome "
            "(cannot combine --interactive-verification with --headless)."
        )


def _check_verified_page_ready(
    driver: Any,
    *,
    css_selectors: tuple[str, ...],
    timeout: int,
    timeout_exc: type[Exception],
    is_mock: bool,
    validator: Callable[[str], Any] | None,
) -> tuple[bool, Any, str]:
    try:
        wait_for_page_dom_ready(
            driver,
            css_selectors=css_selectors,
            timeout=timeout,
            timeout_exc=timeout_exc,
            is_mock=is_mock,
        )
        parsed = validator(str(getattr(driver, "page_source", ""))) if validator else None
        return True, parsed, ""
    except (AccessBlockedError, PageLoadError, timeout_exc, ValueError, RuntimeError) as exc:
        return False, None, str(exc)


def resolve_interactive_challenge(
    driver: Any,
    exc: AccessBlockedError,
    *,
    target_url: str,
    css_selectors: tuple[str, ...] = (),
    timeout: int = 30,
    timeout_exc: type[Exception] = TimeoutError,
    is_mock: bool = False,
    validator: Callable[[str], Any] | None = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> Any:
    """Pause crawling with Chrome open until user verifies valid IMDb page or aborts cleanly."""
    print(
        "\n[PAUSED — INTERACTIVE HUMAN VERIFICATION REQUIRED]\n"
        f"  URL: {target_url}\n"
        f"  Detected: {exc}\n"
        "  Chrome window has been kept OPEN and all automated crawling is PAUSED.\n"
        "  If automated access is permitted, inspect/complete verification manually in Chrome.\n"
        "  - Press [Enter] AFTER the valid IMDb page loads to verify and resume.\n"
        "  - Type 'q' and press [Enter] (or Ctrl+C) to abort safely and save checkpoint."
    )
    ask = prompt_fn or input
    while True:
        try:
            reply = ask(
                "Verification action ([Enter]=check page & resume, q=abort & save checkpoint): "
            )
        except (KeyboardInterrupt, EOFError) as abort_exc:
            raise VerificationAbortedError(
                f"Interactive verification aborted at {target_url}; saving checkpoint."
            ) from abort_exc
        if str(reply or "").strip().lower() in {"q", "quit", "exit", "abort", "n", "cancel"}:
            raise VerificationAbortedError(
                f"Interactive verification canceled by user at {target_url}; saving checkpoint."
            )
        ok, parsed, reason = _check_verified_page_ready(
            driver,
            css_selectors=css_selectors,
            timeout=timeout,
            timeout_exc=timeout_exc,
            is_mock=is_mock,
            validator=validator,
        )
        if ok:
            print(
                f"[RESUMED] Valid IMDb page verified at "
                f"{getattr(driver, 'current_url', None) or target_url}."
            )
            return parsed
        print(
            f"[STILL BLOCKED / NOT READY] {reason}\n"
            "  No automatic retry performed. Complete verification in Chrome, then press "
            "[Enter] to re-check or 'q' to abort & save checkpoint."
        )


def capture_page_with_verification(
    driver: Any,
    *,
    target_url: str,
    css_selectors: tuple[str, ...] = (),
    timeout: int = 30,
    timeout_exc: type[Exception] = TimeoutError,
    is_mock: bool = False,
    interactive_verification: bool = False,
    validator: Callable[[str], Any] | None = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> Any:
    """Wait for IMDb page readiness; fail fast unattended or pause in interactive mode."""
    try:
        wait_for_page_dom_ready(
            driver,
            css_selectors=css_selectors,
            timeout=timeout,
            timeout_exc=timeout_exc,
            is_mock=is_mock,
        )
        return validator(str(getattr(driver, "page_source", ""))) if validator else None
    except AccessBlockedError as exc:
        if not interactive_verification:
            raise
        return resolve_interactive_challenge(
            driver,
            exc,
            target_url=target_url,
            css_selectors=css_selectors,
            timeout=timeout,
            timeout_exc=timeout_exc,
            is_mock=is_mock,
            validator=validator,
            prompt_fn=prompt_fn,
        )
