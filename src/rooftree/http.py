"""HTTP helpers: session, JSON with retries, streamed downloads."""

from __future__ import annotations

import time
from pathlib import Path

import requests

TIMEOUT = 120
RETRY_STATUS = {429, 500, 502, 503, 504}


def session(user_agent: str) -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = user_agent
    return s


def _retry(fn, tries: int, wait: float):
    """Call fn(); retry timeouts and transient 5xx/429 with growing waits."""
    for i in range(tries):
        try:
            r = fn()
            if r.status_code not in RETRY_STATUS:
                r.raise_for_status()
                return r
            err: Exception = requests.HTTPError(f"{r.status_code} for {r.url}", response=r)
        except (requests.ConnectionError, requests.Timeout) as e:
            err = e
        if i < tries - 1:
            print(f"retry {i + 1}/{tries - 1} after {wait * 2**i:.0f}s: {err}")
            time.sleep(wait * 2**i)
    raise err


def get_json(
    s: requests.Session, url: str, params: dict | None = None, tries: int = 4, wait: float = 5
):
    r = _retry(lambda: s.get(url, params=params, timeout=TIMEOUT), tries, wait)
    try:
        return r.json()
    except ValueError:
        # HTML error pages (e.g. missing API key); url printed without query to keep keys out
        body = " ".join(r.text.split())[:200]
        raise RuntimeError(f"not JSON from {url} (HTTP {r.status_code}): {body}") from None


def download(s: requests.Session, url: str, dest: Path, refresh: bool = False) -> Path:
    """Stream url to dest; reuse an existing file unless refresh is set."""
    if dest.exists() and not refresh:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    # .part until complete, so an interrupted download is never taken as finished
    tmp = dest.with_suffix(dest.suffix + ".part")
    r = _retry(lambda: s.get(url, stream=True, timeout=TIMEOUT), tries=4, wait=10)
    with r, open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    return dest
