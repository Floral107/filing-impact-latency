"""Polite, cached HTTP client for SEC EDGAR.

Fair-access rules (https://www.sec.gov/os/webmaster-faq):
  - 10 requests/second maximum, "carefully monitored to preserve equitable access"
  - a descriptive User-Agent naming a real contact is mandatory; undeclared
    tools are served an "Undeclared Automated Tool" error page instead of data
  - gzip is explicitly recommended

Every response is mirrored to disk under the URL's own path, so the cache is
browsable and doubles as the resume mechanism: a cached URL is never re-fetched.
That matters beyond politeness -- if a label later looks wrong, we need the
exact bytes EDGAR returned then, not whatever it returns today.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

_MIN_INTERVAL_S = 1.0 / 9  # ponytail: 9 rps, deliberate headroom under the 10 rps ceiling


class EdgarClient:
    """Fetches EDGAR JSON, caching every response to disk."""

    def __init__(self, user_agent: str, cache_dir: Path | str) -> None:
        user_agent = os.path.expandvars(user_agent)  # config holds "${SEC_USER_AGENT}"
        if "@" not in user_agent or "CHANGE_ME" in user_agent:
            raise ValueError(
                "SEC requires a real contact in the User-Agent. Set the SEC_USER_AGENT "
                "environment variable, e.g. 'Jane Doe jane@example.com'."
            )
        self._cache_dir = Path(cache_dir)
        self._last_request = 0.0
        self._client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=30.0,
        )

    def fetch(self, url: str, validate: Callable[[str], Any]) -> str:
        """Return the body of `url`, fetching only on a cache miss.

        `validate` must raise on a response that is not the thing we asked for.
        It runs BEFORE anything is written, because SEC serves an HTML error
        page with a normal status code -- cached once, it would be read back
        forever and the fetch would never be retried.
        """
        path = self._cache_path(url)
        if path.exists():
            return path.read_text(encoding="utf-8")

        self._throttle()
        response = self._client.get(url)
        response.raise_for_status()
        validate(response.text)

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(response.text, encoding="utf-8")
        return response.text

    def get_json(self, url: str) -> Any:
        return json.loads(self.fetch(url, json.loads))

    def submissions(self, cik: int) -> Any:
        """Filing history for one CIK.

        Covers at least one year or the 1,000 most recent filings, whichever is
        more; older filings sit in separate files this does not yet follow.
        """
        return self.get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")

    def _cache_path(self, url: str) -> Path:
        parsed = urlparse(url)
        return self._cache_dir / parsed.netloc / parsed.path.lstrip("/")

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < _MIN_INTERVAL_S:
            time.sleep(_MIN_INTERVAL_S - elapsed)
        self._last_request = time.monotonic()
