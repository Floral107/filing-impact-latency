import json
from pathlib import Path

import pytest
import yaml

from event_latency.edgar.client import EdgarClient

UA = "Test Runner test@example.com"
URL = "https://data.sec.gov/submissions/CIK0000320193.json"
CONFIG = Path(__file__).parents[1] / "config" / "config.yaml"


def test_rejects_user_agent_without_a_real_contact(tmp_path):
    with pytest.raises(ValueError):
        EdgarClient("CHANGE_ME your.email@example.com", tmp_path)
    with pytest.raises(ValueError):
        EdgarClient("no contact here", tmp_path)


def test_contact_comes_from_the_environment_not_the_config_file(tmp_path, monkeypatch):
    """The repository is public. Reading the real config file means this also
    fails if someone pastes an address back into it."""
    configured = yaml.safe_load(CONFIG.read_text())["edgar"]["user_agent"]

    monkeypatch.setenv("SEC_USER_AGENT", UA)
    assert EdgarClient(configured, tmp_path)._client.headers["User-Agent"] == UA

    monkeypatch.delenv("SEC_USER_AGENT")
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        EdgarClient(configured, tmp_path)


def test_cache_path_mirrors_the_url(tmp_path):
    client = EdgarClient(UA, tmp_path)
    assert client._cache_path(URL) == (
        tmp_path / "data.sec.gov" / "submissions" / "CIK0000320193.json"
    )


def test_cache_hit_never_touches_the_network(tmp_path):
    client = EdgarClient(UA, tmp_path)
    path = client._cache_path(URL)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cik": "320193"}), encoding="utf-8")

    client._client = None  # any network use from here raises AttributeError
    assert client.get_json(URL)["cik"] == "320193"


def test_unparseable_response_is_not_cached(tmp_path, monkeypatch):
    """SEC serves an HTML error page to undeclared tools. If that reached the
    cache, every later run would read it back and never re-fetch."""
    client = EdgarClient(UA, tmp_path)

    class FakeResponse:
        text = "<html>Undeclared Automated Tool</html>"

        def raise_for_status(self):
            pass

        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(client._client, "get", lambda url: FakeResponse())

    with pytest.raises(ValueError):
        client.get_json(URL)
    assert not client._cache_path(URL).exists()
