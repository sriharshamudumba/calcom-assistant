import pytest

from app.config import ConfigError, Settings

ALL_VARS = ["CAL_API_KEY", "CAL_API_BASE", "OPENAI_MODEL", "OPENAI_REASONING_EFFORT", "USER_TIMEZONE", "AUTO_CONFIRM"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Each test starts with none of our variables set."""
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults(monkeypatch):
    s = Settings.from_env(load_dotenv_file=False)
    assert s.cal_api_key == ""
    assert s.cal_api_base == "https://api.cal.com/v2"
    assert s.openai_model == "gpt-6.2-sol"
    assert s.reasoning_effort == "low"
    assert s.auto_confirm is False
    assert s.user_timezone is None


def test_reads_environment(monkeypatch):
    monkeypatch.setenv("CAL_API_KEY", "cal_live_abc123")
    monkeypatch.setenv("CAL_API_BASE", "https://example.test/v2/")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "MEDIUM")
    monkeypatch.setenv("AUTO_CONFIRM", "yes")
    monkeypatch.setenv("USER_TIMEZONE", "Europe/Berlin")
    s = Settings.from_env(load_dotenv_file=False)
    assert s.cal_api_key == "cal_live_abc123"
    assert s.cal_api_base == "https://example.test/v2"  # trailing slash removed
    assert s.reasoning_effort == "medium"  # normalised to lower case
    assert s.auto_confirm is True
    assert s.user_timezone == "Europe/Berlin"


@pytest.mark.parametrize("raw,expected", [("true", True), ("1", True), ("off", False), ("", False)])
def test_bool_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv("AUTO_CONFIRM", raw)
    assert Settings.from_env(load_dotenv_file=False).auto_confirm is expected


def test_bad_bool_is_rejected(monkeypatch):
    monkeypatch.setenv("AUTO_CONFIRM", "maybe")
    with pytest.raises(ConfigError, match="AUTO_CONFIRM"):
        Settings.from_env(load_dotenv_file=False)


def test_validate_requires_cal_key():
    with pytest.raises(ConfigError, match="CAL_API_KEY"):
        Settings().validate()


def test_validate_reports_all_problems_at_once():
    s = Settings(cal_api_key="", reasoning_effort="extreme", user_timezone="Mars/Olympus")
    with pytest.raises(ConfigError) as exc:
        s.validate()
    message = str(exc.value)
    assert "CAL_API_KEY" in message and "OPENAI_REASONING_EFFORT" in message and "USER_TIMEZONE" in message


def test_validate_passes_and_returns_self():
    s = Settings(cal_api_key="cal_live_x", user_timezone="Asia/Kolkata")
    assert s.validate() is s


def test_settings_are_immutable():
    s = Settings(cal_api_key="cal_live_x")
    with pytest.raises(Exception):
        s.cal_api_key = "other"  # type: ignore[misc]