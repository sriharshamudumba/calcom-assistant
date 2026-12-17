"""App settings, read once from environment variables (and .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

VALID_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}


class ConfigError(ValueError):
    pass


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_bool(name: str) -> bool:
    value = _env(name).lower()
    if value in {"", "0", "false", "no", "off"}:
        return False
    if value in {"1", "true", "yes", "on"}:
        return True
    raise ConfigError(f"{name} must be true or false, got {value!r}")


@dataclass(frozen=True)
class Settings:
    cal_api_key: str = ""
    cal_api_base: str = "https://api.cal.com/v2"
    openai_model: str = "gpt-6.2-sol"  # OPENAI_API_KEY is read by the OpenAI SDK itself
    reasoning_effort: str = "low"
    user_timezone: str | None = None  # default: the timezone on the cal.com profile
    auto_confirm: bool = False

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> Settings:
        if load_dotenv_file:
            load_dotenv()
        return cls(
            cal_api_key=_env("CAL_API_KEY"),
            cal_api_base=_env("CAL_API_BASE", cls.cal_api_base).rstrip("/"),
            openai_model=_env("OPENAI_MODEL", cls.openai_model),
            reasoning_effort=_env("OPENAI_REASONING_EFFORT", cls.reasoning_effort).lower(),
            user_timezone=_env("USER_TIMEZONE") or None,
            auto_confirm=_env_bool("AUTO_CONFIRM"),
        )

    def validate(self) -> Settings:
        problems = []
        if not self.cal_api_key:
            problems.append("CAL_API_KEY is not set (see .env.example)")
        if self.reasoning_effort not in VALID_EFFORTS:
            problems.append(f"OPENAI_REASONING_EFFORT must be one of {sorted(VALID_EFFORTS)}")
        if not self.cal_api_base.startswith("https://"):
            problems.append("CAL_API_BASE must start with https://")
        if self.user_timezone:
            try:
                ZoneInfo(self.user_timezone)
            except (ZoneInfoNotFoundError, ValueError):
                problems.append(f"USER_TIMEZONE {self.user_timezone!r} is not a valid timezone")
        if problems:
            raise ConfigError("; ".join(problems))
        return self


def get_settings() -> Settings:
    return Settings.from_env().validate()