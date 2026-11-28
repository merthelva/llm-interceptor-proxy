"""Secrets, read from environment variables or the local secrets file.

JS analogy: a Zod-validated `process.env`, like `env.mjs` in a Next.js app.
"""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MISSING_KEY_MESSAGE = "PROXY_ANTHROPIC_KEY missing in .env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # SecretStr prints as ********** so a stray log line cannot leak the key.
    proxy_anthropic_key: SecretStr
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None


def load_settings() -> Settings:
    """Load the secrets, or stop with a short message that contains no secret values."""
    try:
        # pyright cannot know that the key comes from the environment.
        settings = Settings()  # pyright: ignore[reportCallIssue]
    except ValueError:
        # `from None` hides the original error, which can quote the values it was given.
        raise RuntimeError(MISSING_KEY_MESSAGE) from None

    # A stray space or line break would make the key an illegal HTTP header.
    key = settings.proxy_anthropic_key.get_secret_value().strip()
    if not key:
        raise RuntimeError(MISSING_KEY_MESSAGE)
    return settings.model_copy(update={"proxy_anthropic_key": SecretStr(key)})
