"""Lee la configuración del archivo .env (las keys como SecretStr), como en la pre-entrega 1."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "anthropic"  # openai | anthropic
    llm_max_tokens: int = 1024

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"


settings = Settings()
