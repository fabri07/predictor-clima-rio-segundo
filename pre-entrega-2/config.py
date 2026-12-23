"""Configuración leída del archivo .env, como en la pre-entrega 1.

La usa el paso "modelo" del flujo: texto → prompt → modelo → AnalisisTecnico.
"""

from pydantic import SecretStr  # al imprimirlo muestra ********** en vez de la clave
from pydantic_settings import BaseSettings, SettingsConfigDict


# 1) VARIABLES: cada atributo toma el valor de la variable con el mismo nombre.
class Settings(BaseSettings):
    """Ajustes del programa, con un valor por defecto para lo que no es secreto."""

    # Lee .env de la carpeta actual e ignora las variables que no usamos.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Qué proveedor usar y cuántos tokens (trozos de texto) puede responder.
    llm_provider: str = "anthropic"  # openai | anthropic
    llm_max_tokens: int = 1024

    # Clave y modelo de cada proveedor: solo hace falta la del elegido.
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"


# 2) INSTANCIA: se lee una sola vez y los demás archivos la importan.
settings = Settings()
