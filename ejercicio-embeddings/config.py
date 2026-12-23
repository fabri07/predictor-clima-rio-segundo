"""Configuración leída del archivo .env de esta carpeta (la clave no va en el código)."""

from pathlib import Path

from pydantic import SecretStr  # al imprimirlo muestra ********** en vez de la clave
from pydantic_settings import BaseSettings, SettingsConfigDict


# 1) VARIABLES: cada atributo toma el valor de la variable con el mismo nombre.
class Settings(BaseSettings):
    """Ajustes del programa: la clave de Voyage y qué modelo usar."""

    # Lee el .env que está al lado de este archivo, se corra desde donde se corra.
    model_config = SettingsConfigDict(env_file=Path(__file__).with_name(".env"), extra="ignore")

    voyage_api_key: SecretStr | None = None
    voyage_model: str = "voyage-4"


# 2) INSTANCIA: se lee una sola vez y los demás archivos la importan.
settings = Settings()
