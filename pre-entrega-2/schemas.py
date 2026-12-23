"""Contrato de salida del pipeline de extracción de entidades técnicas."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, field_validator

TextoNoVacio = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class NivelCriticidad(StrEnum):
    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


# Textos con los que un modelo rellena la lista cuando no encontró ninguna tecnología.
RELLENOS = {"unknown", "n/a", "none", "null", "desconocida", "desconocido", "ninguna", "no especificada"}


class AnalisisTecnico(BaseModel):
    """Entidades técnicas extraídas de un párrafo."""

    tecnologias: list[TextoNoVacio] = Field(
        min_length=1, description="Tecnologías mencionadas en el texto, sin inventar ninguna"
    )
    nivel_de_criticidad: NivelCriticidad = Field(description="Gravedad de la situación descrita")
    resumen_tecnico: TextoNoVacio = Field(description="Resumen técnico en una o dos oraciones")

    @field_validator("tecnologias")
    @classmethod
    def sin_rellenos(cls, valores: list[str]) -> list[str]:
        for valor in valores:
            if valor.strip("<>[]() .").lower() in RELLENOS:
                raise ValueError(f"'{valor}' no es una tecnología nombrada en el texto")
        return valores
