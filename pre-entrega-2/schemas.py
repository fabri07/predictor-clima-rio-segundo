"""El formulario que tiene que completar el modelo (final del flujo: texto → prompt → modelo → AnalisisTecnico).

Pydantic (≈ Zod en JavaScript) revisa los datos al crear el objeto y lanza ValidationError si no cumplen.
"""

from enum import StrEnum  # enum: lista cerrada de valores, que además se comportan como texto
from typing import Annotated  # permite sumarle reglas a un tipo

from pydantic import BaseModel, Field, StringConstraints, field_validator

# Texto que, sin contar los espacios de los bordes, tiene al menos un carácter.
TextoNoVacio = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


# 1) CRITICIDAD: los únicos tres valores que se aceptan.
class NivelCriticidad(StrEnum):
    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


# 2) RELLENOS: para no aceptar tecnologías inventadas.
# Textos con los que un modelo rellena la lista cuando no encontró ninguna tecnología.
RELLENOS = {"unknown", "n/a", "none", "null", "desconocida", "desconocido", "ninguna", "no especificada"}


# 3) FORMULARIO: los tres campos. El docstring y las descripciones también le llegan al modelo.
class AnalisisTecnico(BaseModel):
    """Entidades técnicas extraídas de un párrafo."""

    # min_length=1: la lista no puede venir vacía.
    tecnologias: list[TextoNoVacio] = Field(
        min_length=1, description="Tecnologías mencionadas en el texto, sin inventar ninguna"
    )
    nivel_de_criticidad: NivelCriticidad = Field(description="Gravedad de la situación descrita")
    resumen_tecnico: TextoNoVacio = Field(description="Resumen técnico en una o dos oraciones")

    # Regla propia: se revisa cada nombre de la lista.
    @field_validator("tecnologias")
    @classmethod
    def sin_rellenos(cls, valores: list[str]) -> list[str]:
        """Recibe la lista de tecnologías y la devuelve igual, o falla si alguna es un relleno."""
        for valor in valores:
            # Se quitan signos y mayúsculas para que "<UNKNOWN>" y "unknown" cuenten igual.
            if valor.strip("<>[]() .").lower() in RELLENOS:
                raise ValueError(f"'{valor}' no es una tecnología nombrada en el texto")
        return valores
