"""Modelos de datos con Pydantic: validan los datos de entrada y de salida."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class GenerationParams(BaseModel):
    """Parámetros del modelo. La temperatura se valida entre 0 y 2."""

    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=300, ge=1, le=8192)


class ModelResponse(BaseModel):
    """Respuesta con el mismo formato venga del proveedor que venga."""

    provider: str
    model: str
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
