"""Esquemas Pydantic compartidos: mensajes, parámetros del modelo y respuesta."""
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Provider(str, Enum):
    OPENAI = 'openai'
    ANTHROPIC = 'anthropic'
    GEMINI = 'gemini'


class ChatMessage(BaseModel):
    role: Literal['system', 'user', 'assistant']
    content: str = Field(min_length=1, max_length=100_000)

    @field_validator('content')
    @classmethod
    def contenido_no_vacio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError('el contenido no puede estar vacío')
        return valor


class ModelResponse(BaseModel):
    text: str
    provider: Provider
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class ChatRequest(BaseModel):
    """Proveedor, modelo, mensajes y parámetros de generación, ya validados."""
    provider: Provider
    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0, le=8192)

    @field_validator('model')
    @classmethod
    def modelo_no_vacio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError('el modelo no puede estar vacío')
        return valor

    @model_validator(mode='after')
    def validar_coherencia(self) -> 'ChatRequest':
        if self.provider == Provider.ANTHROPIC and self.temperature > 1.0:
            raise ValueError('Anthropic admite temperature entre 0 y 1')
        if self.messages[-1].role == 'assistant':
            raise ValueError('el último mensaje debe ser del usuario o del sistema')
        return self

    @classmethod
    def from_prompt(cls, provider: Provider | str, model: str, prompt: str, **kwargs) -> 'ChatRequest':
        return cls(provider=provider, model=model,
                   messages=[ChatMessage(role='user', content=prompt)], **kwargs)


class RetryPolicy(BaseModel):
    max_intentos: int = Field(default=3, ge=1, le=10)
    espera_base_s: float = Field(default=0.5, ge=0)
    espera_maxima_s: float = Field(default=8.0, ge=0)
    timeout_s: float = Field(default=30.0, gt=0)
