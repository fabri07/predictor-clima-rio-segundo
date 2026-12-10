"""Elige el cliente según LLM_PROVIDER (patrón Factory) y agrega reintentos."""

import asyncio
import random
from collections.abc import AsyncIterator

import anthropic
import openai

from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from cliente_openai import OpenAIClient
from config import settings
from schemas import ChatMessage, GenerationParams, ModelResponse

# Errores temporales: vale la pena esperar y reintentar.
ERRORES_TEMPORALES = (
    openai.RateLimitError,  # 429
    openai.APIConnectionError,  # red y timeouts del SDK
    openai.InternalServerError,  # 5xx
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,  # incluye 529 (sobrecarga)
    TimeoutError,
)


class LLMError(Exception):
    """Error controlado: el mensaje es apto para mostrar al usuario."""


def crear_cliente() -> BaseLLMClient:
    proveedor = settings.llm_provider.lower()
    if proveedor == "openai":
        if not settings.openai_api_key:
            raise LLMError("Falta OPENAI_API_KEY en el .env")
        return OpenAIClient()
    if proveedor == "anthropic":
        if not settings.anthropic_api_key:
            raise LLMError("Falta ANTHROPIC_API_KEY en el .env")
        return AnthropicClient()
    raise LLMError(f"Proveedor desconocido: {proveedor}. Usá openai o anthropic")


def _espera(intento: int, base: float = 1.0) -> float:
    """Backoff exponencial con jitter: 1-2 s, 2-3 s, 4-5 s..."""
    return base * 2 ** (intento - 1) + random.uniform(0, 1)


def _error_controlado(error: Exception) -> LLMError:
    if isinstance(error, (openai.APIError, anthropic.APIError)):
        return LLMError(f"Error del proveedor: {type(error).__name__}: {error}")
    return LLMError(f"{type(error).__name__}: {error}")


async def generar_con_reintentos(
    cliente: BaseLLMClient,
    messages: list[ChatMessage],
    params: GenerationParams,
    intentos: int = 3,
    timeout: float = 30,
) -> ModelResponse:
    """Respuesta completa. Reintenta errores temporales; el resto sube como LLMError."""
    for intento in range(1, intentos + 1):
        try:
            async with asyncio.timeout(timeout):
                return await cliente.generate(messages, params)
        except ERRORES_TEMPORALES as error:
            print(f"⚠️  Error temporal ({type(error).__name__}). Intento {intento} de {intentos}")
            if intento == intentos:
                raise _error_controlado(error) from error
            await asyncio.sleep(_espera(intento))
        except (openai.APIError, anthropic.APIError) as error:
            raise _error_controlado(error) from error  # ej.: API key inválida


async def stream_con_reintentos(
    cliente: BaseLLMClient,
    messages: list[ChatMessage],
    params: GenerationParams,
    intentos: int = 3,
) -> AsyncIterator[str]:
    """Streaming. Solo reintenta si falla ANTES del primer fragmento (si no, se duplicaría texto)."""
    for intento in range(1, intentos + 1):
        emitio = False
        try:
            async for fragmento in cliente.stream(messages, params):
                emitio = True
                yield fragmento
            return
        except ERRORES_TEMPORALES as error:
            if emitio or intento == intentos:
                raise _error_controlado(error) from error
            print(f"\n⚠️  Error temporal ({type(error).__name__}). Intento {intento} de {intentos}")
            await asyncio.sleep(_espera(intento))
        except (openai.APIError, anthropic.APIError) as error:
            raise _error_controlado(error) from error
