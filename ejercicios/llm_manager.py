"""AsyncLLMManager: proveedores dinámicos, streaming, validación y resiliencia."""
import argparse
import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable

import anthropic
import openai
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field, field_validator, model_validator

from ejercicios.llm_factory import BaseLLMClient, LLMConfig, LLMFactory, Provider


# --- 1. Validación de parámetros de entrada -------------------------------------------
class ChatRequest(BaseModel):
    provider: Provider
    model: str = Field(min_length=1)
    prompt: str = Field(min_length=1, max_length=100_000)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0, le=8192)

    @field_validator('model', 'prompt')
    @classmethod
    def no_solo_espacios(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError('no puede estar vacío')
        return valor

    @model_validator(mode='after')
    def temperatura_segun_proveedor(self) -> 'ChatRequest':
        if self.provider == Provider.ANTHROPIC and self.temperature > 1.0:
            raise ValueError('Anthropic admite temperature entre 0 y 1')
        return self


class RetryPolicy(BaseModel):
    max_intentos: int = Field(default=3, ge=1, le=10)
    espera_base_s: float = Field(default=0.5, ge=0)
    espera_maxima_s: float = Field(default=8.0, ge=0)
    timeout_s: float = Field(default=30.0, gt=0)


# --- 2. Errores de dominio ------------------------------------------------------------
class LLMUnavailableError(RuntimeError):
    """Todos los intentos y proveedores de respaldo fallaron."""

    def __init__(self, causas: list[BaseException]):
        self.causas = causas
        super().__init__('Ningún proveedor respondió: ' + '; '.join(
            f'{type(c).__name__}: {c}' for c in causas))


class StreamInterrumpido(RuntimeError):
    """El flujo se cortó después de emitir tokens; reintentar duplicaría texto."""


def es_reintentable(error: BaseException) -> bool:
    """Rate limit (429), 5xx, caídas de red y timeouts se reintentan; el resto no."""
    if isinstance(error, (openai.RateLimitError, anthropic.RateLimitError,
                          openai.InternalServerError, anthropic.InternalServerError,
                          openai.APIConnectionError, anthropic.APIConnectionError,
                          TimeoutError, ConnectionError)):
        return True
    if isinstance(error, genai_errors.APIError):
        return error.code in (429, 500, 502, 503, 504)
    return False


# --- 3. Manager -----------------------------------------------------------------------
class AsyncLLMManager:
    def __init__(self, config: LLMConfig | None = None, *, politica: RetryPolicy | None = None,
                 respaldo: list[tuple[Provider, str]] | None = None, concurrencia: int = 5,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self.config = config or LLMConfig.from_env()
        self.politica = politica or RetryPolicy()
        self.respaldo = respaldo or []
        self._sem = asyncio.Semaphore(concurrencia)  # evita 429 por exceso de llamadas
        self._sleep = sleep
        self._clientes: dict[tuple[Provider, str], BaseLLMClient] = {}

    def _cliente(self, provider: Provider, model: str) -> BaseLLMClient:
        clave = (provider, model)
        if clave not in self._clientes:
            self._clientes[clave] = LLMFactory.create_client(provider, self.config, model)
        return self._clientes[clave]

    def _destinos(self, req: ChatRequest) -> list[ChatRequest]:
        """El pedido original y, si falla, los respaldos (ya validados)."""
        extras = []
        for provider, model in self.respaldo:
            try:  # model_copy no valida: revalidamos (p. ej. temperatura según proveedor)
                extras.append(ChatRequest.model_validate(
                    req.model_copy(update={'provider': provider, 'model': model}).model_dump()))
            except ValueError:
                continue
        return [req, *extras]

    def _espera(self, intento: int) -> float:
        p = self.politica
        return min(p.espera_maxima_s, p.espera_base_s * 2 ** intento) * random.uniform(0.5, 1.0)

    async def chat(self, req: ChatRequest) -> str:
        causas: list[BaseException] = []
        for destino in self._destinos(req):
            for intento in range(self.politica.max_intentos):
                try:
                    cliente = self._cliente(destino.provider, destino.model)
                    async with self._sem, asyncio.timeout(self.politica.timeout_s):
                        return await cliente.chat(destino.prompt, temperature=destino.temperature,
                                                  max_tokens=destino.max_tokens)
                except Exception as error:
                    causas.append(error)
                    if not es_reintentable(error):
                        break  # error permanente (clave inválida, 400...): pasar al respaldo
                    if intento < self.politica.max_intentos - 1:
                        await self._sleep(self._espera(intento))
        raise LLMUnavailableError(causas)

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        """Entrega tokens al llegar. Reintenta/cambia de proveedor solo si aún no emitió nada."""
        causas: list[BaseException] = []
        for destino in self._destinos(req):
            for intento in range(self.politica.max_intentos):
                emitidos = 0
                try:
                    cliente = self._cliente(destino.provider, destino.model)
                    async with self._sem:
                        async for token in cliente.stream(destino.prompt, temperature=destino.temperature,
                                                          max_tokens=destino.max_tokens):
                            emitidos += 1
                            yield token
                    return
                except Exception as error:
                    if emitidos:
                        raise StreamInterrumpido(
                            f'El flujo se cortó tras {emitidos} fragmentos: {error}') from error
                    causas.append(error)
                    if not es_reintentable(error):
                        break
                    if intento < self.politica.max_intentos - 1:
                        await self._sleep(self._espera(intento))
        raise LLMUnavailableError(causas)

    async def aclose(self) -> None:
        await asyncio.gather(*(c.close() for c in self._clientes.values()), return_exceptions=True)
        self._clientes.clear()

    async def __aenter__(self) -> 'AsyncLLMManager':
        return self

    async def __aexit__(self, *_) -> None:
        await self.aclose()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', required=True, choices=[p.value for p in Provider])
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', default='Explicá qué es asyncio en dos frases.')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--no-stream', action='store_true')
    args = parser.parse_args()
    req = ChatRequest(provider=args.provider, model=args.model, prompt=args.prompt,
                      temperature=args.temperature)
    async with AsyncLLMManager() as manager:
        try:
            if args.no_stream:
                print(await manager.chat(req))
            else:
                async for token in manager.stream(req):
                    print(token, end='', flush=True)
                print()
        except LLMUnavailableError as error:
            print(f'No se pudo obtener respuesta: {error}')


if __name__ == '__main__':
    asyncio.run(main())
