"""Clientes asíncronos de LLM mediante una interfaz y una fábrica comunes."""
import argparse
import asyncio
import os
from collections.abc import AsyncIterator
from abc import ABC, abstractmethod
from pathlib import Path

from google import genai
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic import BaseModel, SecretStr
from dotenv import dotenv_values

from schemas import ChatMessage, ModelResponse, Provider


class LLMConfig(BaseModel):
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    llm_provider: Provider | None = None  # proveedor por defecto (LLM_PROVIDER)
    llm_model: str | None = None          # modelo por defecto (LLM_MODEL)

    @classmethod
    def from_env(cls) -> 'LLMConfig':
        values = dotenv_values(Path(__file__).resolve().parent.parent / '.env')
        return cls(openai_api_key=os.getenv('OPENAI_API_KEY', values.get('OPENAI_API_KEY')),
                   anthropic_api_key=os.getenv('ANTHROPIC_API_KEY', values.get('ANTHROPIC_API_KEY')),
                   gemini_api_key=os.getenv('GEMINI_API_KEY', values.get('GEMINI_API_KEY')),
                   llm_provider=os.getenv('LLM_PROVIDER', values.get('LLM_PROVIDER')) or None,
                   llm_model=os.getenv('LLM_MODEL', values.get('LLM_MODEL')) or None)

    def key_for(self, provider: Provider) -> SecretStr:
        keys = {Provider.OPENAI: self.openai_api_key, Provider.ANTHROPIC: self.anthropic_api_key,
                Provider.GEMINI: self.gemini_api_key}
        key = keys[provider]
        if key is None or not key.get_secret_value().strip():
            raise ValueError(f'Falta la API key para {provider.value}')
        return key


class BaseLLMClient(ABC):
    provider: Provider
    model: str

    @abstractmethod
    async def generate(self, messages: list[ChatMessage], *, temperature: float | None = None,
                       max_tokens: int | None = None) -> ModelResponse:
        """Envía la conversación y devuelve la respuesta completa."""

    @abstractmethod
    def stream(self, messages: list[ChatMessage], *, temperature: float | None = None,
               max_tokens: int | None = None) -> AsyncIterator[str]:
        """Generador asíncrono que entrega el texto por fragmentos al llegar."""

    @abstractmethod
    async def close(self) -> None:
        """Libera los recursos del cliente HTTP."""

    def _respuesta(self, texto: str, entrada=None, salida=None) -> ModelResponse:
        return ModelResponse(text=texto, provider=self.provider, model=self.model,
                             input_tokens=entrada, output_tokens=salida)


def _separar_sistema(messages: list[ChatMessage]) -> tuple[str | None, list[ChatMessage]]:
    sistema = '\n'.join(m.content for m in messages if m.role == 'system') or None
    return sistema, [m for m in messages if m.role != 'system']


class OpenAIClient(BaseLLMClient):
    provider = Provider.OPENAI

    def __init__(self, api_key: SecretStr, model: str):
        self.model = model
        self.client = AsyncOpenAI(api_key=api_key.get_secret_value())

    def _opciones(self, messages, temperature, max_tokens) -> dict:
        opciones = {'model': self.model, 'input': [m.model_dump() for m in messages]}
        if temperature is not None:
            opciones['temperature'] = temperature
        if max_tokens is not None:
            opciones['max_output_tokens'] = max_tokens
        return opciones

    async def generate(self, messages, *, temperature=None, max_tokens=None) -> ModelResponse:
        r = await self.client.responses.create(**self._opciones(messages, temperature, max_tokens))
        uso = getattr(r, 'usage', None)
        return self._respuesta(r.output_text, getattr(uso, 'input_tokens', None),
                               getattr(uso, 'output_tokens', None))

    async def stream(self, messages, *, temperature=None, max_tokens=None) -> AsyncIterator[str]:
        eventos = await self.client.responses.create(
            stream=True, **self._opciones(messages, temperature, max_tokens))
        async for evento in eventos:
            if evento.type == 'response.output_text.delta':
                yield evento.delta

    async def close(self) -> None:
        await self.client.close()


class AnthropicClient(BaseLLMClient):
    provider = Provider.ANTHROPIC

    def __init__(self, api_key: SecretStr, model: str, max_tokens: int = 512):
        self.model = model
        self.max_tokens = max_tokens
        self.client = AsyncAnthropic(api_key=api_key.get_secret_value())

    def _opciones(self, messages, temperature, max_tokens) -> dict:
        sistema, conversacion = _separar_sistema(messages)
        # thinking desactivado: el razonamiento cuenta como tokens de salida y puede dejar la respuesta vacía.
        opciones = {'model': self.model, 'max_tokens': max_tokens or self.max_tokens,
                    'thinking': {'type': 'disabled'},
                    'messages': [m.model_dump() for m in conversacion]}
        if sistema:
            opciones['system'] = sistema
        if temperature is not None:
            opciones['temperature'] = temperature
        return opciones

    async def generate(self, messages, *, temperature=None, max_tokens=None) -> ModelResponse:
        r = await self.client.messages.create(**self._opciones(messages, temperature, max_tokens))
        texto = ''.join(b.text for b in r.content if b.type == 'text')
        uso = getattr(r, 'usage', None)
        return self._respuesta(texto, getattr(uso, 'input_tokens', None), getattr(uso, 'output_tokens', None))

    async def stream(self, messages, *, temperature=None, max_tokens=None) -> AsyncIterator[str]:
        async with self.client.messages.stream(**self._opciones(messages, temperature, max_tokens)) as flujo:
            async for texto in flujo.text_stream:
                yield texto

    async def close(self) -> None:
        await self.client.close()


class GeminiClient(BaseLLMClient):
    provider = Provider.GEMINI

    def __init__(self, api_key: SecretStr, model: str):
        self.model = model
        self.client = genai.Client(api_key=api_key.get_secret_value()).aio

    def _opciones(self, messages, temperature, max_tokens) -> dict:
        sistema, conversacion = _separar_sistema(messages)
        config = {}
        if sistema:
            config['system_instruction'] = sistema
        if temperature is not None:
            config['temperature'] = temperature
        if max_tokens is not None:
            config['max_output_tokens'] = max_tokens
        contenido = [{'role': 'model' if m.role == 'assistant' else 'user', 'parts': [{'text': m.content}]}
                     for m in conversacion]
        opciones = {'model': self.model, 'contents': contenido}
        if config:
            opciones['config'] = config
        return opciones

    async def generate(self, messages, *, temperature=None, max_tokens=None) -> ModelResponse:
        r = await self.client.models.generate_content(**self._opciones(messages, temperature, max_tokens))
        uso = getattr(r, 'usage_metadata', None)
        return self._respuesta(r.text or '', getattr(uso, 'prompt_token_count', None),
                               getattr(uso, 'candidates_token_count', None))

    async def stream(self, messages, *, temperature=None, max_tokens=None) -> AsyncIterator[str]:
        flujo = await self.client.models.generate_content_stream(
            **self._opciones(messages, temperature, max_tokens))
        async for fragmento in flujo:
            if fragmento.text:
                yield fragmento.text

    async def close(self) -> None:
        await self.client.aclose()


class LLMFactory:
    @staticmethod
    def create_client(provider: Provider, config: LLMConfig, model: str) -> BaseLLMClient:
        if provider == Provider.OPENAI:
            return OpenAIClient(config.key_for(Provider.OPENAI), model)
        elif provider == Provider.ANTHROPIC:
            return AnthropicClient(config.key_for(Provider.ANTHROPIC), model)
        elif provider == Provider.GEMINI:
            return GeminiClient(config.key_for(Provider.GEMINI), model)
        raise ValueError(f'Proveedor no soportado: {provider}')


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', required=True, choices=[p.value for p in Provider])
    parser.add_argument('--model', required=True, help='Identificador de modelo habilitado en tu cuenta')
    parser.add_argument('--prompt', default='Hola, ¿cómo funciona una fábrica de clientes?')
    args = parser.parse_args()
    client = LLMFactory.create_client(Provider(args.provider), LLMConfig.from_env(), args.model)
    try:
        print((await client.generate([ChatMessage(role='user', content=args.prompt)])).text)
    finally:
        await client.close()


if __name__ == '__main__':
    asyncio.run(main())
