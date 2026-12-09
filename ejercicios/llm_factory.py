"""Clientes asíncronos de LLM mediante una interfaz y una fábrica comunes."""
import argparse
import asyncio
import os
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path

from google import genai
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic import BaseModel, SecretStr
from dotenv import dotenv_values


class Provider(str, Enum):
    OPENAI = 'openai'
    ANTHROPIC = 'anthropic'
    GEMINI = 'gemini'


class LLMConfig(BaseModel):
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    @classmethod
    def from_env(cls) -> 'LLMConfig':
        values = dotenv_values(Path(__file__).resolve().parent.parent / '.env')
        return cls(openai_api_key=os.getenv('OPENAI_API_KEY', values.get('OPENAI_API_KEY')),
                   anthropic_api_key=os.getenv('ANTHROPIC_API_KEY', values.get('ANTHROPIC_API_KEY')),
                   gemini_api_key=os.getenv('GEMINI_API_KEY', values.get('GEMINI_API_KEY')))

    def key_for(self, provider: Provider) -> SecretStr:
        keys = {Provider.OPENAI: self.openai_api_key, Provider.ANTHROPIC: self.anthropic_api_key,
                Provider.GEMINI: self.gemini_api_key}
        if provider not in keys:
            raise ValueError(f'Proveedor no soportado: {provider}')
        key = keys[provider]
        if key is None or not key.get_secret_value().strip():
            raise ValueError(f'Falta la API key para {provider.value}')
        return key


class BaseLLMClient(ABC):
    @abstractmethod
    async def chat(self, prompt: str) -> str:
        """Envía un mensaje y devuelve texto."""

    @abstractmethod
    async def close(self) -> None:
        """Libera los recursos del cliente HTTP."""


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: SecretStr, model: str):
        self.model = model
        self.client = AsyncOpenAI(api_key=api_key.get_secret_value())

    async def chat(self, prompt: str) -> str:
        response = await self.client.responses.create(model=self.model, input=prompt)
        return response.output_text

    async def close(self) -> None:
        await self.client.close()


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: SecretStr, model: str):
        self.model = model
        self.client = AsyncAnthropic(api_key=api_key.get_secret_value())

    async def chat(self, prompt: str) -> str:
        response = await self.client.messages.create(
            model=self.model, max_tokens=512,
            messages=[{'role': 'user', 'content': prompt}],
        )
        return ''.join(block.text for block in response.content if block.type == 'text')

    async def close(self) -> None:
        await self.client.close()


class GeminiClient(BaseLLMClient):
    def __init__(self, api_key: SecretStr, model: str):
        self.model = model
        self.client = genai.Client(api_key=api_key.get_secret_value()).aio

    async def chat(self, prompt: str) -> str:
        response = await self.client.models.generate_content(model=self.model, contents=prompt)
        return response.text or ''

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
        print(await client.chat(args.prompt))
    finally:
        await client.close()


if __name__ == '__main__':
    asyncio.run(main())
