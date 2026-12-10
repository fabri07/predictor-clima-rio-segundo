"""Cliente de OpenAI (versión asíncrona del SDK)."""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from base import BaseLLMClient
from config import settings
from schemas import ChatMessage, GenerationParams, ModelResponse


class OpenAIClient(BaseLLMClient):
    def __init__(self) -> None:
        self.client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
        self.model = settings.openai_model

    def _opciones(self, messages: list[ChatMessage], params: GenerationParams) -> dict:
        return {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "temperature": params.temperature,
            "max_completion_tokens": params.max_tokens,
        }

    async def generate(self, messages, params) -> ModelResponse:
        resp = await self.client.chat.completions.create(**self._opciones(messages, params))
        uso = resp.usage
        return ModelResponse(
            provider="openai",
            model=self.model,
            content=resp.choices[0].message.content or "",
            input_tokens=getattr(uso, "prompt_tokens", None),
            output_tokens=getattr(uso, "completion_tokens", None),
        )

    async def stream(self, messages, params) -> AsyncIterator[str]:
        respuesta = await self.client.chat.completions.create(
            **self._opciones(messages, params), stream=True
        )
        async for chunk in respuesta:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
