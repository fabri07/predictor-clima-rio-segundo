"""Cliente de Anthropic (versión asíncrona del SDK)."""

from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic

from base import BaseLLMClient
from config import settings
from schemas import ChatMessage, GenerationParams, ModelResponse


class AnthropicClient(BaseLLMClient):
    def __init__(self) -> None:
        self.client = AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())
        self.model = settings.anthropic_model

    def _opciones(self, messages: list[ChatMessage], params: GenerationParams) -> dict:
        # Anthropic recibe el mensaje "system" aparte, no dentro de la lista.
        system = " ".join(m.content for m in messages if m.role == "system")
        opciones = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages if m.role != "system"],
            "max_tokens": params.max_tokens,
            # thinking desactivado: el razonamiento cuenta como tokens de salida y puede dejar el texto vacío.
            "thinking": {"type": "disabled"},
            # No se envía temperature: los modelos actuales de Anthropic la rechazan (400).
        }
        if system:
            opciones["system"] = system
        return opciones

    async def generate(self, messages, params) -> ModelResponse:
        resp = await self.client.messages.create(**self._opciones(messages, params))
        return ModelResponse(
            provider="anthropic",
            model=self.model,
            content="".join(b.text for b in resp.content if b.type == "text"),
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )

    async def stream(self, messages, params) -> AsyncIterator[str]:
        async with self.client.messages.stream(**self._opciones(messages, params)) as flujo:
            async for texto in flujo.text_stream:
                yield texto
