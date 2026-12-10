"""El contrato que cumplen todos los clientes (como una interface en TypeScript)."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, GenerationParams, ModelResponse


class BaseLLMClient(ABC):
    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], params: GenerationParams
    ) -> ModelResponse:
        """Devuelve la respuesta completa de una vez."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], params: GenerationParams
    ) -> AsyncIterator[str]:
        """Generador asíncrono: entrega la respuesta de a fragmentos."""
