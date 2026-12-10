"""Pregunta "¿Qué es la entropía?" en modo normal y en streaming.

Correr:  python main.py
Cambiá LLM_PROVIDER en el .env (openai | anthropic): este archivo no cambia.
"""

import asyncio
import sys

from pydantic import ValidationError

from fabrica import LLMError, crear_cliente, generar_con_reintentos, stream_con_reintentos
from schemas import ChatMessage, GenerationParams


async def main() -> int:
    try:
        cliente = crear_cliente()
        mensajes = [
            ChatMessage(role="system", content="Sos un profesor de física. Respondé en dos oraciones."),
            ChatMessage(role="user", content="¿Qué es la entropía?"),
        ]
        params = GenerationParams(temperature=0.5, max_tokens=200)
    except (LLMError, ValidationError) as error:
        print(f"❌ {error}")
        return 2

    try:
        print("--- Modo normal ---")
        respuesta = await generar_con_reintentos(cliente, mensajes, params)
        print(f"[{respuesta.provider}/{respuesta.model}] {respuesta.content}")
        print(f"(tokens: entrada={respuesta.input_tokens}, salida={respuesta.output_tokens})")

        print("\n--- Modo streaming ---")
        async for fragmento in stream_con_reintentos(cliente, mensajes, params):
            print(fragmento, end="", flush=True)
        print()
    except LLMError as error:
        print(f"\n❌ {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
