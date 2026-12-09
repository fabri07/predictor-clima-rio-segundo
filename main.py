"""Script de validación: pregunta corta en modo normal y en streaming."""
import argparse
import asyncio
import sys

from dotenv import load_dotenv
from pydantic import ValidationError

from ejercicios.llm_factory import LLMConfig
from ejercicios.llm_manager import AsyncLLMManager, LLMUnavailableError, StreamInterrumpido
from schemas import ChatRequest

PREGUNTA = '¿Qué es la entropía?'


async def main() -> int:
    load_dotenv()  # carga .env (las variables ya definidas en el entorno tienen prioridad)
    config = LLMConfig.from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', default=config.llm_provider.value if config.llm_provider else None,
                        choices=['openai', 'anthropic', 'gemini'], help='por defecto: LLM_PROVIDER')
    parser.add_argument('--model', default=config.llm_model, help='por defecto: LLM_MODEL')
    parser.add_argument('--prompt', default=PREGUNTA)
    parser.add_argument('--temperature', type=float, default=0.7)
    args = parser.parse_args()
    if not args.provider or not args.model:
        print('Definí LLM_PROVIDER y LLM_MODEL en .env, o usá --provider y --model.')
        return 2
    try:
        req = ChatRequest.from_prompt(args.provider, args.model, args.prompt,
                                      temperature=args.temperature)
    except ValidationError as error:
        print(f'Parámetros inválidos:\n{error}')
        return 2

    async with AsyncLLMManager(config) as manager:
        try:
            print(f'--- Modo normal ({args.provider}/{args.model}) ---')
            respuesta = await manager.generate(req)
            print(respuesta.text)
            print(f'[tokens: entrada={respuesta.input_tokens} salida={respuesta.output_tokens}]\n')

            print('--- Modo streaming ---')
            async for fragmento in manager.stream(req):
                print(fragmento, end='', flush=True)
            print()
        except (LLMUnavailableError, StreamInterrumpido) as error:
            print(f'\nError controlado: {error}')
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
