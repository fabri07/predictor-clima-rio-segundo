"""Chat de terminal para probar la cadena de main.py. Cada pregunta genera una llamada real."""

import asyncio
import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

from main import crear_cadena


async def main():
    load_dotenv()
    cadena = crear_cadena(ChatAnthropic(model=os.environ["LLM_MODEL"], max_tokens=2048))
    print("Escribí tu pregunta. Para terminar: salir. No recuerda las preguntas anteriores.")
    while True:
        try:
            pregunta = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pregunta.lower() == "salir":
            break
        if pregunta:
            print(await cadena.ainvoke({"pregunta": pregunta}))


if __name__ == "__main__":
    asyncio.run(main())
