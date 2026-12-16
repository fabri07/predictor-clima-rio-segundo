"""Primera cadena LCEL asíncrona: prompt → modelo → texto."""

import asyncio
import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


def crear_cadena(modelo):
    """Compone la cadena; el modelo se puede sustituir en las pruebas."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Sos un docente de inteligencia artificial. Respondé con claridad y brevedad."),
            ("human", "{pregunta}"),
        ]
    )
    return prompt | modelo | StrOutputParser()


async def main():
    load_dotenv()
    proveedor = os.getenv("LLM_PROVIDER", "anthropic").lower()
    nombre_modelo = os.getenv("LLM_MODEL")
    if not nombre_modelo:
        raise ValueError("Configurá LLM_MODEL en el archivo .env")
    if proveedor == "anthropic":
        # Sin temperature: los modelos actuales de Anthropic la rechazan (400).
        # max_tokens limita la salida, incluido el razonamiento del modelo.
        modelo = ChatAnthropic(model=nombre_modelo, max_tokens=2048)
    elif proveedor == "openai":
        modelo = ChatOpenAI(model=nombre_modelo, temperature=0)
    else:
        raise ValueError("LLM_PROVIDER debe ser 'anthropic' u 'openai'")

    cadena = crear_cadena(modelo)
    respuesta = await cadena.ainvoke({"pregunta": "¿Qué es la entropía?"})
    print(respuesta)


if __name__ == "__main__":
    asyncio.run(main())
