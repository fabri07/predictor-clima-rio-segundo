"""Prueba del pipeline: un log claro y un texto ambiguo. Hace llamadas reales a la API."""

import asyncio
import logging
import sys


from chain import ERRORES_REINTENTABLES, process_text

EJEMPLOS = {
    "Log de error": (
        "2026-12-23 03:14:07 ERROR api-gateway: el servicio FastAPI devuelve 503. "
        "El pool de conexiones a PostgreSQL está agotado (100/100) y la caché en Redis expira "
        "bajo carga. Usuarios sin poder iniciar sesión."
    ),
    "Texto ambiguo": "El sistema anda medio raro desde ayer, a veces la cosa esa tarda. Habría que verlo.",
}


async def main(textos: dict[str, str]) -> None:
    for titulo, texto in textos.items():
        print(f"\n=== {titulo} ===\n{texto}")
        try:
            resultado = await process_text(texto)
        except ERRORES_REINTENTABLES as error:
            print(f"Sin resultado válido: {type(error).__name__}: {error}")
        except Exception as error:  # clave inválida, sin red o sin crédito: avisa sin traceback
            print(f"No se pudo llamar al modelo: {type(error).__name__}: {error}")
        else:
            print(resultado.model_dump_json(indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # LangChain imprime un traceback al parsear una respuesta cortada; el pipeline ya lo informa.
    logging.getLogger("langchain_core.output_parsers.openai_tools").setLevel(logging.CRITICAL)
    propio = " ".join(sys.argv[1:])
    asyncio.run(main({"Texto propio": propio} if propio else EJEMPLOS))
