"""Script de prueba: manda textos de ejemplo por todo el flujo y muestra el JSON.

Hace llamadas reales a la API, así que puede tener costo.
"""

import asyncio  # ejecuta funciones async
import logging
import sys  # para leer lo que se escribe después de "python main.py"


from chain import ERRORES_REINTENTABLES, process_text

# 1) EJEMPLOS: uno claro y otro ambiguo, como prueba de estrés.
EJEMPLOS = {
    "Log de error": (
        "2026-12-23 03:14:07 ERROR api-gateway: el servicio FastAPI devuelve 503. "
        "El pool de conexiones a PostgreSQL está agotado (100/100) y la caché en Redis expira "
        "bajo carga. Usuarios sin poder iniciar sesión."
    ),
    "Texto ambiguo": "El sistema anda medio raro desde ayer, a veces la cosa esa tarda. Habría que verlo.",
}


# 2) EJECUCIÓN: procesa los textos de a uno.
async def main(textos: dict[str, str]) -> None:
    """Recibe un diccionario título → texto; imprime el resultado de cada uno y no devuelve nada."""
    for titulo, texto in textos.items():
        print(f"\n=== {titulo} ===\n{texto}")
        # try/except: si un texto falla, se informa y se sigue con el siguiente.
        try:
            resultado = await process_text(texto)
        except ERRORES_REINTENTABLES as error:
            print(f"Sin resultado válido: {type(error).__name__}: {error}")
        except Exception as error:  # clave inválida, sin red o sin crédito: avisa sin traceback
            print(f"No se pudo llamar al modelo: {type(error).__name__}: {error}")
        else:
            print(resultado.model_dump_json(indent=2))


# 3) ARRANQUE: corre solo al ejecutar este archivo, no al importarlo.
if __name__ == "__main__":
    # Hace visibles los mensajes INFO del pipeline.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # LangChain imprime un traceback al parsear una respuesta cortada; el pipeline ya lo informa.
    logging.getLogger("langchain_core.output_parsers.openai_tools").setLevel(logging.CRITICAL)
    # Si se escribió un texto en la terminal, se usa ese en lugar de los ejemplos.
    propio = " ".join(sys.argv[1:])
    asyncio.run(main({"Texto propio": propio} if propio else EJEMPLOS))
