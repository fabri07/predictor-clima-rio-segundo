"""Búsqueda semántica: consulta → embeddings (Voyage) → similitud coseno → ranking.

Imprime la tabla y la guarda en resultados.json, que después usa el informe PDF.
"""

import asyncio
import json
from pathlib import Path

import voyageai
from pydantic import BaseModel  # valida los datos, parecido a Zod
from sklearn.metrics.pairwise import cosine_similarity
from voyageai.error import VoyageError

from config import settings
from oraciones import CONSULTA, ORACIONES

# Dónde se guardan los puntajes para no tener que volver a pagar la llamada.
RUTA_RESULTADOS = Path(__file__).with_name("resultados.json")


class Resultado(BaseModel):
    """Una oración con su puntaje de similitud contra la consulta."""

    texto: str
    puntaje: float
    es_trampa: bool


def ordenar(
    vector_consulta: list[float], vectores: list[list[float]]
) -> list[Resultado]:
    """Recibe los vectores; devuelve las oraciones de la más parecida a la menos."""
    # Matrices: consulta (1 x 1024) contra oraciones (7 x 1024) = puntajes (1 x 7).
    # [0] toma la única fila.
    puntajes = cosine_similarity([vector_consulta], vectores)[0]
    resultados = [
        Resultado(texto=texto, puntaje=puntaje, es_trampa=es_trampa)
        for (texto, es_trampa), puntaje in zip(ORACIONES, puntajes, strict=True)
    ]
    return sorted(resultados, key=lambda r: r.puntaje, reverse=True)


async def buscar(cliente) -> list[Resultado]:
    """Recibe el cliente de Voyage; devuelve el ranking de las oraciones."""
    textos = [texto for texto, _ in ORACIONES]
    # input_type avisa si el texto es la pregunta o un documento a encontrar.
    modelo = settings.voyage_model
    consulta = await cliente.embed([CONSULTA], model=modelo, input_type="query")
    documentos = await cliente.embed(textos, model=modelo, input_type="document")
    return ordenar(consulta.embeddings[0], documentos.embeddings)


async def main() -> None:
    """Corre la búsqueda, muestra la tabla y la guarda."""
    # Sin clave no se puede llamar a la API: avisamos y terminamos.
    if settings.voyage_api_key is None or not settings.voyage_api_key.get_secret_value():
        print("Falta VOYAGE_API_KEY: ponela en ejercicio-embeddings/.env")
        return

    cliente = voyageai.AsyncClient(api_key=settings.voyage_api_key.get_secret_value())
    try:
        resultados = await buscar(cliente)
    except VoyageError as error:  # clave inválida, límite de pedidos, sin conexión...
        print(f"Voyage devolvió un error: {error}")
        return

    print(f"Consulta: {CONSULTA}\n")
    for r in resultados:
        marca = "TRAMPA" if r.es_trampa else "      "
        print(f"{r.puntaje:.3f}  {marca}  {r.texto}")

    datos = [r.model_dump() for r in resultados]
    RUTA_RESULTADOS.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
