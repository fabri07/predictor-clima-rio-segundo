"""Polisemia: la palabra "banco" en dos contextos, comparada contra sus dos sentidos.

Guarda la matriz de puntajes en polisemia.json, que después usa el informe PDF.
"""

import asyncio
from pathlib import Path

import voyageai
from pydantic import BaseModel  # valida los datos, parecido a Zod
from sklearn.metrics.pairwise import cosine_similarity
from voyageai.error import VoyageError

from config import settings

# Dos frases con la misma palabra y una descripción de cada sentido (sin decir "banco").
FRASES = ["Me senté en el banco a descansar.", "El banco me aprobó el préstamo."]
SENTIDOS = ["Un asiento largo en una plaza.", "Una entidad financiera que presta dinero."]
RUTA_POLISEMIA = Path(__file__).with_name("polisemia.json")


class Comparacion(BaseModel):
    """Matriz de puntajes: una fila por frase y una columna por sentido."""

    frases: list[str]
    sentidos: list[str]
    puntajes: list[list[float]]
    dimensiones: int  # cuántos números tiene cada vector


async def comparar(cliente) -> Comparacion:
    """Recibe el cliente de Voyage; devuelve los puntajes frase contra sentido."""
    # Un solo pedido con los 4 textos; todos se tratan igual ("document").
    respuesta = await cliente.embed(
        FRASES + SENTIDOS, model=settings.voyage_model, input_type="document"
    )
    vectores = respuesta.embeddings
    matriz = cosine_similarity(vectores[:2], vectores[2:])  # (2 x n) contra (2 x n) = 2 x 2
    return Comparacion(
        frases=FRASES,
        sentidos=SENTIDOS,
        puntajes=matriz.tolist(),
        dimensiones=len(vectores[0]),
    )


async def main() -> None:
    """Corre la comparación, la muestra y la guarda."""
    # Sin clave no se puede llamar a la API: avisamos y terminamos.
    if settings.voyage_api_key is None or not settings.voyage_api_key.get_secret_value():
        print("Falta VOYAGE_API_KEY: ponela en ejercicio-embeddings/.env")
        return

    cliente = voyageai.AsyncClient(api_key=settings.voyage_api_key.get_secret_value())
    try:
        comparacion = await comparar(cliente)
    except VoyageError as error:  # clave inválida, límite de pedidos, sin conexión...
        print(f"Voyage devolvió un error: {error}")
        return

    for frase, fila in zip(comparacion.frases, comparacion.puntajes):
        print(f"{fila[0]:.3f}  {fila[1]:.3f}  {frase}")
    print(f"Dimensiones de cada vector: {comparacion.dimensiones}")
    RUTA_POLISEMIA.write_text(comparacion.model_dump_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
