"""Tests de la comparación de la palabra "banco", con un cliente simulado."""

import asyncio
from types import SimpleNamespace  # objeto simple con atributos

import polisemia


class ClienteFalso:
    """Imita a voyageai.AsyncClient y cuenta los pedidos."""

    pedidos = 0

    async def embed(self, textos, model, input_type):
        """Devuelve vectores inventados: frases y sentidos en el mismo orden."""
        self.pedidos += 1
        return SimpleNamespace(embeddings=[[1, 0], [0, 1], [1, 0], [0, 1]])


def test_comparar_arma_la_matriz():
    """Un solo pedido; la matriz es de 2 frases por 2 sentidos."""
    cliente = ClienteFalso()

    comparacion = asyncio.run(polisemia.comparar(cliente))

    assert cliente.pedidos == 1
    assert comparacion.puntajes == [[1.0, 0.0], [0.0, 1.0]]
    assert comparacion.dimensiones == 2
