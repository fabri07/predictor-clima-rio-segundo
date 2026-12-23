"""Tests de la similitud y la búsqueda con un cliente simulado: no llaman a la API."""

import asyncio
from types import SimpleNamespace  # objeto simple con atributos

import pytest
from pydantic import SecretStr
from voyageai.error import VoyageError

import similitud


class ClienteFalso:
    """Imita a voyageai.AsyncClient y anota con qué input_type lo llamaron."""

    def __init__(self):
        self.tipos = []

    async def embed(self, textos, model, input_type):
        """Recibe textos; devuelve un vector inventado por cada uno."""
        self.tipos.append(input_type)
        return SimpleNamespace(embeddings=[[1.0, float(i)] for i in range(len(textos))])


class ClienteRoto:
    """Simula una API caída o con límite de pedidos."""

    async def embed(self, textos, model, input_type):
        """Falla siempre."""
        raise VoyageError("límite de pedidos")


def test_ordenar(monkeypatch):
    """El vector igual puntúa 1, el perpendicular 0, y salen de mayor a menor."""
    monkeypatch.setattr(similitud, "ORACIONES", [("lejos", True), ("igual", False)])

    resultados = similitud.ordenar([1, 0], [[0, 1], [1, 0]])

    assert [r.texto for r in resultados] == ["igual", "lejos"]
    assert resultados[0].puntaje == pytest.approx(1.0)
    assert resultados[1].puntaje == pytest.approx(0.0)


def test_buscar_usa_query_y_document():
    """La consulta se embebe como query y las 7 oraciones como document."""
    cliente = ClienteFalso()

    resultados = asyncio.run(similitud.buscar(cliente))

    assert cliente.tipos == ["query", "document"]
    assert len(resultados) == 7
    assert sum(r.es_trampa for r in resultados) == 2


def test_sin_clave(monkeypatch, capsys):
    """Sin clave avisa dónde ponerla y no crea ningún cliente."""
    monkeypatch.setattr(similitud.settings, "voyage_api_key", None)
    monkeypatch.setattr(similitud.voyageai, "AsyncClient", pytest.fail)

    asyncio.run(similitud.main())

    assert ".env" in capsys.readouterr().out


def test_error_de_api_no_pisa_resultados(monkeypatch, capsys, tmp_path):
    """Si la API falla, avisa y el archivo anterior queda igual."""
    ruta = tmp_path / "resultados.json"
    ruta.write_text("anterior")
    monkeypatch.setattr(similitud, "RUTA_RESULTADOS", ruta)
    monkeypatch.setattr(similitud.settings, "voyage_api_key", SecretStr("falsa"))
    monkeypatch.setattr(similitud.voyageai, "AsyncClient", lambda **_: ClienteRoto())

    asyncio.run(similitud.main())

    assert "límite de pedidos" in capsys.readouterr().out
    assert ruta.read_text() == "anterior"
