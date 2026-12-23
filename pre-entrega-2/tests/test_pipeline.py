"""Pruebas sin red ni claves: un modelo simulado entrega las respuestas en orden."""

import asyncio

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from chain import RespuestaIncompleta, process_text
from schemas import AnalisisTecnico

VALIDO = AnalisisTecnico(tecnologias=["Redis"], nivel_de_criticidad="alta", resumen_tecnico="Caché caído.")


def respuesta(parsed=None, error=None, stop_reason="tool_use"):
    raw = AIMessage(content="", response_metadata={"stop_reason": stop_reason})
    return {"raw": raw, "parsed": parsed, "parsing_error": error}


class ModeloSimulado:
    def __init__(self, *respuestas):
        self.respuestas = list(respuestas)
        self.llamadas = 0

    def with_structured_output(self, esquema, include_raw=False):
        def responder(_):
            self.llamadas += 1
            return self.respuestas[min(self.llamadas, len(self.respuestas)) - 1]

        return RunnableLambda(responder)


def ejecutar(modelo, texto="Redis no responde"):
    return asyncio.run(process_text(texto, modelo=modelo))


def test_devuelve_objeto_validado():
    modelo = ModeloSimulado(respuesta(VALIDO))
    assert ejecutar(modelo) == VALIDO
    assert modelo.llamadas == 1


@pytest.mark.parametrize(
    "mala",
    [
        respuesta(error=OutputParserException("JSON mal formado")),
        respuesta(parsed=None),
        respuesta(VALIDO, stop_reason="max_tokens"),
    ],
    ids=["json_invalido", "sin_objeto", "respuesta_cortada"],
)
def test_reintenta_y_se_recupera(mala):
    modelo = ModeloSimulado(mala, respuesta(VALIDO))
    assert ejecutar(modelo) == VALIDO
    assert modelo.llamadas == 2


def test_se_rinde_despues_de_tres_intentos():
    modelo = ModeloSimulado(respuesta(VALIDO, stop_reason="max_tokens"))
    with pytest.raises(RespuestaIncompleta):
        ejecutar(modelo)
    assert modelo.llamadas == 3


def test_no_reintenta_errores_que_no_son_de_validacion():
    def fallar(_):
        raise RuntimeError("clave inválida")

    modelo = ModeloSimulado(respuesta(VALIDO))
    modelo.with_structured_output = lambda *a, **k: RunnableLambda(fallar)
    with pytest.raises(RuntimeError):
        ejecutar(modelo)


def test_texto_vacio_no_llama_al_modelo():
    modelo = ModeloSimulado(respuesta(VALIDO))
    with pytest.raises(ValueError):
        ejecutar(modelo, "   ")
    assert modelo.llamadas == 0


@pytest.mark.parametrize(
    "cambio",
    [{"tecnologias": []}, {"tecnologias": ["  "]}, {"nivel_de_criticidad": "critica"}, {"resumen_tecnico": " "}],
)
def test_el_esquema_rechaza_datos_invalidos(cambio):
    with pytest.raises(ValidationError):
        AnalisisTecnico(**{**VALIDO.model_dump(), **cambio})


@pytest.mark.parametrize("relleno", ["<UNKNOWN>", "unknown", "N/A", "Desconocida", "ninguna"])
def test_el_esquema_rechaza_tecnologias_de_relleno(relleno):
    with pytest.raises(ValidationError):
        AnalisisTecnico(**{**VALIDO.model_dump(), "tecnologias": [relleno]})
