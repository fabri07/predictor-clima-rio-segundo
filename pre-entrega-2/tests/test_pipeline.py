"""Tests de todo el flujo con un modelo simulado: sin red, sin claves y sin gastar crédito."""

import asyncio  # ejecuta el código async dentro de cada test

import pytest  # herramienta de tests (≈ Jest en JavaScript)
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from chain import RespuestaIncompleta, process_text
from schemas import AnalisisTecnico

# 1) AYUDAS: un resultado correcto para reutilizar.
VALIDO = AnalisisTecnico(tecnologias=["Redis"], nivel_de_criticidad="alta", resumen_tecnico="Caché caído.")


def respuesta(parsed=None, error=None, stop_reason="tool_use"):
    """Recibe objeto, error y motivo de corte; devuelve una salida como la del modelo real."""
    raw = AIMessage(content="", response_metadata={"stop_reason": stop_reason})
    return {"raw": raw, "parsed": parsed, "parsing_error": error}


# 2) MODELO SIMULADO: devuelve las respuestas en orden y cuenta las llamadas.
class ModeloSimulado:
    """Reemplaza al modelo real en los tests."""

    def __init__(self, *respuestas):
        """Recibe las respuestas que va a devolver."""
        self.respuestas = list(respuestas)
        self.llamadas = 0

    def with_structured_output(self, esquema, include_raw=False):
        """Recibe el esquema (no lo usa); devuelve un eslabón que entrega la próxima respuesta."""

        def responder(_):
            """Ignora el prompt; devuelve la respuesta que toca (repite la última)."""
            self.llamadas += 1
            return self.respuestas[min(self.llamadas, len(self.respuestas)) - 1]

        return RunnableLambda(responder)


def ejecutar(modelo, texto="Redis no responde"):
    """Recibe un modelo y un texto; corre process_text y devuelve su resultado."""
    return asyncio.run(process_text(texto, modelo=modelo))


# 3) CADENA: casos que salen bien, se recuperan o fallan.
def test_devuelve_objeto_validado():
    """Con una respuesta correcta alcanza una sola llamada."""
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
    """Si la primera respuesta es mala, el segundo intento la salva."""
    modelo = ModeloSimulado(mala, respuesta(VALIDO))
    assert ejecutar(modelo) == VALIDO
    assert modelo.llamadas == 2


def test_se_rinde_despues_de_tres_intentos():
    """Si siempre llega cortada, prueba tres veces y lanza el error."""
    modelo = ModeloSimulado(respuesta(VALIDO, stop_reason="max_tokens"))
    with pytest.raises(RespuestaIncompleta):
        ejecutar(modelo)
    assert modelo.llamadas == 3


def test_no_reintenta_errores_que_no_son_de_validacion():
    """Un error como una clave inválida sube enseguida, sin reintentos."""

    def fallar(_):
        """Ignora el prompt y falla siempre."""
        raise RuntimeError("clave inválida")

    modelo = ModeloSimulado(respuesta(VALIDO))
    # Se reemplaza el método para que el eslabón del modelo explote.
    modelo.with_structured_output = lambda *a, **k: RunnableLambda(fallar)
    with pytest.raises(RuntimeError):
        ejecutar(modelo)


def test_texto_vacio_no_llama_al_modelo():
    """Un texto en blanco se rechaza antes de gastar una llamada."""
    modelo = ModeloSimulado(respuesta(VALIDO))
    with pytest.raises(ValueError):
        ejecutar(modelo, "   ")
    assert modelo.llamadas == 0


# 4) ESQUEMA: datos que Pydantic tiene que rechazar.
@pytest.mark.parametrize(
    "cambio",
    [{"tecnologias": []}, {"tecnologias": ["  "]}, {"nivel_de_criticidad": "critica"}, {"resumen_tecnico": " "}],
)
def test_el_esquema_rechaza_datos_invalidos(cambio):
    """Listas o textos vacíos y criticidades inventadas no pasan."""
    with pytest.raises(ValidationError):
        AnalisisTecnico(**{**VALIDO.model_dump(), **cambio})


@pytest.mark.parametrize("relleno", ["<UNKNOWN>", "unknown", "N/A", "Desconocida", "ninguna"])
def test_el_esquema_rechaza_tecnologias_de_relleno(relleno):
    """Un relleno como UNKNOWN no cuenta como tecnología."""
    with pytest.raises(ValidationError):
        AnalisisTecnico(**{**VALIDO.model_dump(), "tecnologias": [relleno]})
