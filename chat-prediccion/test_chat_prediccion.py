"""Tests del chat: recorte de datos y armado de la cadena, sin red ni claves."""
import asyncio  # ejecuta el código async dentro del test

import pandas as pd
from langchain_core.language_models import FakeListChatModel  # modelo simulado con respuestas fijas

import chat_prediccion as chat


def test_descarta_los_dias_finales_sin_datos():
    """El último día, vacío, no tiene que quedar en la tabla."""
    datos = pd.DataFrame({'fecha': ['2026-01-01', '2026-01-02', '2026-01-03'],
                          'temperature_2m_max': [30, 31, None],
                          'temperature_2m_min': [18, 19, None],
                          'precipitation_sum': [0, 0, None]})
    assert chat.recortar(datos)['fecha'].tolist() == ['2026-01-01', '2026-01-02']


def test_el_modelo_recibe_el_contexto_y_la_pregunta():
    """Los datos van en las instrucciones y la pregunta en el mensaje del usuario."""
    modelo = FakeListChatModel(responses=['explicación'])
    cadena = chat.crear_cadena(modelo)
    # cadena.first es el prompt: se revisan los mensajes que arma.
    prompt = cadena.first.invoke({'contexto': 'DATO-123', 'pregunta': '¿Qué dio?'}).to_messages()
    assert 'DATO-123' in prompt[0].content and prompt[1].content == '¿Qué dio?'
    assert asyncio.run(cadena.ainvoke({'contexto': 'x', 'pregunta': 'y'})) == 'explicación'
