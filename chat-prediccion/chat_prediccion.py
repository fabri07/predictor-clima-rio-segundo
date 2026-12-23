"""Chat sobre la predicción del clima: predictor.py calcula y el modelo solo explica.

Flujo: datos → predictor → contexto → prompt → modelo → texto.
"""

import asyncio  # ejecuta funciones async
import json  # convierte diccionarios a texto y al revés (≈ JSON.stringify / JSON.parse)
import os
import sys  # sys.path es la lista de carpetas donde Python busca los imports
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser  # deja solo el texto de la respuesta
from langchain_core.prompts import ChatPromptTemplate

# 1) PREDICTOR: está en la carpeta de arriba, así que se la suma a la búsqueda de imports.
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from predictor import COLUMNAS, descargar, evaluar, predecir_siguiente  # noqa: E402

# 2) INSTRUCCIONES: limitan al modelo a explicar los datos. {contexto} ≈ ${contexto} en JavaScript.
INSTRUCCIONES = """Explicás los resultados de un predictor educativo de la temperatura máxima en Río Segundo, Córdoba.
Usá solo los datos de abajo. Si la respuesta no está en ellos, decí que no tenés ese dato.
No calcules ni inventes pronósticos: solo existe el de la fecha indicada.
Si esa fecha es anterior o igual a la de hoy, aclaralo: no es un pronóstico a futuro.
Los datos son de reanálisis (ERA5), no de una estación local, y esto no sirve para alertas.
Respondé breve y en español.

Datos:
{contexto}"""


# 3) DATOS: la fuente publica con demora y los últimos días pueden venir vacíos.
def recortar(datos):
    """Recibe la tabla de datos; la devuelve sin los días finales que todavía están vacíos."""
    # True en las filas que tienen todas las columnas.
    completos = datos[COLUMNAS].notna().all(axis=1)
    # Sin ningún día completo no hay nada que predecir.
    if not completos.any():
        raise ValueError('La descarga no trajo ningún día completo')
    # Se corta en el último día completo.
    return datos.loc[: completos[completos].index[-1]]


# 4) CONTEXTO: todo lo que el modelo puede saber.
def armar_contexto(datos, hoy):
    """Recibe los datos y la fecha de hoy; devuelve un texto JSON con la predicción y sus errores."""
    # Prueba el predictor con datos desde 2024 para saber cuánto suele equivocarse.
    reporte, _ = evaluar(datos, '2024-01-01')
    # ensure_ascii=False mantiene legibles las tildes y el símbolo °.
    return json.dumps(
        {
            'fecha_de_hoy': str(hoy),
            'prediccion': predecir_siguiente(datos),
            'ultimos_7_dias': datos.tail(7).to_dict(orient='records'),
            'unidades': {'temperaturas': '°C', 'precipitacion': 'mm'},
            'error_medio_en_pruebas_c': {
                'random_forest': round(reporte['random_forest']['mae_c'], 2),
                'repetir_la_maxima_de_ayer': round(reporte['persistencia']['mae_c'], 2),
            },
            'periodo_de_prueba': reporte['prueba'][:2],
        },
        ensure_ascii=False,
    )


# 5) CADENA: LCEL, el "|" pasa la salida de cada eslabón al siguiente.
def crear_cadena(modelo):
    """Recibe un modelo; devuelve la cadena prompt | modelo | texto."""
    prompt = ChatPromptTemplate.from_messages([('system', INSTRUCCIONES), ('human', '{pregunta}')])
    return prompt | modelo | StrOutputParser()


# 6) CHAT: prepara los datos una sola vez y después responde preguntas.
async def main():
    """No recibe ni devuelve nada; corre el chat en la terminal hasta que se escribe "salir"."""
    # Lee las claves; lo que ya está cargado no se pisa.
    load_dotenv(Path(__file__).with_name('.env'))
    load_dotenv(RAIZ / 'modulo-2-lcel' / '.env')  # reutiliza la clave ya configurada
    # Sin modelo o sin clave no tiene sentido descargar nada.
    nombre_modelo = os.getenv('LLM_MODEL')
    if not nombre_modelo or not os.getenv('ANTHROPIC_API_KEY'):
        raise SystemExit('Faltan LLM_MODEL o ANTHROPIC_API_KEY en chat-prediccion/.env o modulo-2-lcel/.env')
    cadena = crear_cadena(ChatAnthropic(model=nombre_modelo, max_tokens=2048))

    # La descarga y el entrenamiento se hacen una vez, antes de preguntar.
    hoy = date.today()
    print('Descargando datos y entrenando el predictor...')
    datos = recortar(descargar('2015-01-01', str(hoy), RAIZ / 'datos' / 'chat.csv'))
    contexto = armar_contexto(datos, hoy)
    prediccion = json.loads(contexto)['prediccion']
    print(f"Máxima estimada para el {prediccion['fecha']}: {prediccion['temperatura_maxima_c']:.1f} °C "
          f"(datos hasta el {prediccion['ultima_fecha_datos']}).")
    print('Preguntá sobre este resultado. Para terminar: salir. No recuerda las preguntas anteriores.')
    # Bucle del chat: cada pregunta es una llamada nueva, sin memoria de las anteriores.
    while True:
        # Ctrl+C o Ctrl+D cierran el chat sin mostrar un error.
        try:
            pregunta = input('\n> ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pregunta.lower() == 'salir':
            break
        if pregunta:
            print(await cadena.ainvoke({'contexto': contexto, 'pregunta': pregunta}))


# 7) ARRANQUE: corre solo al ejecutar este archivo, no al importarlo.
if __name__ == '__main__':
    asyncio.run(main())
