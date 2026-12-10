"""Predicción educativa de temperatura máxima diaria para Río Segundo."""
import argparse
import asyncio
import json
from pathlib import Path

import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

URL = 'https://archive-api.open-meteo.com/v1/archive'
COLUMNAS = ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum']


def descargar(inicio, fin, destino, latitud=-31.65, longitud=-63.91):
    parametros = dict(latitude=latitud, longitude=longitud, start_date=inicio, end_date=fin,
                      daily=','.join(COLUMNAS), timezone='America/Argentina/Cordoba', models='era5_seamless')
    respuesta = requests.get(URL, params=parametros, timeout=90)
    respuesta.raise_for_status()
    contenido = respuesta.json()
    if 'daily' not in contenido:
        raise ValueError(f'Respuesta sin datos diarios: {contenido}')
    datos = pd.DataFrame(contenido['daily']).rename(columns={'time': 'fecha'})
    destino.parent.mkdir(parents=True, exist_ok=True)
    datos.to_csv(destino, index=False)
    return datos


def preparar(datos):
    df = datos.copy()
    df['fecha'] = pd.to_datetime(df['fecha'], errors='raise')
    df = df.sort_values('fecha').reset_index(drop=True)
    if df['fecha'].duplicated().any():
        raise ValueError('Hay fechas duplicadas')
    df = df.set_index('fecha').asfreq('D')
    for columna in COLUMNAS:
        df[columna] = pd.to_numeric(df[columna], errors='coerce')
    # Cada fila predice el día de su índice, usando solo días anteriores.
    nombres = []
    for columna in COLUMNAS:
        for rezago in (1, 2, 3, 7):
            nombre = f'{columna}_lag{rezago}'
            df[nombre] = df[columna].shift(rezago)
            nombres.append(nombre)
        nombre = f'{columna}_media7'
        df[nombre] = df[columna].shift(1).rolling(7).mean()
        nombres.append(nombre)
    df['dia_sin'] = __import__('numpy').sin(2 * __import__('numpy').pi * df.index.dayofyear / 365.25)
    df['dia_cos'] = __import__('numpy').cos(2 * __import__('numpy').pi * df.index.dayofyear / 365.25)
    nombres += ['dia_sin', 'dia_cos']
    return df.dropna(subset=nombres + ['temperature_2m_max']), nombres


def evaluar(datos, corte):
    df, variables = preparar(datos)
    entrenamiento = df[df.index < pd.Timestamp(corte)]
    prueba = df[df.index >= pd.Timestamp(corte)]
    if len(entrenamiento) < 100 or len(prueba) < 1:
        raise ValueError('Se necesitan al menos 100 días de entrenamiento y un día de prueba')
    modelo = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)
    modelo.fit(entrenamiento[variables], entrenamiento['temperature_2m_max'])
    real = prueba['temperature_2m_max']
    predicciones = modelo.predict(prueba[variables])
    persistencia = prueba['temperature_2m_max_lag1']
    def metricas(pred):
        return {'mae_c': float(mean_absolute_error(real, pred)),
                'rmse_c': float(mean_squared_error(real, pred) ** 0.5)}
    reporte = {'entrenamiento': [str(entrenamiento.index.min().date()), str(entrenamiento.index.max().date()), len(entrenamiento)],
               'prueba': [str(prueba.index.min().date()), str(prueba.index.max().date()), len(prueba)],
               'persistencia': metricas(persistencia), 'random_forest': metricas(predicciones)}
    salida = pd.DataFrame({'real_c': real, 'persistencia_c': persistencia, 'random_forest_c': predicciones})
    return reporte, salida


def predecir_siguiente(datos):
    fechas = pd.to_datetime(datos['fecha'], errors='raise')
    ultima = fechas.max()
    siguiente = ultima + pd.Timedelta(1, unit='D')
    temporal = pd.concat([datos, pd.DataFrame([{'fecha': siguiente, 'temperature_2m_max': 0}])], ignore_index=True)
    df, variables = preparar(temporal)
    if siguiente not in df.index:
        raise ValueError('Faltan datos recientes necesarios para predecir el día siguiente')
    train = df[df.index < siguiente]
    if len(train) < 100:
        raise ValueError('Se necesitan al menos 100 días de entrenamiento')
    modelo = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)
    modelo.fit(train[variables], train['temperature_2m_max'])
    return {'fecha': str(siguiente.date()), 'temperatura_maxima_c': float(modelo.predict(df.loc[[siguiente], variables])[0]),
            'ultima_fecha_datos': str(ultima.date())}


async def consultar_fuente(nombre, semaforo, demora):
    async with semaforo:
        await asyncio.sleep(demora)
        return {'fuente': nombre, 'estado': 'simulado', 'respuesta': 'Sin conexión a un proveedor real'}


async def simular():
    semaforo = asyncio.Semaphore(3)
    tareas = [asyncio.create_task(consultar_fuente(n, semaforo, d)) for n, d in
              [('Codex', .2), ('Claude Code', .4), ('Gemini', .3)]]
    resultados = await asyncio.gather(*tareas, return_exceptions=True)
    return [str(r) if isinstance(r, BaseException) else r for r in resultados]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inicio', default='2015-01-01')
    parser.add_argument('--fin', default='2025-12-31')
    parser.add_argument('--corte', default='2024-01-01', help='Primer día de prueba')
    parser.add_argument('--archivo', type=Path, default=Path('datos/historico.csv'))
    parser.add_argument('--latitud', type=float, default=-31.65, help='por defecto: Río Segundo')
    parser.add_argument('--longitud', type=float, default=-63.91)
    parser.add_argument('--usar-archivo', action='store_true')
    parser.add_argument('--analisis-ia', type=Path, help='Política JSON; activa una llamada real a una API')
    args = parser.parse_args()
    datos = pd.read_csv(args.archivo) if args.usar_archivo else descargar(args.inicio, args.fin, args.archivo, args.latitud, args.longitud)
    reporte, predicciones = evaluar(datos, args.corte)
    reporte['siguiente_dia'] = predecir_siguiente(datos)
    Path('resultados').mkdir(exist_ok=True)
    predicciones.to_csv('resultados/predicciones.csv', index_label='fecha')
    Path('resultados/metricas.json').write_text(json.dumps(reporte, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(reporte, indent=2, ensure_ascii=False))
    if args.analisis_ia:
        from selector_ia import interpretar
        try:
            resultado = asyncio.run(interpretar(reporte, args.analisis_ia))
            Path('resultados/interpretacion.json').write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + '\n')
            print(json.dumps(resultado, indent=2, ensure_ascii=False))
        except Exception as exc:
            print(f'No se pudo generar la interpretación con IA ({type(exc).__name__}); la predicción local está disponible.')


if __name__ == '__main__':
    main()
