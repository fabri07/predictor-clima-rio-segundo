"""Predictor educativo de temperatura máxima para varias localidades de Córdoba.

Datos: Open-Meteo (reanálisis ERA5, gratis y sin key para uso no comercial).
Uso:  python provincia_cordoba.py [--analisis-ia politica.json]
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import pandas as pd
import requests

from predictor import descargar, evaluar, predecir_siguiente

LOCALIDADES = {
    'Córdoba': (-31.42, -64.18), 'Río Cuarto': (-33.13, -64.35), 'Villa María': (-32.41, -63.24),
    'San Francisco': (-31.43, -62.08), 'Villa Carlos Paz': (-31.42, -64.50), 'Río Segundo': (-31.65, -63.91),
    'Alta Gracia': (-31.66, -64.43), 'Bell Ville': (-32.63, -62.69), 'Cruz del Eje': (-30.73, -64.80),
    'Villa Dolores': (-31.95, -65.19), 'Laboulaye': (-34.13, -63.39), 'Deán Funes': (-30.42, -64.35),
}


def descargar_con_espera(inicio, fin, archivo, latitud, longitud, intentos=4):
    """La API gratuita limita las llamadas por minuto (más peso si el rango es largo): ante un 429 espera y reintenta."""
    for intento in range(1, intentos + 1):
        try:
            return descargar(inicio, fin, archivo, latitud, longitud)
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code != 429 or intento == intentos:
                raise
            print(f'  límite de la API gratuita (429): espero 65 s y reintento ({intento}/{intentos - 1})')
            time.sleep(65)


def procesar(nombre, latitud, longitud, args):
    archivo = Path('datos/cordoba') / (nombre.lower().replace(' ', '_').replace('á', 'a').replace('é', 'e')
                                       .replace('í', 'i').replace('ó', 'o').replace('ú', 'u').replace('ñ', 'n') + '.csv')
    if archivo.exists() and args.usar_archivos:
        datos = pd.read_csv(archivo)
    else:
        datos = descargar_con_espera(args.inicio, args.fin, archivo, latitud, longitud)
        time.sleep(1)  # cortesía con la API gratuita
    reporte, _ = evaluar(datos, args.corte)
    siguiente = predecir_siguiente(datos)
    rf, base = reporte['random_forest']['mae_c'], reporte['persistencia']['mae_c']
    return {'localidad': nombre, 'dias_entrenamiento': reporte['entrenamiento'][2], 'dias_prueba': reporte['prueba'][2],
            'mae_persistencia_c': round(base, 2), 'mae_random_forest_c': round(rf, 2),
            'mejora_pct': round(100 * (base - rf) / base, 1),
            'siguiente_dia': siguiente['fecha'], 'tmax_prevista_c': round(siguiente['temperatura_maxima_c'], 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inicio', default='2015-01-01')
    parser.add_argument('--fin', default='2025-12-31')
    parser.add_argument('--corte', default='2024-01-01')
    parser.add_argument('--usar-archivos', action='store_true', help='reutiliza los CSV ya descargados')
    parser.add_argument('--analisis-ia', type=Path, help='Política JSON; activa una llamada real a una API')
    args = parser.parse_args()
    filas = []
    for nombre, (lat, lon) in LOCALIDADES.items():
        try:
            filas.append(procesar(nombre, lat, lon, args))
            print(f"{nombre:18} MAE RF {filas[-1]['mae_random_forest_c']:.2f} °C | persistencia {filas[-1]['mae_persistencia_c']:.2f} °C | "
                  f"{filas[-1]['siguiente_dia']}: {filas[-1]['tmax_prevista_c']} °C")
        except Exception as exc:  # una localidad con error no tira abajo a las demás
            print(f'{nombre:18} ERROR {type(exc).__name__}: {exc}')
    if not filas:
        raise SystemExit('No se pudo procesar ninguna localidad')
    tabla = pd.DataFrame(filas)
    Path('resultados').mkdir(exist_ok=True)
    tabla.to_csv('resultados/cordoba_localidades.csv', index=False)
    print(f"\nMAE medio: random forest {tabla.mae_random_forest_c.mean():.2f} °C vs persistencia {tabla.mae_persistencia_c.mean():.2f} °C")
    if args.analisis_ia:
        from selector_ia import interpretar
        reporte = {'alcance': 'Temperatura máxima, varias localidades de la provincia de Córdoba',
                   'localidades': filas}
        resultado = asyncio.run(interpretar(reporte, args.analisis_ia))
        Path('resultados/interpretacion_cordoba.json').write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps(resultado, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
