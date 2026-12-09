# Evaluación inicial: Río Segundo

Datos: Open-Meteo ERA5 Seamless, 2015-01-01 a 2025-12-31, coordenadas solicitadas -31.65, -63.91. Son datos de reanálisis, no necesariamente mediciones directas.

Entrenamiento: 2015-01-08 a 2023-12-31 (3.280 filas). Prueba: 2024-01-01 a 2025-12-31 (731 filas). Se predice la temperatura máxima de cada día usando exclusivamente datos anteriores. Durante la prueba se utilizan históricos de días anteriores a cada fecha.

| Modelo | MAE °C | RMSE °C |
|---|---:|---:|
| Persistencia | 2,686 | 3,575 |
| Random Forest | 2,440 | 3,175 |

Entrenado de nuevo hasta el 2025-12-31, el bosque predice 34,42 °C para el 2026-01-01. Es una predicción retrospectiva y no fue contrastada aquí con el valor de esa fecha. No es un pronóstico actual.

Las métricas y predicciones de prueba están en `metricas.json` y `predicciones.csv` en esta carpeta, generados por `python predictor.py --usar-archivo`. La ejecución no llama a proveedores de IA.
