# Predictor climático de Río Segundo

Prototipo educativo que descarga datos diarios de Open-Meteo para coordenadas aproximadas de Río Segundo, Córdoba (-31,65; -63,91), y estima la temperatura máxima del día siguiente. No sustituye un pronóstico meteorológico oficial ni sirve para alertas.

## Ejecución

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predictor.py
```

La descarga predeterminada cubre 2015–2025; se puede cambiar con `--inicio`, `--fin` y `--corte` (AAAA-MM-DD). Para reutilizar un CSV ya descargado: `python predictor.py --usar-archivo`. El archivo debe contener `fecha`, `temperature_2m_max`, `temperature_2m_min` y `precipitation_sum`, una fila por día. Los datos se guardan en `datos/historico.csv` y los resultados en `resultados/`.

## Método y límites

Cada fila predice la máxima del día indicado con temperatura máxima, mínima y precipitación de 1, 2, 3 y 7 días antes, medias de los 7 días previos y estacionalidad. Las fechas ausentes se mantienen como huecos y no se imputan. El corte por defecto entrena hasta 2023 y evalúa 2024–2025; durante la prueba se usan los históricos previos a cada fecha, como en una predicción diaria actualizada. Se compara una línea base de persistencia (la máxima de ayer) con Random Forest, una opción habitual para datos tabulares; no se afirma que sea el modelo más usado en meteorología. Se informa MAE y RMSE en °C. La evaluación es retrospectiva y no mide un pronóstico operativo en tiempo real.

Open-Meteo utiliza aquí ERA5 Seamless, un producto de reanálisis que combina observaciones y modelos: no son necesariamente mediciones directas de una estación local. La precipitación incluye lluvia y nieve. Consulte la [documentación de históricos](https://open-meteo.com/en/docs/historical-weather-api). Los datos recientes pueden publicarse con demora, y el uso del servicio está sujeto a sus condiciones.

## Ejercicio: fábrica de clientes LLM

`ejercicios/llm_factory.py` implementa una interfaz asíncrona común para OpenAI, Anthropic y Gemini. El Factory valida únicamente la clave del proveedor elegido; `SecretStr` oculta las claves al imprimir la configuración. Completá el archivo local `.env` a partir de `.env.example` con tus claves; `.env` está excluido de Git. Los valores del entorno tienen prioridad sobre el archivo. El archivo no está cifrado, así que protegé tu equipo y no lo compartas. Elegí un identificador de modelo disponible en tu cuenta:

```bash
python -m ejercicios.llm_factory --provider openai --model TU_MODELO --prompt 'Hola'
python -m ejercicios.llm_factory --provider anthropic --model TU_MODELO --prompt 'Hola'
python -m ejercicios.llm_factory --provider gemini --model TU_MODELO --prompt 'Hola'
```

Las llamadas reales usan las API de los proveedores y pueden tener costo. Para verificar la fábrica y el flujo asíncrono sin claves ni red, ejecutá `python -m unittest discover -s tests -v`; las pruebas sustituyen los SDK por simulaciones. Las claves de prueba ficticias no permiten comprobar autenticación ni respuestas reales.

## Predictor con selección automática de IA

`python predictor.py --usar-archivo` calcula métricas y la máxima del día siguiente al último dato disponible, sin llamar a ninguna API. La fecha puede ser histórica y ERA5 puede tener demora: no presenta ese resultado como pronóstico actual. Para una interpretación automática opcional, copiá `politica_ia.example.json` a `politica_ia.json`, revisá los modelos y tarifas y definí puntuaciones de calidad basadas en pruebas de explicaciones climáticas. La calidad está inicialmente en null y se excluye de la selección hasta contar con una evaluación. Luego ejecutá `python predictor.py --usar-archivo --analisis-ia politica_ia.json`. Esto realiza una llamada real y puede generar cargos.

El selector descarta proveedores sin clave, modelos por debajo de la calidad mínima o por encima del presupuesto estimado y elige el menor costo estimado, con calidad como desempate. Las tarifas de texto estándar se verificaron el 9 de diciembre de 2026 en las fuentes enlazadas; pueden cambiar y no incluyen impuestos ni otros servicios. Las puntuaciones de calidad aún no están verificadas. La estimación usa bytes/3 y una salida estimada; no es un conteo exacto de tokens ni un límite de facturación, y no garantiza el mejor resultado. Revisá precios, límites y créditos en cada proveedor. Si la llamada falla, se conserva el resultado local y no se prueba otro proveedor automáticamente. No se ejecutan solicitudes pagas durante las pruebas.
