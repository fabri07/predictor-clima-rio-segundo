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

## Simulación de múltiples IA

El programa simula consultas concurrentes a Codex, Claude Code y Gemini con `asyncio` y un semáforo. Las respuestas están marcadas como simuladas; no se conecta a estos servicios ni se mezclan sus respuestas con el modelo climático. No hacen falta claves para la simulación ni para esta descarga pública. Para integración real se necesitan credenciales y definir proveedor, modelos, costos y política de uso; los nombres de herramientas de programación no identifican por sí mismos una API o modelo concreto.

## Ejercicio: fábrica de clientes LLM

`ejercicios/llm_factory.py` implementa una interfaz asíncrona común para OpenAI y Anthropic. El Factory valida únicamente la clave del proveedor elegido; `SecretStr` oculta las claves al imprimir la configuración. Configurá la clave en el entorno, sin guardarla en el repositorio, y elegí un identificador de modelo disponible en tu cuenta:

```bash
export OPENAI_API_KEY='tu-clave'
python -m ejercicios.llm_factory --provider openai --model TU_MODELO --prompt 'Hola'
# Para Anthropic: export ANTHROPIC_API_KEY='tu-clave'
python -m ejercicios.llm_factory --provider anthropic --model TU_MODELO --prompt 'Hola'
```

Las llamadas reales usan las API de los proveedores y pueden tener costo. Para verificar la fábrica y el flujo asíncrono sin claves ni red, ejecutá `python -m unittest discover -s tests -v`; las pruebas sustituyen los SDK por simulaciones. Las claves de prueba ficticias no permiten comprobar autenticación ni respuestas reales.
