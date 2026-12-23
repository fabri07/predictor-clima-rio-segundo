# Cliente LLM asíncrono unificado y predictor climático

> **Entrega de la Pre-entrega 1:** está en la carpeta [`pre-entrega-1/`](pre-entrega-1/) (OpenAI y Anthropic, normal y streaming). Las instrucciones para correrla están en [`pre-entrega-1/README.md`](pre-entrega-1/README.md). El resto del repositorio contiene trabajos previos del curso y el predictor climático.

> **Entrega de la Pre-entrega 2:** está en la carpeta [`pre-entrega-2/`](pre-entrega-2/) (pipeline de extracción validado con LCEL). Instrucciones y ejemplo de salida en [`pre-entrega-2/README.md`](pre-entrega-2/README.md).

## Cliente LLM asíncrono unificado (Pre-entrega 1)

Interfaz común y no bloqueante (`async`/`await`) para OpenAI, Anthropic (y Gemini como extra), con respuesta completa y streaming.

| Archivo | Contenido |
|---|---|
| `schemas.py` | Modelos Pydantic: `ChatMessage` (role, content), `ModelResponse`, `ChatRequest` (temperatura 0–2, `max_tokens` 1–8192, proveedor, modelo) y `RetryPolicy` |
| `ejercicios/llm_factory.py` | `BaseLLMClient` con `generate()` (respuesta completa) y `stream()` (generador asíncrono de fragmentos); `OpenAIClient`, `AnthropicClient`, `GeminiClient` sobre `AsyncOpenAI`/`AsyncAnthropic`; `LLMFactory` |
| `ejercicios/llm_manager.py` | `AsyncLLMManager`: elige el proveedor según la configuración, reintenta con backoff ante 429/errores de red/timeouts, respaldo opcional en otro proveedor y límite de concurrencia |
| `main.py` | Script de validación: pregunta "¿Qué es la entropía?" en modo normal y en streaming |

### Requisitos y ejecución

Python 3.12 o superior.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # en algunos Mac: pip install --only-binary cryptography -r requirements.txt
cp .env.example .env                # completá la clave del proveedor que uses
python main.py
```

### Variables de entorno (`.env`)

| Variable | Uso |
|---|---|
| `OPENAI_API_KEY` | Clave de OpenAI (solo si usás OpenAI) |
| `ANTHROPIC_API_KEY` | Clave de Anthropic (solo si usás Anthropic) |
| `GEMINI_API_KEY` | Clave de Gemini (opcional) |
| `LLM_PROVIDER` | Proveedor por defecto: `openai`, `anthropic` o `gemini` |
| `LLM_MODEL` | Identificador de un modelo disponible en tu cuenta |

Los valores del entorno tienen prioridad sobre `.env`, que está excluido de Git. También se pueden pasar `--provider`, `--model`, `--prompt` y `--temperature` a `main.py`. Hace llamadas reales a la API y puede tener costo.

### Errores controlados

Ante rate limit (429), errores 5xx, caídas de red o timeouts se reintenta con backoff exponencial y jitter; si todo falla se lanza `LLMUnavailableError` con las causas, que `main.py` captura sin romper el programa (código de salida 1). Errores permanentes (clave inválida, 400) no se reintentan. Si un stream se corta tras emitir tokens, se lanza `StreamInterrumpido` en vez de reintentar, para no duplicar texto.

### Tests

`python -m pytest tests -v` ejecuta las pruebas con clientes simulados, sin red ni claves.


---

## Predictor climático de Río Segundo

Prototipo educativo que descarga datos diarios
 de Open-Meteo para coordenadas aproximadas de Río Segundo, Córdoba (-31,65; -63,91), y estima la temperatura máxima del día siguiente. No sustituye un pronóstico meteorológico oficial ni sirve para alertas.

### Ejecución del predictor

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predictor.py
```

La descarga predeterminada cubre 2015–2025; se puede cambiar con `--inicio`, `--fin` y `--corte` (AAAA-MM-DD). Para reutilizar un CSV ya descargado: `python predictor.py --usar-archivo`. El archivo debe contener `fecha`, `temperature_2m_max`, `temperature_2m_min` y `precipitation_sum`, una fila por día. Los datos se guardan en `datos/historico.csv` y los resultados en `resultados/`.

## Método y límites

Cada fila predice la máxima del día indicado con temperatura máxima, mínima y precipitación de 1, 2, 3 y 7 días antes, medias de los 7 días previos y estacionalidad. Las fechas ausentes se mantienen como huecos y no se imputan. El corte por defecto entrena hasta 2023 y evalúa 2024–2025; durante la prueba se usan los históricos previos a cada fecha, como en una predicción diaria actualizada. Se compara una línea base de persistencia (la máxima de ayer) con Random Forest, una opción habitual para datos tabulares; no se afirma que sea el modelo más usado en meteorología. Se informa MAE y RMSE en °C. La evaluación es retrospectiva y no mide un pronóstico operativo en tiempo real.

Open-Meteo utiliza aquí ERA5 Seamless, un producto de reanálisis que combina observaciones y modelos: no son necesariamente mediciones directas de una estación local. La precipitación incluye lluvia y nieve. Consulte la [documentación de históricos](https://open-meteo.com/en/docs/historical-weather-api). Los datos recientes pueden publicarse con demora, y el uso del servicio está sujeto a sus condiciones.

## Ejercicio: orquestador concurrente de modelos

`ejercicios/ejercicio_asyncio.py` simula tres fuentes (`gpt_4_call`, `claude_3_call`, `local_llama_call`) con `asyncio.sleep`, sin `time.sleep`. Dispara 10 consultas a la vez, un `asyncio.Semaphore(2)` deja activas solo 2 y un `asyncio.timeout(2.0)` global cancela las pendientes y captura `TimeoutError` sin detener el programa. Los resultados de las tareas terminadas antes del plazo se conservan.

```bash
python -m ejercicios.ejercicio_asyncio              # asyncio.gather(return_exceptions=True)
python -m ejercicios.ejercicio_asyncio --taskgroup  # asyncio.TaskGroup (Python 3.11+)
```

Salida típica (los timestamps son de `perf_counter` y varían; observá que las dos primeras consultas inician en el mismo instante y que nunca hay más de 2 activas):

```text
655255.00 | inicia claude_3_call / consulta 1
655255.00 | inicia gpt_4_call / consulta 2
655255.30 | termina claude_3_call / consulta 1
655255.30 | inicia claude_3_call / consulta 3
...
Tiempo total agotado: se cancelaron las consultas pendientes.
Terminadas: 6 | con error: 0 | canceladas: 4
Tiempo total: 2.00 segundos
```

Diferencia entre ambos: con `gather(return_exceptions=True)` el error de una consulta no afecta a las demás; con `TaskGroup` un error cancela todo el grupo y se propaga como `ExceptionGroup`. En ambos, el timeout cancela las tareas pendientes. `local_llama_call` (2.5 s) nunca llega a terminar dentro del plazo de 2 s. `tests/test_asyncio.py` verifica el límite del semáforo, el timeout, el caso de todas las llamadas lentas y la diferencia de errores entre `gather` y `TaskGroup`.

## Ejercicio: fábrica de clientes LLM

`ejercicios/llm_factory.py` implementa una interfaz asíncrona común para OpenAI, Anthropic y Gemini. El Factory valida únicamente la clave del proveedor elegido; `SecretStr` oculta las claves al imprimir la configuración. Completá el archivo local `.env` a partir de `.env.example` con tus claves; `.env` está excluido de Git. Los valores del entorno tienen prioridad sobre el archivo. El archivo no está cifrado, así que protegé tu equipo y no lo compartas. Elegí un identificador de modelo disponible en tu cuenta:

```bash
python -m ejercicios.llm_factory --provider openai --model TU_MODELO --prompt 'Hola'
python -m ejercicios.llm_factory --provider anthropic --model TU_MODELO --prompt 'Hola'
python -m ejercicios.llm_factory --provider gemini --model TU_MODELO --prompt 'Hola'
```

Las llamadas reales usan las API de los proveedores y pueden tener costo. Para verificar la fábrica y el flujo asíncrono sin claves ni red, ejecutá `python -m pytest tests -v`; las pruebas sustituyen los SDK por simulaciones. Las claves de prueba ficticias no permiten comprobar autenticación ni respuestas reales.

## Predictor con selección automática de IA

`python predictor.py --usar-archivo` calcula métricas y la máxima del día siguiente al último dato disponible, sin llamar a ninguna API. La fecha puede ser histórica y ERA5 puede tener demora: no presenta ese resultado como pronóstico actual. Para una interpretación automática opcional, copiá `politica_ia.example.json` a `politica_ia.json`, revisá los modelos y tarifas y definí puntuaciones de calidad basadas en pruebas de explicaciones climáticas. La calidad está inicialmente en null y se excluye de la selección hasta contar con una evaluación. Luego ejecutá `python predictor.py --usar-archivo --analisis-ia politica_ia.json`. Esto realiza una llamada real y puede generar cargos.

El selector descarta proveedores sin clave, modelos por debajo de la calidad mínima o por encima del presupuesto estimado y elige el menor costo estimado, con calidad como desempate. Las tarifas de texto estándar se verificaron el 9 de diciembre de 2026 en las fuentes enlazadas; pueden cambiar y no incluyen impuestos ni otros servicios. Las puntuaciones de calidad aún no están verificadas. La estimación usa bytes/3 y una salida estimada; no es un conteo exacto de tokens ni un límite de facturación, y no garantiza el mejor resultado. Revisá precios, límites y créditos en cada proveedor. Si la llamada falla, se conserva el resultado local y no se prueba otro proveedor automáticamente. No se ejecutan solicitudes pagas durante las pruebas.
