# Pre-entrega 1 · Cliente de LLM asíncrono (OpenAI y Anthropic)

Un mismo programa le hace la pregunta "¿Qué es la entropía?" a OpenAI o a Anthropic, en modo normal y en streaming. Se cambia de proveedor editando una variable del `.env`, sin tocar el código.

## Cómo correrlo

Requiere **Python 3.12 o superior**.

```bash
cd pre-entrega-1
python3 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # y completá tu API key
python main.py
```

> En macOS, si `pip` intenta compilar `cryptography` y falla: `pip install --only-binary cryptography -r requirements.txt`.

Salida esperada: primero la respuesta completa con el conteo de tokens y luego la misma pregunta mostrada fragmento a fragmento.

## Variables de entorno (`.env`)

| Variable | Para qué sirve | Por defecto |
|---|---|---|
| `LLM_PROVIDER` | Proveedor activo: `openai` o `anthropic` | `anthropic` |
| `ANTHROPIC_API_KEY` | Key de Anthropic (necesaria si el proveedor es `anthropic`) | — |
| `ANTHROPIC_MODEL` | Modelo de Anthropic | `claude-haiku-5-5` |
| `OPENAI_API_KEY` | Key de OpenAI (necesaria si el proveedor es `openai`) | — |
| `OPENAI_MODEL` | Modelo de OpenAI | `gpt-6-luna` (sin probar: no se pudo verificar con una cuenta de OpenAI) |

El `.env` está en `.gitignore`: nunca se sube. Solo se versiona `.env.example`. Las keys se guardan como `SecretStr`, así que no se imprimen por accidente.

## Estructura

| Archivo | Rol |
|---|---|
| `schemas.py` | Modelos Pydantic: `ChatMessage`, `GenerationParams` (`temperature` entre 0 y 2, `max_tokens` entre 1 y 8192) y `ModelResponse` |
| `config.py` | Lee el `.env` (`pydantic-settings`) |
| `base.py` | Contrato `BaseLLMClient` con `generate()` y `stream()` |
| `cliente_openai.py` | `AsyncOpenAI` |
| `cliente_anthropic.py` | `AsyncAnthropic` |
| `fabrica.py` | `crear_cliente()` elige el cliente según `LLM_PROVIDER`; `generar_con_reintentos()` y `stream_con_reintentos()` agregan reintentos |
| `main.py` | Punto de entrada: modo normal y streaming |
| `tests/` | 10 tests con clientes simulados (no usan la red ni cuestan nada) |

```
main.py ──► fabrica.crear_cliente() ──► LLM_PROVIDER (config.py)
                    ├──► OpenAIClient    ┐
                    └──► AnthropicClient ┴─ cumplen BaseLLMClient (base.py)
```

## Streaming

`stream()` es un generador asíncrono (`async def` con `yield`). Se consume con `async for`:

```python
async for fragmento in stream_con_reintentos(cliente, mensajes, params):
    print(fragmento, end="", flush=True)
```

## Errores controlados

El programa nunca muestra un traceback por problemas del proveedor:

- **Errores temporales** (rate limit 429, red, errores 5xx/sobrecarga, timeout de 30 s): reintenta hasta 3 veces con backoff exponencial y jitter.
- **Errores permanentes** (por ejemplo una API key inválida, 401): no reintenta, muestra el mensaje y termina con código 1.
- **Configuración incompleta** (falta la key, proveedor desconocido, parámetros fuera de rango): mensaje claro y código 2.
- **Streaming**: solo reintenta si falla antes del primer fragmento; después de emitir texto, reintentar lo duplicaría.

Ejemplo con una key inválida:

```
--- Modo normal ---

❌ Error del proveedor: AuthenticationError: Error code: 401 - {... 'invalid x-api-key'}
```

## Nota sobre `temperature` y Anthropic

Los modelos actuales de Anthropic rechazan `temperature`, `top_p` y `top_k` con un error 400. Por eso `AnthropicClient` no la envía. El esquema igual la valida entre 0 y 2 y OpenAI sí la usa.

## Tests

```bash
python -m pytest -q
```
