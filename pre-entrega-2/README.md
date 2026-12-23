# Pre-entrega 2: pipeline de extracción de entidades técnicas

Recibe un párrafo (una descripción de arquitectura o un log de error) y devuelve un objeto validado con Pydantic.

| Archivo | Contenido |
|---|---|
| `schemas.py` | `AnalisisTecnico` y el enum `NivelCriticidad` |
| `chain.py` | `ChatPromptTemplate`, cadena LCEL con `.with_structured_output()`, validación, `.with_retry()` y `process_text()` |
| `config.py` | Configuración desde `.env`, igual que en la pre-entrega 1 |
| `main.py` | Script de prueba asíncrono con un log de error y un texto ambiguo |
| `tests/` | Pruebas con un modelo simulado, sin red ni claves |

## Instrucciones

Desde esta carpeta, con Python 3.12 o superior:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # completá la clave de tu proveedor
python main.py          # llamadas reales: pueden tener costo
python main.py "Tu propio texto"
python -m pytest        # sin costo
```

Probado con Anthropic (`claude-haiku-5-5`). OpenAI está implementado, pero no se probó con llamadas reales.

## Ejemplo de salida

Entrada:

> 2026-12-23 03:14:07 ERROR api-gateway: el servicio FastAPI devuelve 503. El pool de conexiones a PostgreSQL está agotado (100/100) y la caché en Redis expira bajo carga. Usuarios sin poder iniciar sesión.

Salida real (el texto del resumen varía entre ejecuciones):

```json
{
  "tecnologias": ["FastAPI", "PostgreSQL", "Redis"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "El servicio api-gateway (FastAPI) responde 503 porque el pool de conexiones a PostgreSQL está agotado (100/100) y la caché en Redis expira bajo carga, impidiendo el inicio de sesión de los usuarios. La caída del servicio justifica criticidad alta."
}
```

## La cadena

```python
PROMPT | modelo.with_structured_output(AnalisisTecnico, include_raw=True) | validar
```

`include_raw=True` conserva la respuesta original. Así la validación mira primero el motivo de corte (`stop_reason` en Anthropic, `finish_reason` en OpenAI) y después el objeto.

## Reintentos

Toda la cadena está envuelta en `.with_retry()`, con hasta 3 intentos y espera exponencial. Se reintenta ante JSON mal formado, objeto incompleto, datos que no cumplen el esquema o respuesta cortada. Los errores de red y 429/5xx los reintenta el SDK del proveedor; una clave inválida no se reintenta.

Si los 3 intentos fallan, `process_text()` lanza el último error.

## Prueba de estrés

- **Texto ambiguo** (`"El sistema anda medio raro desde ayer..."`): no nombra tecnologías. En la primera prueba real el modelo rellenó la lista con `"<UNKNOWN>"` y el esquema lo aceptaba; ahora se rechazan esos rellenos. El modelo devuelve la lista vacía, falla la validación en los 3 intentos y el script informa que no hay resultado válido, sin inventar datos.
- **Respuesta cortada** (`LLM_MAX_TOKENS=40 python main.py "..."`): se detecta el motivo `max_tokens` y se rechaza. Reintentar con el mismo límite no lo resuelve: hay que subirlo.
- **Recuperación al segundo intento:** se comprueba en los tests con el modelo simulado; no se dio en las llamadas reales.
