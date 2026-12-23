# Chat sobre la predicción

`predictor.py → resultado → prompt con ese dato → modelo → explicación`

Al arrancar descarga los datos de Open-Meteo hasta el último día disponible, entrena el predictor y abre un chat. El modelo no calcula el pronóstico: solo explica el resultado. Como la fuente publica con demora, la fecha estimada puede ser pasada.

```bash
cd chat-prediccion
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python chat_prediccion.py
```

Necesita `LLM_MODEL` y `ANTHROPIC_API_KEY` en `.env` de esta carpeta o en `../modulo-2-lcel/.env`. Cada pregunta es una llamada real y puede generar cargos.

Pruebas sin red ni claves: `python -m pytest test_chat_prediccion.py`
