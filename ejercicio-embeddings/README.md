# Ejercicio: embeddings y similitud coseno

Compara 7 oraciones contra una consulta con embeddings de Voyage AI (`voyage-4`)
y genera `informe.pdf` (análisis, código y diagrama de flujo).

## Cómo correrlo (desde esta carpeta)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # solo si no tenés .env; poné tu VOYAGE_API_KEY

.venv/bin/python similitud.py    # llama a la API y guarda resultados.json
.venv/bin/python generar_pdf.py  # arma informe.pdf sin llamar a la API
.venv/bin/python -m pytest -v    # tests con cliente simulado
```
