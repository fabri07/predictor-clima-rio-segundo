# Ejercicio de embeddings: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Comparar 7 oraciones contra una consulta con embeddings de Voyage y entregar `informe.pdf`.

**Architecture:** Un script pide los vectores, scikit-learn calcula la similitud coseno y el resultado se guarda en `resultados.json`. El PDF se arma desde ese archivo, sin volver a llamar a la API.

**Tech Stack:** Python 3.12, voyageai (`>=0.3.7`), scikit-learn, pydantic-settings, reportlab, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-ejercicio-embeddings-design.md`

## Global Constraints
- Todo va en `ejercicio-embeddings/`; no se tocan otras entregas.
- Modelo `voyage-4`; la clave sale de `ejercicio-embeddings/.env` (`VOYAGE_API_KEY`).
- Código según `AGENTS.md`: funciones de menos de 30 líneas, nombres en español, comentarios.
- Los tests usan un cliente simulado: nunca llaman a la API.
- Sin `git commit` ni `git push` hasta que se pidan: al final de cada etapa se sugiere el mensaje.
- Los comandos se corren desde `ejercicio-embeddings/` con su `.venv`.

## Review Focus
- Falta la clave: mensaje que diga dónde ponerla, sin traza de Python (etapa 1).
- La API falla o limita pedidos: mensaje claro y `resultados.json` anterior intacto (etapa 1).
- Se genera el PDF sin `resultados.json`: avisar que primero se corre `similitud.py` (etapa 3).
- Una trampa queda por encima de una oración correcta: el informe lo dice (etapa 3).
- Líneas de código largas: en el PDF se parten, no se cortan (etapa 3, revisión visual).

---

### Task 1: Similitud y búsqueda (sin gastar API)

**Files** (en `ejercicio-embeddings/`):
- Create: `requirements.txt`, `.env.example`, `pytest.ini`, `config.py`, `oraciones.py`, `similitud.py`
- Test: `tests/test_similitud.py`

**Interfaces** (Produces):
- `config.settings`: `voyage_api_key: SecretStr | None = None`, `voyage_model: str = "voyage-4"`
- `oraciones.CONSULTA: str`; `oraciones.ORACIONES: list[tuple[str, bool]]` (texto, es_trampa), copiadas del diseño
- `similitud.Resultado(BaseModel)`: `texto: str`, `puntaje: float`, `es_trampa: bool`
- `similitud.ordenar(vector_consulta: list[float], vectores: list[list[float]]) -> list[Resultado]`: de mayor a menor
- `async similitud.buscar(cliente) -> list[Resultado]`: la consulta con `input_type="query"`, las oraciones con `"document"`
- `async similitud.main()`: crea `voyageai.AsyncClient`, imprime la tabla y guarda `resultados.json`

- [ ] **Step 1:** Crear `.venv` e instalar `requirements.txt`.
- [ ] **Step 2: Tests que fallan**
  - `test_ordenar`: con consulta `[1, 0]` y vectores que incluyen `[1, 0]`, `[0, 1]`, el primero da `puntaje == pytest.approx(1.0)`, el ortogonal `0.0`, y salen de mayor a menor.
  - `test_buscar_usa_query_y_document`: cliente simulado; recibe `["query", "document"]` y devuelve 7 resultados, 2 con `es_trampa`.
  - `test_sin_clave`: sin clave, `main()` imprime un texto con `.env` y no llama a nada.
  - `test_error_de_api_no_pisa_resultados`: el cliente lanza `voyageai.error.VoyageError`; `resultados.json` previo queda igual.
- [ ] **Step 3:** `python -m pytest -v` → FAIL (no existe `similitud`).
- [ ] **Step 4:** Implementar, con `sklearn.metrics.pairwise.cosine_similarity`.
- [ ] **Step 5:** `python -m pytest -v` → 4 PASS.
- [ ] **Step 6:** Sugerir commit: `Agregar ejercicio de embeddings: similitud coseno con Voyage`.

### Task 2: Llamada real

**Files:** Create: `resultados.json` (lo escribe el script)

- [ ] **Step 1:** Pedir aprobación (llamada real a la API).
- [ ] **Step 2:** `python similitud.py` → tabla de 7 filas y `resultados.json`.
- [ ] **Step 3:** Mostrar los puntajes tal como salgan, sin ajustar oraciones para que el modelo quede mejor.

### Task 3: PDF y README

**Files:**
- Create: `generar_pdf.py`, `README.md`, `informe.pdf` (lo escribe el script)
- Test: `tests/test_pdf.py`

**Interfaces:**
- Consumes: `resultados.json`, `similitud.Resultado`, `oraciones.CONSULTA`
- Produces: `trampas_que_superan(resultados: list[Resultado]) -> list[str]`; `crear_pdf(resultados: list[Resultado], ruta: Path) -> None`; `main()`

- [ ] **Step 1: Tests que fallan**
  - `test_trampas_que_superan`: una trampa con 0.6 y una correcta con 0.5 → devuelve esa trampa; si todas quedan abajo → `[]`.
  - `test_crear_pdf`: el archivo creado empieza con `b"%PDF"`.
  - `test_sin_resultados`: sin `resultados.json`, `main()` imprime un texto con `similitud.py`.
- [ ] **Step 2:** `python -m pytest -v` → FAIL.
- [ ] **Step 3:** Implementar. El PDF lleva: tabla de puntajes, análisis (correctas contra trampas, según los números medidos), código de `similitud.py` leído del archivo, y diagrama de flujo dibujado con `reportlab.graphics` (consulta → embedding → similitud coseno → ordenar → documento más parecido, con los documentos embebidos como entrada).
- [ ] **Step 4:** `python -m pytest -v` → 7 PASS.
- [ ] **Step 5:** `python generar_pdf.py` y revisar visualmente cada página de `informe.pdf`.
- [ ] **Step 6:** Sugerir commit: `Agregar informe PDF del ejercicio de embeddings`.
