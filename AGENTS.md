# Reglas del proyecto (para el agente de IA)

Repositorio de un curso de ingeniería de IA. Quien lo entrega está aprendiendo y tiene que poder explicar cada línea, así que el código debe ser **simple, corto y fácil de leer**.

## Cómo trabajar

1. Se trabaja con las skills de **superpowers**: `brainstorming` (diseño) → `writing-plans` (plan por etapas) → `executing-plans` (implementación), con `test-driven-development` para el código.
2. **Una etapa por vez:** al terminar cada una, mostrar cómo se verificó y esperar la aprobación antes de seguir.
3. **No hacer `git commit` ni `git push` sin que se pida.** Al terminar una etapa, sugerir el mensaje del commit.
4. Si algo de la consigna no está claro, **preguntar** en vez de inventar.
5. Cada pre-entrega va en su carpeta (`pre-entrega-N/`), con su `README.md` y su `requirements.txt`.

## Cómo escribir el código

- Python 3.12+, `async`/`await`, Pydantic para validar datos, LangChain con LCEL (`prompt | modelo | parser`).
- **Lo más simple que funcione.** Sin clases, patrones ni dependencias que la consigna no pida.
- Funciones cortas (menos de 30 líneas), con nombres claros en español.
- Si una línea hace muchas cosas, partirla en varias.
- Las API keys nunca van en el código: se leen del `.env` con `config.py`.

## Cómo comentar

Leyendo solo los comentarios se tiene que entender qué hace cada parte del archivo.

- Arriba de cada archivo, un docstring corto: qué contiene y en qué parte del flujo está.
- Cada función lleva un docstring de una línea: qué recibe y qué devuelve.
- Arriba de cada bloque (prompt, constante, `if` importante, `try/except`), un comentario corto que diga **para qué** está.
- Si un import o una línea no se entienden solos, un comentario al lado.
- Español simple. Si se usa un término técnico, explicarlo ahí mismo. Cuando ayude, comparar con JavaScript/TypeScript (Pydantic ≈ Zod, `{texto}` ≈ `${texto}`).
- Numerar los bloques cuando siguen un orden (`# 1) PROMPT`, `# 2) MODELO`...).
- Comentarios de una o dos líneas, sin repetir lo que el código ya dice.

## Tests

- Usan modelos simulados: nunca llaman a una API ni gastan crédito.
- Se corren con `python -m pytest -v` desde la carpeta de la entrega.
- Una llamada real (paga) se hace solo si se aprobó.
