# Módulo 2: primera cadena LCEL asíncrona

Este ejercicio continúa la pre-entrega 1: usa la misma pregunta sobre entropía, pero sustituye el cliente SDK propio por un modelo de LangChain. El flujo es `ChatPromptTemplate | modelo | StrOutputParser`; `ainvoke` recibe un diccionario y devuelve texto.

## Preparación

Desde esta carpeta, con Python 3.12 o superior:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Editá `.env`: elegí `anthropic` u `openai`, indicá un modelo disponible en tu cuenta y completá la clave correspondiente. Las variables existentes del entorno tienen prioridad sobre `.env`. No compartas tus claves.

```bash
python main.py
```

El script realiza una llamada real al proveedor y puede generar cargos. Para cambiar la pregunta, editá el diccionario pasado a `ainvoke` en `main.py`.

## Cómo se relaciona con el módulo anterior

- El cliente propio de la pre-entrega utilizaba los SDK directamente. Aquí `ChatAnthropic` o `ChatOpenAI` se encarga de la conexión.
- El prompt define los roles `system` y `human`; la clave `pregunta` debe coincidir con la variable del template.
- `|` conecta cada componente: la salida de uno es la entrada del siguiente.
- `await cadena.ainvoke(...)` conserva el enfoque asíncrono, y `StrOutputParser` extrae el texto de la respuesta.

Esta primera cadena no incorpora los reintentos, streaming ni el selector de la pre-entrega. Son temas para explorar por separado una vez entendido el flujo básico.
