# Diseño: ejercicio de embeddings (opcional)

## Para qué
Comprobar si un modelo de embeddings distingue el **significado** de la simple **coincidencia de palabras**.
Entregable: un PDF con el análisis de las oraciones, el código de similitud coseno y el diagrama de flujo.

No entra: bases de datos vectoriales, chunking, entrenar modelos ni cambios en las entregas anteriores.

## Enfoques considerados
| Opción | A favor | En contra |
|---|---|---|
| Modelo local (`sentence-transformers`) | Gratis, sin clave | Instala PyTorch, pesado |
| **Voyage AI (elegida)** | La recomienda Anthropic, instalación liviana | Necesita cuenta y clave |
| OpenAI | Es la del ejemplo teórico | No hay crédito |

## Carpeta `ejercicio-embeddings/`
| Archivo | Qué hace |
|---|---|
| `similitud.py` | Pide los vectores a Voyage (`voyage-4`), calcula la similitud coseno con scikit-learn y ordena las oraciones |
| `generar_pdf.py` | Arma `informe.pdf` con el análisis, el código y el diagrama (librería `reportlab`) |
| `test_similitud.py` | Prueba con vectores inventados: no llama a la API |
| `.env.example` | Muestra la variable `VOYAGE_API_KEY` |
| `requirements.txt`, `README.md` | Cómo instalar y correr |

## Flujo
consulta → embedding de la consulta → similitud coseno contra los 7 embeddings → ordenar → oración más parecida

## Oraciones (concepto: despliegue de microservicios)
Consulta: **"¿Cómo publico en producción una aplicación dividida en servicios independientes?"**

Mismo concepto, otras palabras:
1. Cada módulo del sistema se empaqueta en su propio contenedor y se libera por separado.
2. Kubernetes reemplaza las instancias viejas por las nuevas sin cortar la atención a los usuarios.
3. El pipeline de CI/CD envía a la nube solo la pieza de software que cambió.
4. Partimos el monolito en componentes autónomos que se actualizan cada uno a su ritmo.
5. Lanzamos la versión nueva de la API de pagos a un 5 % del tráfico antes de dársela a todos.

Trampas (comparten palabras, no significado):

6. El servicio de microlimpieza de la oficina es excelente.
7. El despliegue de las tropas dejó sin servicios a la microrregión.

## Qué se analiza
- Puntaje de cada oración contra la consulta, en una tabla ordenada.
- Si alguna trampa supera a una oración correcta. Se informa lo que dé, aunque el modelo falle.

## Restricciones
- Código corto y comentado, según `AGENTS.md`.
- La clave va en `ejercicio-embeddings/.env` (ya ignorado por git), nunca en el chat.
- Sin commits hasta que se pidan.
