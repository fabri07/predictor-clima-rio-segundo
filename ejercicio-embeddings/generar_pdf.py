"""Arma informe.pdf desde resultados.json y polisemia.json (no llama a la API).

Secciones: ranking, análisis, coseno vs. euclídea, polisemia, código y diagrama.
"""

import inspect  # permite leer el código fuente de una función
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    KeepTogether,  # evita que un título quede en una página y su contenido en otra
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

import similitud
from diagrama import diagrama
from oraciones import CONSULTA
from polisemia import RUTA_POLISEMIA, Comparacion
from similitud import RUTA_RESULTADOS, Resultado

RUTA_PDF = Path(__file__).with_name("informe.pdf")
ESTILOS = getSampleStyleSheet()  # tipografías ya definidas por reportlab
ANCHO_CODIGO = 85  # caracteres por línea que entran en la hoja
# Letra de ancho fijo sobre fondo gris para que la sangría se vea clara.
ESTILO_CODIGO = ParagraphStyle(
    "codigo",
    fontName="Courier",
    fontSize=8.5,
    leading=10.5,
    backColor=colors.whitesmoke,
    borderPadding=8,
    leftIndent=8,
    spaceBefore=10,
    spaceAfter=16,
)

# Ejemplo chico de la métrica: vectores de 2 números para poder seguir la cuenta.
CONSULTA_EJEMPLO = [[1, 0]]
DOCUMENTOS_EJEMPLO = [[1, 0], [0, 1], [1, 1]]


def parrafo(texto: str, estilo: str = "BodyText") -> Paragraph:
    """Recibe un texto y el nombre del estilo; devuelve un párrafo."""
    return Paragraph(texto, ESTILOS[estilo])


def tabla(filas: list[list], anchos: list[int]) -> Table:
    """Recibe filas (la primera es el título) y anchos; devuelve una tabla con bordes."""
    estilo = TableStyle(
        [
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
    )
    return Table(filas, colWidths=anchos, style=estilo, spaceBefore=8, spaceAfter=8)


def trampas_que_superan(resultados: list[Resultado]) -> list[str]:
    """Recibe los puntajes; devuelve las trampas que quedaron sobre alguna correcta."""
    peor_correcta = min(r.puntaje for r in resultados if not r.es_trampa)
    return [r.texto for r in resultados if r.es_trampa and r.puntaje > peor_correcta]


def ranking(resultados: list[Resultado]) -> list:
    """Recibe los puntajes; devuelve la primera sección."""
    filas = [["Puntaje", "Tipo", "Oración"]]
    for r in resultados:
        tipo = "Trampa" if r.es_trampa else "Correcta"
        filas.append([f"{r.puntaje:.3f}", tipo, parrafo(r.texto)])
    return [
        parrafo("1. Oraciones y puntajes", "Heading2"),
        parrafo("Concepto elegido: despliegue de microservicios."),
        parrafo(f"Consulta: <i>{CONSULTA}</i>"),
        parrafo("Modelo: voyage-4 (Voyage AI). Métrica: similitud coseno."),
        tabla(filas, [55, 60, 335]),
    ]


def veredicto(resultados: list[Resultado]) -> str:
    """Recibe los puntajes; devuelve la conclusión según lo medido."""
    superan = trampas_que_superan(resultados)
    if not superan:
        return "Ninguna trampa superó a una oración correcta: pesó más el significado."
    correctas = [r.puntaje for r in resultados if not r.es_trampa]
    peor_trampa = max(r.puntaje for r in resultados if r.es_trampa)
    return (
        f"<b>El modelo falló en parte.</b> Trampas por encima de alguna oración correcta: "
        f"{len(superan)}. La trampa más alta sacó {peor_trampa:.3f} y la mejor correcta "
        f"{max(correctas):.3f}."
    )


def analisis(resultados: list[Resultado]) -> list:
    """Recibe los puntajes; devuelve la sección de análisis."""
    textos = [
        veredicto(resultados),
        "<b>Correctas.</b> No dicen «despliegue» ni «microservicios»: hablan de "
        "contenedores, Kubernetes, CI/CD, monolito y tráfico. Responden a la consulta "
        "con otro vocabulario.",
        "<b>Trampa de significado opuesto («Retiramos de producción…»).</b> Comparte con "
        "la consulta «producción», «servicios independientes», «aplicación» y «publicar». "
        "Pero el contexto es el contrario: la consulta quiere <i>poner</i> en producción "
        "una aplicación <i>dividida</i>, y la trampa <i>retira</i> esos servicios y la "
        "vuelve a <i>unir</i> en un bloque. Comparten el tema y difieren en la intención.",
        "<b>Trampa de otro dominio (tropas).</b> Comparte «despliegue», «servicios» y "
        "«micro», pero habla de un hecho militar y de una región: el contexto es otro.",
        "<b>Conclusión.</b> El modelo separa bien temas distintos, pero la similitud mide "
        "cercanía de tema, no si la frase responde la pregunta ni si la contradice. En un "
        "buscador real convendría sumar un segundo paso que reordene los mejores "
        "resultados (un <i>reranker</i>) o que un modelo de lenguaje los lea.",
        "Límite de la prueba: es una sola consulta con pocas oraciones.",
    ]
    return [parrafo("2. Análisis", "Heading2"), *[parrafo(t) for t in textos]]


def coseno_o_euclidea() -> list:
    """Devuelve la sección que compara las dos métricas con un ejemplo calculado."""
    a, pares = [[1, 1]], [("B = (3, 3): misma dirección, más largo", [3, 3]),
                          ("C = (1, 0): otra dirección, largo parecido", [1, 0])]
    filas = [["Vector comparado con A = (1, 1)", "Coseno", "Euclídea"]]
    for nombre, vector in pares:
        coseno = cosine_similarity(a, [vector])[0][0]
        distancia = euclidean_distances(a, [vector])[0][0]
        filas.append([nombre, f"{coseno:.3f}", f"{distancia:.3f}"])
    contenido = [
        parrafo("3. Coseno o distancia euclídea", "Heading2"),
        parrafo(
            "En un embedding, la <b>dirección</b> del vector representa el tema; el largo "
            "no aporta significado. El coseno mira solo la dirección."
        ),
        tabla(filas, [270, 90, 90]),
        parrafo(
            "La euclídea dice que C es el más cercano; el coseno dice que B apunta igual. "
            "Para buscar por significado interesa B. Según la documentación, Voyage "
            "entrega vectores de longitud 1: en ese caso d² = 2 − 2·cos y las dos métricas "
            "dan el mismo orden. El coseno sigue sirviendo si se cambia a un modelo que no "
            "normaliza."
        ),
    ]
    return [KeepTogether(contenido)]


def seccion_polisemia(comparacion: Comparacion) -> list:
    """Recibe la matriz medida; devuelve la sección sobre la palabra "banco"."""
    filas = [["Frase", *[parrafo(s) for s in comparacion.sentidos]]]
    for frase, puntajes in zip(comparacion.frases, comparacion.puntajes):
        filas.append([parrafo(frase), *[f"{p:.3f}" for p in puntajes]])
    contenido = [
        parrafo("4. Polisemia: la palabra «banco»", "Heading2"),
        parrafo(
            "Un modelo estático (Word2Vec) da un solo vector para «banco». Un modelo "
            "contextual genera un vector según las palabras que la rodean."
        ),
        tabla(filas, [190, 130, 130]),
        parrafo(
            "Cada frase puntúa más alto con su propio sentido, aunque las descripciones no "
            "usan la palabra «banco»: «me senté» y «préstamo» cambian el vector. El "
            "embedding medido es el de la frase completa, no el de la palabra suelta."
        ),
    ]
    return [KeepTogether(contenido)]


def codigo_del_informe() -> str:
    """Devuelve las dos funciones centrales, leídas del código que se ejecuta."""
    funciones = [similitud.ordenar, similitud.buscar]
    return "\n\n".join(inspect.getsource(f) for f in funciones)  # deja 2 renglones vacíos


def seccion_codigo(dimensiones: int) -> list:
    """Recibe el largo de los vectores; devuelve la sección de código y matrices."""
    puntajes = cosine_similarity(CONSULTA_EJEMPLO, DOCUMENTOS_EJEMPLO)[0]
    ejemplo = (
        "from sklearn.metrics.pairwise import cosine_similarity\n\n"
        f"consulta = {CONSULTA_EJEMPLO}                    # forma (1, 2)\n"
        f"documentos = {DOCUMENTOS_EJEMPLO}  # forma (3, 2)\n"
        "cosine_similarity(consulta, documentos)  # forma (1, 3)\n"
        f"# resultado: [[{', '.join(f'{p:.3f}' for p in puntajes)}]]"
    )
    return [
        parrafo("5. Similitud coseno con scikit-learn", "Heading2"),
        parrafo(
            "cos = (A · B) / (|A| · |B|). <b>cosine_similarity(X, Y)</b> recibe dos "
            "matrices con una fila por texto y la misma cantidad de columnas: (m × d) y "
            "(n × d). Devuelve una matriz (m × n). Ejemplo mínimo:"
        ),
        Preformatted(ejemplo, ESTILO_CODIGO),
        parrafo(
            f"En este ejercicio d = {dimensiones}: consulta (1 × {dimensiones}), oraciones "
            f"(7 × {dimensiones}), resultado (1 × 7). Código ejecutado:"
        ),
        # Un bloque por función, para que ninguna quede partida entre dos páginas.
        *[
            KeepTogether(Preformatted(bloque, ESTILO_CODIGO))
            for bloque in codigo_del_informe().split("\n\n\n")
        ],
    ]


def seccion_diagrama() -> list:
    """Devuelve la sección del flujo de búsqueda semántica."""
    contenido = [
        parrafo("6. Flujo de la búsqueda semántica", "Heading2"),
        parrafo(
            "La <b>indexación</b> se hace una vez, antes de cualquier pregunta. La "
            "<b>consulta</b> ocurre en tiempo real. Las dos usan el mismo modelo."
        ),
        Spacer(1, 10),
        diagrama(),
        Spacer(1, 10),
        parrafo(
            "El índice vectorial guarda cada vector junto con su texto. En este ejercicio "
            "son 7 vectores en memoria y se comparan todos (búsqueda exacta). Con millones "
            "se usa una base vectorial (ChromaDB, Pinecone, pgvector) con un índice "
            "aproximado, como HNSW, que revisa solo una parte: gana velocidad a cambio de "
            "poder perder algún resultado."
        ),
    ]
    return [KeepTogether(contenido)]


def crear_pdf(resultados: list[Resultado], comparacion: Comparacion, ruta: Path) -> None:
    """Recibe los datos medidos y dónde guardar; escribe el informe."""
    contenido = [
        parrafo("Embeddings: significado contra palabras clave", "Title"),
        *ranking(resultados),
        *analisis(resultados),
        *coseno_o_euclidea(),
        *seccion_polisemia(comparacion),
        *seccion_codigo(comparacion.dimensiones),
        *seccion_diagrama(),
    ]
    SimpleDocTemplate(str(ruta), title="Ejercicio de embeddings").build(contenido)


def main() -> None:
    """Lee los datos guardados y genera el informe."""
    # Los datos los dejan similitud.py y polisemia.py; sin ellos no hay qué informar.
    if not RUTA_RESULTADOS.exists() or not RUTA_POLISEMIA.exists():
        print("Faltan datos: corré primero python similitud.py y python polisemia.py")
        return

    datos = json.loads(RUTA_RESULTADOS.read_text(encoding="utf-8"))
    comparacion = Comparacion.model_validate_json(RUTA_POLISEMIA.read_text(encoding="utf-8"))
    crear_pdf([Resultado(**d) for d in datos], comparacion, RUTA_PDF)
    print(f"Informe creado en {RUTA_PDF}")


if __name__ == "__main__":
    main()
