"""Arma informe.pdf a partir de resultados.json (no llama a la API).

Secciones: oraciones y puntajes, análisis, código y diagrama de flujo.
"""

import json
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    KeepTogether,  # evita que un título quede en una página y su dibujo en otra
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from oraciones import CONSULTA
from similitud import RUTA_RESULTADOS, Resultado

RUTA_PDF = Path(__file__).with_name("informe.pdf")
RUTA_CODIGO = Path(__file__).with_name("similitud.py")
ESTILOS = getSampleStyleSheet()  # tipografías ya definidas por reportlab
# Letra chica de ancho fijo para que las líneas de código entren sin partirse.
ESTILO_CODIGO = ParagraphStyle("codigo", fontName="Courier", fontSize=7, leading=8.5)

# Pasos del diagrama de flujo, de arriba hacia abajo.
PASOS = [
    "1. El usuario ingresa una consulta",
    "2. El modelo (voyage-4) convierte la consulta en un vector",
    "3. Similitud coseno contra el vector de cada documento",
    "4. Ordenar los puntajes de mayor a menor",
    "5. Devolver el documento más parecido",
]


def parrafo(texto: str, estilo: str = "BodyText") -> Paragraph:
    """Recibe un texto y el nombre del estilo; devuelve un párrafo."""
    return Paragraph(texto, ESTILOS[estilo])


def trampas_que_superan(resultados: list[Resultado]) -> list[str]:
    """Recibe los puntajes; devuelve las trampas que quedaron sobre alguna correcta."""
    peor_correcta = min(r.puntaje for r in resultados if not r.es_trampa)
    return [r.texto for r in resultados if r.es_trampa and r.puntaje > peor_correcta]


def tabla(resultados: list[Resultado]) -> Table:
    """Recibe los puntajes; devuelve la tabla del ranking."""
    filas = [["Puntaje", "Tipo", "Oración"]]
    for r in resultados:
        tipo = "Trampa" if r.es_trampa else "Correcta"
        filas.append([f"{r.puntaje:.3f}", tipo, parrafo(r.texto)])
    estilo = TableStyle(
        [
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
    )
    return Table(filas, colWidths=[55, 60, 335], style=estilo)


def analisis(resultados: list[Resultado]) -> list[Paragraph]:
    """Recibe los puntajes; devuelve los párrafos del análisis con los números medidos."""
    correctas = [r.puntaje for r in resultados if not r.es_trampa]
    trampas = [r.puntaje for r in resultados if r.es_trampa]
    cuantas = len(trampas_que_superan(resultados))
    veredicto = (
        f"{cuantas} trampa(s) superaron a alguna oración correcta: el modelo se confundió."
        if cuantas
        else "Ninguna trampa superó a una oración correcta: pesó más el significado."
    )
    textos = [
        veredicto,
        f"Las correctas puntuaron entre {min(correctas):.3f} y {max(correctas):.3f}; "
        f"las trampas, entre {min(trampas):.3f} y {max(trampas):.3f}.",
        "Las correctas no dicen «despliegue» ni «microservicios»: hablan de contenedores, "
        "Kubernetes, CI/CD, monolito y tráfico. Las trampas usan palabras parecidas "
        "(«servicio», «despliegue», «micro») para hablar de limpieza y de tropas.",
        "Los puntajes son bajos en valor absoluto, así que importa el orden más que el "
        "número: un umbral fijo (por ejemplo, 0,8) no habría encontrado nada.",
        "Límite de la prueba: es una sola consulta con pocas oraciones; no demuestra que "
        "el modelo acierte siempre.",
    ]
    return [parrafo(texto) for texto in textos]


def diagrama() -> Drawing:
    """Devuelve el diagrama de flujo: una caja por paso, unidas con flechas."""
    dibujo = Drawing(450, 340)
    for i, paso in enumerate(PASOS):
        y = 300 - i * 70  # en reportlab la y crece hacia arriba
        dibujo.add(Rect(60, y, 330, 34, rx=6, ry=6, fillColor=colors.whitesmoke))
        dibujo.add(String(225, y + 13, paso, textAnchor="middle", fontName="Helvetica", fontSize=10))
        # La última caja no tiene flecha hacia abajo.
        if i < len(PASOS) - 1:
            dibujo.add(Line(225, y, 225, y - 30))
            dibujo.add(Polygon([220, y - 28, 230, y - 28, 225, y - 36], fillColor=colors.black))
    return dibujo


def crear_pdf(resultados: list[Resultado], ruta: Path) -> None:
    """Recibe los puntajes y dónde guardar; escribe el informe."""
    # La letra del PDF no tiene la flecha "→": la cambiamos para que no salga un cuadro.
    codigo = RUTA_CODIGO.read_text(encoding="utf-8").replace("→", "->")
    contenido = [
        parrafo("Embeddings: significado contra palabras clave", "Title"),
        parrafo("1. Oraciones y puntajes", "Heading2"),
        parrafo("Concepto elegido: despliegue de microservicios."),
        parrafo(f"Consulta: <i>{CONSULTA}</i>"),
        parrafo("Modelo: voyage-4 (Voyage AI). Métrica: similitud coseno."),
        Spacer(1, 8),  # aire para que la tabla no pise el texto
        tabla(resultados),
        parrafo("2. Análisis", "Heading2"),
        *analisis(resultados),
        parrafo("3. Similitud coseno con scikit-learn", "Heading2"),
        parrafo(
            "Mide el ángulo entre dos vectores: cos = (A · B) / (|A| · |B|). "
            "cosine_similarity recibe dos tablas de vectores (una fila por texto) y "
            "devuelve el puntaje de cada fila de la primera contra cada una de la segunda."
        ),
        Preformatted(codigo, ESTILO_CODIGO, maxLineLength=105),
        KeepTogether(
            [
                parrafo("4. Diagrama de flujo de la búsqueda semántica", "Heading2"),
                parrafo("Los documentos se convierten en vectores antes, con el mismo modelo."),
                Spacer(1, 8),
                diagrama(),
            ]
        ),
    ]
    SimpleDocTemplate(str(ruta), title="Ejercicio de embeddings").build(contenido)


def main() -> None:
    """Lee los puntajes guardados y genera el informe."""
    # Los puntajes los deja similitud.py; sin ellos no hay qué informar.
    if not RUTA_RESULTADOS.exists():
        print("Falta resultados.json: corré primero python similitud.py")
        return

    datos = json.loads(RUTA_RESULTADOS.read_text(encoding="utf-8"))
    crear_pdf([Resultado(**d) for d in datos], RUTA_PDF)
    print(f"Informe creado en {RUTA_PDF}")


if __name__ == "__main__":
    main()
