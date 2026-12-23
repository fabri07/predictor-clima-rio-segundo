"""Dibujo del flujo de búsqueda semántica: indexación previa y consulta en tiempo real."""

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors

# Cada columna: título y sus cajas (cada caja son dos renglones), de arriba hacia abajo.
INDEXACION = [
    ("Documentos", "(las 7 oraciones)"),
    ("Modelo voyage-4", 'input_type = "document"'),
    ("Vectores de documentos", "(7 x 1024)"),
    ("ÍNDICE VECTORIAL", "guarda vector + texto"),
]
CONSULTA = [
    ("El usuario escribe", "una consulta"),
    ("Modelo voyage-4", 'input_type = "query"'),
    ("Buscar en el índice", "similitud coseno"),
    ("Ordenar puntajes", "de mayor a menor"),
    ("Devolver el documento", "más parecido"),
]
ANCHO = 190
ALTO = 40
PASO = 64  # distancia vertical entre una caja y la siguiente
ARRIBA = 290  # en reportlab la y crece hacia arriba


def flecha_abajo(dibujo: Drawing, x: int, y: int) -> None:
    """Dibuja una flecha que baja desde (x, y) hasta la caja siguiente."""
    fin = y - (PASO - ALTO)
    dibujo.add(Line(x, y, x, fin + 6))
    dibujo.add(Polygon([x - 4, fin + 7, x + 4, fin + 7, x, fin], fillColor=colors.black))


def caja(dibujo: Drawing, x: int, y: int, textos: tuple, color) -> None:
    """Dibuja una caja con sus dos renglones centrados."""
    dibujo.add(Rect(x, y, ANCHO, ALTO, rx=6, ry=6, fillColor=color))
    for renglon, texto in zip((24, 11), textos):
        letra = {"textAnchor": "middle", "fontName": "Helvetica", "fontSize": 9}
        dibujo.add(String(x + ANCHO / 2, y + renglon, texto, **letra))


def columna(dibujo: Drawing, x: int, titulo: str, cajas: list) -> None:
    """Dibuja el título y las cajas de una columna, unidas con flechas."""
    letra = {"textAnchor": "middle", "fontName": "Helvetica-Bold", "fontSize": 10}
    dibujo.add(String(x + ANCHO / 2, ARRIBA + ALTO + 12, titulo, **letra))
    for i, textos in enumerate(cajas):
        y = ARRIBA - i * PASO
        # El índice se pinta distinto porque es el punto donde se unen los dos momentos.
        color = colors.lightblue if textos[0].startswith("ÍNDICE") else colors.whitesmoke
        caja(dibujo, x, y, textos, color)
        if i < len(cajas) - 1:
            flecha_abajo(dibujo, x + ANCHO / 2, y)


def diagrama() -> Drawing:
    """Devuelve el diagrama completo, con el índice conectado a la búsqueda."""
    dibujo = Drawing(450, 360)
    columna(dibujo, 0, "1) Indexación (antes)", INDEXACION)
    columna(dibujo, 260, "2) Consulta (tiempo real)", CONSULTA)
    # Flecha del índice (4.ª caja izquierda) a la búsqueda (3.ª caja derecha).
    desde = ARRIBA - 3 * PASO + ALTO / 2
    hasta = ARRIBA - 2 * PASO + ALTO / 2
    dibujo.add(Line(ANCHO, desde, 225, desde))
    dibujo.add(Line(225, desde, 225, hasta))
    dibujo.add(Line(225, hasta, 254, hasta))
    dibujo.add(Polygon([253, hasta - 4, 253, hasta + 4, 260, hasta], fillColor=colors.black))
    return dibujo
