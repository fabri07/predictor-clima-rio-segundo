"""Tests del informe PDF, con puntajes inventados."""

import generar_pdf
from similitud import Resultado


def resultado(texto, puntaje, es_trampa):
    """Recibe los tres datos; devuelve un Resultado."""
    return Resultado(texto=texto, puntaje=puntaje, es_trampa=es_trampa)


def test_trampas_que_superan():
    """Devuelve solo las trampas que pasan a alguna oración correcta."""
    correcta = resultado("correcta", 0.5, False)
    alta = resultado("alta", 0.6, True)
    baja = resultado("baja", 0.1, True)

    assert generar_pdf.trampas_que_superan([alta, correcta, baja]) == ["alta"]
    assert generar_pdf.trampas_que_superan([correcta, baja]) == []


def test_crear_pdf(tmp_path):
    """Genera un archivo PDF."""
    ruta = tmp_path / "informe.pdf"
    datos = [resultado("correcta", 0.5, False), resultado("trampa", 0.1, True)]

    generar_pdf.crear_pdf(datos, ruta)

    assert ruta.read_bytes().startswith(b"%PDF")


def test_sin_resultados(monkeypatch, capsys, tmp_path):
    """Sin resultados.json avisa qué correr primero."""
    monkeypatch.setattr(generar_pdf, "RUTA_RESULTADOS", tmp_path / "no-existe.json")

    generar_pdf.main()

    assert "similitud.py" in capsys.readouterr().out
