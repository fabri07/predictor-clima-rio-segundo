"""Selección transparente por calidad mínima y coste estimado; no garantiza el óptimo real."""
import asyncio
import json
import math
from pathlib import Path

from pydantic import BaseModel, Field

from ejercicios.llm_factory import LLMConfig, LLMFactory
from schemas import ChatMessage, Provider

MAX_TOKENS_SALIDA = 1024


class Opcion(BaseModel):
    proveedor: Provider
    modelo: str
    calidad: float | None = Field(default=None, ge=0, le=1)
    usd_millon_entrada: float = Field(ge=0, allow_inf_nan=False)
    usd_millon_salida: float = Field(ge=0, allow_inf_nan=False)


class Politica(BaseModel):
    calidad_minima: float = Field(ge=0, le=1)
    presupuesto_estimado_usd: float = Field(ge=0, allow_inf_nan=False)
    tokens_salida_estimados: int = Field(gt=0)
    modelos: list[Opcion]


def seleccionar(politica, configuracion, texto):
    """Devuelve el candidato elegible más barato según tarifas y calidad configuradas."""
    politica = Politica.model_validate(politica)  # ValidationError es un ValueError
    tokens_entrada = max(1, math.ceil(len(texto.encode('utf-8')) / 3))
    candidatos = []
    for opcion in politica.modelos:
        try:
            configuracion.key_for(opcion.proveedor)
        except ValueError:
            continue
        if not opcion.modelo.strip() or opcion.modelo.startswith('REEMPLAZAR_'):
            continue
        if opcion.calidad is None or opcion.calidad < politica.calidad_minima:
            continue  # Sin evaluación de la tarea no hay calidad verificada.
        costo = (tokens_entrada * opcion.usd_millon_entrada
                 + politica.tokens_salida_estimados * opcion.usd_millon_salida) / 1_000_000
        if costo <= politica.presupuesto_estimado_usd:
            candidatos.append((costo, -opcion.calidad, opcion.proveedor.value, opcion.modelo))
    if not candidatos:
        raise ValueError('Ningún modelo cumple la política, el presupuesto estimado y las claves disponibles')
    costo, calidad_negativa, proveedor, modelo = min(candidatos)
    return {'proveedor': proveedor, 'modelo': modelo, 'calidad_configurada': -calidad_negativa,
            'costo_estimado_usd': costo, 'tokens_entrada_estimados': tokens_entrada}


async def interpretar(reporte, archivo_politica):
    politica = json.loads(Path(archivo_politica).read_text())
    prompt = ('Explica brevemente estos resultados de un predictor educativo de temperatura. '
              'No inventes datos. Advierte que el histórico es reanálisis y que la fecha de la predicción puede ser pasada. '
              'Responde en un máximo de 6 líneas.\n'
              + json.dumps(reporte, ensure_ascii=False))
    config = LLMConfig.from_env()
    elegido = seleccionar(politica, config, prompt)
    cliente = LLMFactory.create_client(Provider(elegido['proveedor']), config, elegido['modelo'])
    try:
        async with asyncio.timeout(30):
            respuesta = await cliente.generate([ChatMessage(role='user', content=prompt)], max_tokens=MAX_TOKENS_SALIDA)
            texto = respuesta.text
        if not texto.strip():
            raise ValueError('El proveedor no devolvió texto')
        return {'seleccion': elegido, 'interpretacion': texto,
                'tokens': {'entrada': getattr(respuesta, 'input_tokens', None),
                           'salida': getattr(respuesta, 'output_tokens', None)}}
    finally:
        await cliente.close()
