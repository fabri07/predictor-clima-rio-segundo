"""Selección transparente por calidad mínima y coste estimado; no garantiza el óptimo real."""
import asyncio
import json
import math
from pathlib import Path

from ejercicios.llm_factory import LLMConfig, LLMFactory, Provider


def seleccionar(politica, configuracion, texto):
    """Devuelve el candidato elegible más barato según tarifas y calidad configuradas."""
    minimo = float(politica['calidad_minima'])
    presupuesto = float(politica['presupuesto_estimado_usd'])
    salida_tokens = int(politica['tokens_salida_estimados'])
    if not (0 <= minimo <= 1 and math.isfinite(presupuesto) and presupuesto >= 0 and salida_tokens > 0):
        raise ValueError('Política de calidad, presupuesto o tokens inválida')
    tokens_entrada = max(1, math.ceil(len(texto.encode('utf-8')) / 3))
    candidatos = []
    for opcion in politica['modelos']:
        try:
            provider = Provider(opcion['proveedor'])
            configuracion.key_for(provider)
        except ValueError:
            continue
        if not opcion['modelo'].strip() or opcion['modelo'].startswith('REEMPLAZAR_'):
            continue
        if opcion.get('calidad') is None:
            continue  # Sin evaluación de la tarea no hay calidad verificada.
        calidad = float(opcion['calidad'])
        entrada, salida = float(opcion['usd_millon_entrada']), float(opcion['usd_millon_salida'])
        if not (0 <= calidad <= 1 and math.isfinite(entrada) and math.isfinite(salida) and entrada >= 0 and salida >= 0):
            raise ValueError('Calidad o tarifas inválidas en la política')
        if calidad < politica['calidad_minima']:
            continue
        costo = (tokens_entrada * entrada + politica['tokens_salida_estimados'] * salida) / 1_000_000
        if costo <= politica['presupuesto_estimado_usd']:
            candidatos.append((costo, -calidad, provider.value, opcion['modelo']))
    if not candidatos:
        raise ValueError('Ningún modelo cumple la política, el presupuesto estimado y las claves disponibles')
    costo, calidad_negativa, proveedor, modelo = min(candidatos)
    return {'proveedor': proveedor, 'modelo': modelo, 'calidad_configurada': -calidad_negativa,
            'costo_estimado_usd': costo, 'tokens_entrada_estimados': tokens_entrada}


async def interpretar(reporte, archivo_politica):
    politica = json.loads(Path(archivo_politica).read_text())
    prompt = ('Explica brevemente estos resultados de un predictor educativo de temperatura. '
              'No inventes datos. Advierte que el histórico es reanálisis y que la fecha de la predicción puede ser pasada.\n'
              + json.dumps(reporte, ensure_ascii=False))
    config = LLMConfig.from_env()
    elegido = seleccionar(politica, config, prompt)
    cliente = LLMFactory.create_client(Provider(elegido['proveedor']), config, elegido['modelo'])
    try:
        async with asyncio.timeout(30):
            texto = await cliente.chat(prompt)
        if not texto.strip():
            raise ValueError('El proveedor no devolvió texto')
        return {'seleccion': elegido, 'interpretacion': texto}
    finally:
        await cliente.close()
