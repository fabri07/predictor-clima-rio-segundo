"""Simulación educativa: no produce pronósticos meteorológicos reales."""

import argparse
import asyncio
import time


async def _llamada(nombre: str, indice: int, sem: asyncio.Semaphore, latencia: float) -> str:
    etiqueta = f"{nombre} / consulta {indice}"
    async with sem:
        print(f"{time.perf_counter():.2f} | inicia {etiqueta}")
        await asyncio.sleep(latencia)
        print(f"{time.perf_counter():.2f} | termina {etiqueta}")
        return f"{etiqueta}: datos simulados para cinco días"


async def gpt_4_call(indice: int, sem: asyncio.Semaphore, latencia: float = 0.5) -> str:
    return await _llamada("gpt_4_call", indice, sem, latencia)


async def claude_3_call(indice: int, sem: asyncio.Semaphore, latencia: float = 0.3) -> str:
    return await _llamada("claude_3_call", indice, sem, latencia)


async def local_llama_call(indice: int, sem: asyncio.Semaphore, latencia: float = 2.5) -> str:
    return await _llamada("local_llama_call", indice, sem, latencia)


MODELOS = [claude_3_call, gpt_4_call, claude_3_call, local_llama_call, gpt_4_call,
           claude_3_call, gpt_4_call, claude_3_call, gpt_4_call, claude_3_call]


async def orquestar_gather(modelos, limite: int = 2, plazo: float = 2.0):
    """Programa todas las llamadas juntas; el semáforo limita las activas.

    Devuelve (tareas, vencio). Con gather(return_exceptions=True) un fallo
    individual no cancela a las demás; solo el timeout total cancela las pendientes.
    """
    sem = asyncio.Semaphore(limite)
    tareas = [asyncio.create_task(m(i + 1, sem)) for i, m in enumerate(modelos)]
    vencio = False
    try:
        async with asyncio.timeout(plazo):
            await asyncio.gather(*tareas, return_exceptions=True)
    except TimeoutError:
        vencio = True
        print("Tiempo total agotado: se cancelaron las consultas pendientes.")
    return tareas, vencio


async def orquestar_taskgroup(modelos, limite: int = 2, plazo: float = 2.0):
    """Igual que gather, pero con TaskGroup (Python 3.11+).

    Diferencia clave: si UNA tarea lanza una excepción, el grupo cancela a todas
    las demás y propaga un ExceptionGroup. Con gather(return_exceptions=True)
    las demás siguen. El timeout se comporta igual: cancela las pendientes.
    """
    sem = asyncio.Semaphore(limite)
    tareas = []
    vencio = False
    try:
        async with asyncio.timeout(plazo):
            async with asyncio.TaskGroup() as grupo:
                tareas = [grupo.create_task(m(i + 1, sem)) for i, m in enumerate(modelos)]
    except TimeoutError:
        vencio = True
        print("Tiempo total agotado: se cancelaron las consultas pendientes.")
    return tareas, vencio


def resumir(tareas):
    """Separa tareas terminadas, con error y canceladas (sin lanzar CancelledError)."""
    ok, errores, canceladas = [], [], 0
    for tarea in tareas:
        if not tarea.done() or tarea.cancelled():
            canceladas += 1
        elif tarea.exception() is not None:
            errores.append(tarea.exception())
        else:
            ok.append(tarea.result())
    return ok, errores, canceladas


async def main(usar_taskgroup: bool = False) -> None:
    orquestar = orquestar_taskgroup if usar_taskgroup else orquestar_gather
    inicio = time.perf_counter()
    tareas, _ = await orquestar(MODELOS)
    ok, errores, canceladas = resumir(tareas)
    for resultado in ok:
        print(resultado)
    for error in errores:
        print(f"Error en consulta: {error}")
    print(f"Terminadas: {len(ok)} | con error: {len(errores)} | canceladas: {canceladas}")
    print(f"Tiempo total: {time.perf_counter() - inicio:.2f} segundos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taskgroup", action="store_true", help="usar TaskGroup en vez de gather")
    asyncio.run(main(parser.parse_args().taskgroup))
