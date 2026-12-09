"""Simulación educativa: no produce pronósticos meteorológicos reales."""

import asyncio
import time


async def modelo_a(indice: int, sem: asyncio.Semaphore) -> str:
    nombre = f"modelo A / consulta {indice}"
    async with sem:
        print(f"{time.perf_counter():.2f} | inicia {nombre}")
        await asyncio.sleep(0.3)
        print(f"{time.perf_counter():.2f} | termina {nombre}")
        return f"{nombre}: datos simulados para cinco días"


async def modelo_b(indice: int, sem: asyncio.Semaphore) -> str:
    nombre = f"modelo B / consulta {indice}"
    async with sem:
        print(f"{time.perf_counter():.2f} | inicia {nombre}")
        await asyncio.sleep(0.5)
        print(f"{time.perf_counter():.2f} | termina {nombre}")
        return f"{nombre}: datos simulados para cinco días"


async def modelo_c(indice: int, sem: asyncio.Semaphore) -> str:
    nombre = f"modelo C / consulta {indice}"
    async with sem:
        print(f"{time.perf_counter():.2f} | inicia {nombre}")
        await asyncio.sleep(2.5)
        print(f"{time.perf_counter():.2f} | termina {nombre}")
        return f"{nombre}: datos simulados para cinco días"


async def main() -> None:
    # Las diez tareas se programan juntas; el semáforo limita el trabajo activo.
    sem = asyncio.Semaphore(2)
    modelos = [modelo_a, modelo_b, modelo_a, modelo_c, modelo_b,
               modelo_a, modelo_b, modelo_a, modelo_b, modelo_a]
    tareas = [asyncio.create_task(modelo(i + 1, sem))
              for i, modelo in enumerate(modelos)]
    inicio = time.perf_counter()
    try:
        async with asyncio.timeout(2.0):
            await asyncio.gather(*tareas, return_exceptions=True)
    except TimeoutError:
        print("Tiempo total agotado: se cancelaron las consultas pendientes.")

    # gather cancela las tareas pendientes al vencer el plazo. Conservamos
    # los resultados de las tareas que llegaron a terminar antes del timeout.
    for tarea in tareas:
        if tarea.cancelled():
            continue
        if tarea.exception() is not None:
            print(f"Error en consulta: {tarea.exception()}")
        else:
            print(tarea.result())
    print(f"Tiempo total: {time.perf_counter() - inicio:.2f} segundos")


if __name__ == "__main__":
    asyncio.run(main())
