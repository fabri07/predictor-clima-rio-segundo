import asyncio
import unittest

from ejercicios import ejercicio_asyncio as ej


def fabrica(latencia, estado, falla=False):
    """Crea una llamada simulada que registra la concurrencia máxima observada."""
    async def llamada(indice, sem):
        async with sem:
            estado['activas'] += 1
            estado['max'] = max(estado['max'], estado['activas'])
            try:
                await asyncio.sleep(latencia)
                if falla and indice == 1:
                    raise RuntimeError('fallo simulado')
                return indice
            finally:
                estado['activas'] -= 1
    return llamada


class OrquestadorTests(unittest.IsolatedAsyncioTestCase):
    orquestadores = (ej.orquestar_gather, ej.orquestar_taskgroup)

    async def test_semaforo_limita_concurrencia(self):
        for orquestar in self.orquestadores:
            with self.subTest(orquestar=orquestar.__name__):
                estado = {'activas': 0, 'max': 0}
                tareas, vencio = await orquestar([fabrica(0.02, estado)] * 10, limite=2, plazo=5)
                self.assertFalse(vencio)
                self.assertEqual(estado['max'], 2)
                self.assertEqual(len(ej.resumir(tareas)[0]), 10)

    async def test_arrancan_casi_a_la_vez_sin_semaforo_restrictivo(self):
        estado = {'activas': 0, 'max': 0}
        await ej.orquestar_gather([fabrica(0.02, estado)] * 3, limite=3, plazo=5)
        self.assertEqual(estado['max'], 3)

    async def test_timeout_conserva_terminadas_y_cancela_pendientes(self):
        for orquestar in self.orquestadores:
            with self.subTest(orquestar=orquestar.__name__):
                estado = {'activas': 0, 'max': 0}
                modelos = [fabrica(0.01, estado), fabrica(0.01, estado), fabrica(5, estado)]
                tareas, vencio = await orquestar(modelos, limite=3, plazo=0.2)
                ok, errores, canceladas = ej.resumir(tareas)
                self.assertTrue(vencio)
                self.assertEqual((len(ok), len(errores), canceladas), (2, 0, 1))
                self.assertEqual(estado['activas'], 0)  # la cancelada liberó el semáforo

    async def test_todas_lentas_vencen_el_plazo_global(self):
        for orquestar in self.orquestadores:
            with self.subTest(orquestar=orquestar.__name__):
                estado = {'activas': 0, 'max': 0}
                inicio = asyncio.get_running_loop().time()
                tareas, vencio = await orquestar([fabrica(5, estado)] * 4, limite=2, plazo=0.1)
                self.assertLess(asyncio.get_running_loop().time() - inicio, 1)
                self.assertTrue(vencio)
                self.assertEqual(ej.resumir(tareas), ([], [], 4))

    async def test_gather_aisla_errores(self):
        estado = {'activas': 0, 'max': 0}
        modelos = [fabrica(0.01, estado, falla=True), fabrica(0.01, estado)]
        tareas, vencio = await ej.orquestar_gather(modelos, limite=2, plazo=5)
        ok, errores, canceladas = ej.resumir(tareas)
        self.assertEqual((len(ok), len(errores), canceladas, vencio), (1, 1, 0, False))

    async def test_taskgroup_cancela_todo_ante_un_error(self):
        estado = {'activas': 0, 'max': 0}
        modelos = [fabrica(0.01, estado, falla=True), fabrica(5, estado)]
        with self.assertRaises(ExceptionGroup):
            await ej.orquestar_taskgroup(modelos, limite=2, plazo=5)
        self.assertEqual(estado['activas'], 0)


if __name__ == '__main__':
    unittest.main()
