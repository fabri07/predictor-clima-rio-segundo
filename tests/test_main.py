import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import main
from ejercicios.llm_factory import LLMConfig
from ejercicios.llm_manager import LLMUnavailableError
from schemas import ModelResponse, Provider


class FakeManager:
    def __init__(self, config=None, falla=False):
        self.falla = falla

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        pass

    async def generate(self, req):
        if self.falla:
            raise LLMUnavailableError([ConnectionError('sin red')])
        return ModelResponse(text='La entropía mide el desorden.', provider=Provider.ANTHROPIC,
                             model='m', input_tokens=5, output_tokens=7)

    async def stream(self, req):
        for t in ('La ', 'entropía'):
            yield t


class MainTests(unittest.IsolatedAsyncioTestCase):
    def correr(self, argv, manager, config=None):
        return patch.multiple(main, load_dotenv=MagicMock(), LLMConfig=MagicMock(
            from_env=MagicMock(return_value=config or LLMConfig())), AsyncLLMManager=manager), \
            patch('sys.argv', ['main.py', *argv])

    async def test_ambos_modos(self):
        p1, p2 = self.correr(['--provider', 'anthropic', '--model', 'm'], FakeManager)
        with p1, p2, patch('builtins.print') as out:
            self.assertEqual(await main.main(), 0)
        impreso = ' '.join(str(c.args[0]) for c in out.call_args_list if c.args)
        self.assertIn('La entropía mide el desorden.', impreso)
        self.assertIn('Modo streaming', impreso)

    async def test_falla_controlada_no_lanza(self):
        p1, p2 = self.correr(['--provider', 'anthropic', '--model', 'm'], lambda c: FakeManager(c, falla=True))
        with p1, p2, patch('builtins.print'):
            self.assertEqual(await main.main(), 1)

    async def test_sin_configuracion(self):
        p1, p2 = self.correr([], FakeManager)
        with p1, p2, patch('builtins.print'):
            self.assertEqual(await main.main(), 2)

    async def test_parametros_invalidos(self):
        p1, p2 = self.correr(['--provider', 'anthropic', '--model', 'm', '--temperature', '1.9'], FakeManager)
        with p1, p2, patch('builtins.print'):
            self.assertEqual(await main.main(), 2)


if __name__ == '__main__':
    unittest.main()
