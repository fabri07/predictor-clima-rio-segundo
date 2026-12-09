import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from ejercicios.llm_factory import LLMConfig
from selector_ia import seleccionar, interpretar


class SelectorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = LLMConfig(openai_api_key='x', anthropic_api_key='y', gemini_api_key='z')
        self.policy = {'calidad_minima': 0.7, 'tokens_salida_estimados': 512, 'presupuesto_estimado_usd': .01,
                       'modelos': [
                           {'proveedor':'openai', 'modelo':'a', 'calidad':.9, 'usd_millon_entrada':4, 'usd_millon_salida':4},
                           {'proveedor':'gemini', 'modelo':'b', 'calidad':.8, 'usd_millon_entrada':1, 'usd_millon_salida':1},
                           {'proveedor':'anthropic', 'modelo':'c', 'calidad':.5, 'usd_millon_entrada':0, 'usd_millon_salida':0}]}

    def test_minimum_quality_then_cost(self):
        self.assertEqual(seleccionar(self.policy, self.config, 'texto')['proveedor'], 'gemini')
        self.assertEqual(seleccionar(self.policy, LLMConfig(openai_api_key='x'), 'texto')['proveedor'], 'openai')
        self.policy['presupuesto_estimado_usd'] = 0
        with self.assertRaises(ValueError):
            seleccionar(self.policy, self.config, 'texto')

    def test_invalid_policy_raises_value_error(self):
        self.policy['calidad_minima'] = 1.5
        with self.assertRaises(ValueError):
            seleccionar(self.policy, self.config, 'texto')

    def test_unmeasured_quality_is_excluded(self):
        for model in self.policy['modelos']:
            model['calidad'] = None
        with self.assertRaises(ValueError):
            seleccionar(self.policy, self.config, 'texto')

    async def test_integration_with_simulated_client(self):
        import json
        import tempfile
        from pathlib import Path
        client = AsyncMock()
        client.generate.return_value = SimpleNamespace(text='Interpretación simulada')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'politica.json'
            path.write_text(json.dumps(self.policy))
            with patch('selector_ia.LLMConfig.from_env', return_value=self.config), patch('selector_ia.LLMFactory.create_client', return_value=client):
                result = await interpretar({'siguiente_dia': {'temperatura_maxima_c': 25}}, path)
        self.assertEqual(result['seleccion']['proveedor'], 'gemini')
        self.assertEqual(result['interpretacion'], 'Interpretación simulada')
        client.generate.assert_awaited_once()
        client.close.assert_awaited_once()
