import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import SecretStr
from ejercicios.llm_factory import AnthropicClient, LLMConfig, LLMFactory, OpenAIClient, Provider


class FactoryTests(unittest.IsolatedAsyncioTestCase):
    def test_config_masks_and_validates_selected_key(self):
        config = LLMConfig(openai_api_key=SecretStr('test-secret'))
        self.assertNotIn('test-secret', repr(config))
        self.assertNotIn('test-secret', config.model_dump_json())
        with self.assertRaisesRegex(ValueError, 'anthropic'):
            config.key_for(Provider.ANTHROPIC)
        with self.assertRaises(ValueError):
            LLMConfig(openai_api_key='  ').key_for(Provider.OPENAI)

    def test_unsupported_provider(self):
        with self.assertRaisesRegex(ValueError, 'no soportado'):
            LLMFactory.create_client('otro', LLMConfig(), 'modelo')

    async def test_openai_factory_and_chat(self):
        with patch('ejercicios.llm_factory.AsyncOpenAI') as sdk:
            sdk.return_value.responses.create = AsyncMock(return_value=SimpleNamespace(output_text='Hola'))
            sdk.return_value.close = AsyncMock()
            client = LLMFactory.create_client(Provider.OPENAI, LLMConfig(openai_api_key='test'), 'modelo')
            self.assertIsInstance(client, OpenAIClient)
            self.assertEqual(await client.chat('Pregunta'), 'Hola')
            sdk.return_value.responses.create.assert_awaited_once_with(model='modelo', input='Pregunta')
            await client.close()
            sdk.return_value.close.assert_awaited_once()

    async def test_anthropic_factory_and_chat(self):
        with patch('ejercicios.llm_factory.AsyncAnthropic') as sdk:
            blocks = [SimpleNamespace(type='text', text='Hola'), SimpleNamespace(type='other'),
                      SimpleNamespace(type='text', text=' mundo')]
            sdk.return_value.messages.create = AsyncMock(return_value=SimpleNamespace(content=blocks))
            sdk.return_value.close = AsyncMock()
            client = LLMFactory.create_client(Provider.ANTHROPIC, LLMConfig(anthropic_api_key='test'), 'modelo')
            self.assertIsInstance(client, AnthropicClient)
            self.assertEqual(await client.chat('Pregunta'), 'Hola mundo')
            sdk.return_value.messages.create.assert_awaited_once_with(
                model='modelo', max_tokens=512, messages=[{'role': 'user', 'content': 'Pregunta'}])
            await client.close()
            sdk.return_value.close.assert_awaited_once()


if __name__ == '__main__':
    unittest.main()
