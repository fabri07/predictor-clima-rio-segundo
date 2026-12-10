import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import SecretStr

from schemas import ChatMessage
from ejercicios.llm_factory import AnthropicClient, GeminiClient, LLMConfig, LLMFactory, OpenAIClient, Provider


U = [ChatMessage(role='user', content='Pregunta')]


class FactoryTests(unittest.IsolatedAsyncioTestCase):
    def test_config_masks_and_validates_selected_key(self):
        config = LLMConfig(openai_api_key=SecretStr('test-secret'))
        self.assertNotIn('test-secret', repr(config))
        self.assertNotIn('test-secret', config.model_dump_json())
        with self.assertRaisesRegex(ValueError, 'anthropic'):
            config.key_for(Provider.ANTHROPIC)
        with self.assertRaises(ValueError):
            LLMConfig(openai_api_key='  ').key_for(Provider.OPENAI)

    def test_env_file_loading_and_environment_priority(self):
        with patch('ejercicios.llm_factory.dotenv_values', return_value={
            'OPENAI_API_KEY': 'file-key', 'ANTHROPIC_API_KEY': 'other-key', 'GEMINI_API_KEY': 'gemini-key'
        }), patch.dict('os.environ', {'OPENAI_API_KEY': 'env-key'}, clear=True):
            config = LLMConfig.from_env()
            self.assertEqual(config.key_for(Provider.OPENAI).get_secret_value(), 'env-key')
            self.assertEqual(config.key_for(Provider.ANTHROPIC).get_secret_value(), 'other-key')
            self.assertEqual(config.key_for(Provider.GEMINI).get_secret_value(), 'gemini-key')

    def test_unsupported_provider(self):
        with self.assertRaisesRegex(ValueError, 'no soportado'):
            LLMFactory.create_client('otro', LLMConfig(), 'modelo')

    async def test_openai_factory_and_generate(self):
        with patch('ejercicios.llm_factory.AsyncOpenAI') as sdk:
            sdk.return_value.responses.create = AsyncMock(return_value=SimpleNamespace(
                output_text='Hola', usage=SimpleNamespace(input_tokens=3, output_tokens=2)))
            sdk.return_value.close = AsyncMock()
            client = LLMFactory.create_client(Provider.OPENAI, LLMConfig(openai_api_key='test'), 'modelo')
            self.assertIsInstance(client, OpenAIClient)
            r = await client.generate(U)
            self.assertEqual((r.text, r.input_tokens, r.output_tokens, r.provider.value), ('Hola', 3, 2, 'openai'))
            sdk.return_value.responses.create.assert_awaited_once_with(
                model='modelo', input=[{'role': 'user', 'content': 'Pregunta'}])
            await client.close()
            sdk.return_value.close.assert_awaited_once()

    async def test_gemini_factory_and_generate(self):
        with patch('ejercicios.llm_factory.genai.Client') as sdk:
            aio = sdk.return_value.aio
            aio.models.generate_content = AsyncMock(return_value=SimpleNamespace(text='Hola'))
            aio.aclose = AsyncMock()
            client = LLMFactory.create_client(Provider.GEMINI, LLMConfig(gemini_api_key='test'), 'modelo')
            self.assertIsInstance(client, GeminiClient)
            self.assertEqual((await client.generate(U)).text, 'Hola')
            aio.models.generate_content.assert_awaited_once_with(
                model='modelo', contents=[{'role': 'user', 'parts': [{'text': 'Pregunta'}]}])
            await client.close()
            aio.aclose.assert_awaited_once()

    def test_gemini_missing_key(self):
        with self.assertRaisesRegex(ValueError, 'gemini'):
            LLMFactory.create_client(Provider.GEMINI, LLMConfig(), 'modelo')

    async def test_anthropic_factory_and_generate(self):
        with patch('ejercicios.llm_factory.AsyncAnthropic') as sdk:
            blocks = [SimpleNamespace(type='text', text='Hola'), SimpleNamespace(type='other'),
                      SimpleNamespace(type='text', text=' mundo')]
            sdk.return_value.messages.create = AsyncMock(return_value=SimpleNamespace(content=blocks))
            sdk.return_value.close = AsyncMock()
            client = LLMFactory.create_client(Provider.ANTHROPIC, LLMConfig(anthropic_api_key='test'), 'modelo')
            self.assertIsInstance(client, AnthropicClient)
            conversacion = [ChatMessage(role='system', content='Sé breve'), *U]
            self.assertEqual((await client.generate(conversacion)).text, 'Hola mundo')
            sdk.return_value.messages.create.assert_awaited_once_with(
                model='modelo', max_tokens=512, thinking={'type': 'disabled'}, system='Sé breve',
                messages=[{'role': 'user', 'content': 'Pregunta'}])
            await client.close()
            sdk.return_value.close.assert_awaited_once()


if __name__ == '__main__':
    unittest.main()
