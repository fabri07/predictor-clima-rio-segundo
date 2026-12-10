import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
from pydantic import SecretStr, ValidationError

from ejercicios.llm_factory import AnthropicClient, BaseLLMClient, LLMConfig, OpenAIClient
from ejercicios.llm_manager import AsyncLLMManager, LLMUnavailableError, StreamInterrumpido, es_reintentable
from schemas import ChatMessage, ChatRequest, ModelResponse, Provider, RetryPolicy

REQ = dict(provider='openai', model='m', messages=[{'role': 'user', 'content': 'hola'}])
U = [ChatMessage(role='user', content='p')]


def resp(texto):
    return ModelResponse(text=texto, provider=Provider.OPENAI, model='m')


def rate_limit():
    resp = httpx.Response(429, request=httpx.Request('POST', 'https://x'))
    return openai.RateLimitError('rate', response=resp, body=None)


def bad_request():
    resp = httpx.Response(400, request=httpx.Request('POST', 'https://x'))
    return openai.BadRequestError('malo', response=resp, body=None)


class Falso(BaseLLMClient):
    """Cliente simulado: acciones es una lista de textos o excepciones por intento."""
    def __init__(self, acciones, tokens=('a', 'b')):
        self.acciones, self.tokens, self.llamadas = list(acciones), tokens, 0

    async def generate(self, messages, *, temperature=None, max_tokens=None):
        self.llamadas += 1
        accion = self.acciones.pop(0)
        if isinstance(accion, BaseException):
            raise accion
        return resp(accion)

    async def stream(self, messages, *, temperature=None, max_tokens=None):
        self.llamadas += 1
        accion = self.acciones.pop(0)
        if isinstance(accion, BaseException):
            raise accion
        for i, token in enumerate(self.tokens):
            if accion == 'corta_tras_1' and i == 1:
                raise ConnectionError('red caída')
            yield token

    async def close(self):
        pass


def manager(clientes, **kw):
    m = AsyncLLMManager(LLMConfig(), sleep=AsyncMock(), **kw)
    m._cliente = lambda provider, model: clientes[provider]
    return m


class ValidacionTests(unittest.TestCase):
    def test_rangos(self):
        ChatRequest(**REQ)
        for malo in ({'temperature': 2.5}, {'temperature': -1}, {'max_tokens': 0},
                     {'max_tokens': 10**6}, {'messages': []}, {'messages': [{'role': 'user', 'content': '   '}]},
                     {'messages': [{'role': 'robot', 'content': 'x'}]},
                     {'messages': [{'role': 'assistant', 'content': 'x'}]}, {'model': ''},
                     {'provider': 'otro'}):
            with self.subTest(malo=malo), self.assertRaises(ValidationError):
                ChatRequest(**{**REQ, **malo})

    def test_anthropic_limita_temperatura_a_1(self):
        ChatRequest(**{**REQ, 'provider': 'anthropic', 'temperature': 1.0})
        with self.assertRaises(ValidationError):
            ChatRequest(**{**REQ, 'provider': 'anthropic', 'temperature': 1.5})

    def test_validation_error_es_value_error(self):
        with self.assertRaises(ValueError):
            RetryPolicy(max_intentos=0)


class ResilienciaTests(unittest.IsolatedAsyncioTestCase):
    async def test_reintenta_rate_limit_y_se_recupera(self):
        cliente = Falso([rate_limit(), rate_limit(), 'ok'])
        m = manager({Provider.OPENAI: cliente})
        self.assertEqual((await m.generate(ChatRequest(**REQ))).text, 'ok')
        self.assertEqual(cliente.llamadas, 3)
        self.assertEqual(m._sleep.await_count, 2)  # backoff entre intentos

    async def test_error_permanente_no_se_reintenta(self):
        cliente = Falso([bad_request(), 'nunca'])
        with self.assertRaises(LLMUnavailableError):
            await manager({Provider.OPENAI: cliente}).generate(ChatRequest(**REQ))
        self.assertEqual(cliente.llamadas, 1)

    async def test_agota_intentos(self):
        cliente = Falso([rate_limit()] * 3)
        with self.assertRaises(LLMUnavailableError) as ctx:
            await manager({Provider.OPENAI: cliente}, politica=RetryPolicy(max_intentos=3)).generate(ChatRequest(**REQ))
        self.assertEqual(len(ctx.exception.causas), 3)

    async def test_fallback_a_otro_proveedor(self):
        principal, respaldo = Falso([ConnectionError('x')] * 2), Falso(['desde anthropic'])
        m = manager({Provider.OPENAI: principal, Provider.ANTHROPIC: respaldo},
                    politica=RetryPolicy(max_intentos=2), respaldo=[(Provider.ANTHROPIC, 'c')])
        self.assertEqual((await m.generate(ChatRequest(**REQ))).text, 'desde anthropic')

    async def test_timeout_cuenta_como_fallo_reintentable(self):
        self.assertTrue(es_reintentable(TimeoutError()))
        self.assertFalse(es_reintentable(ValueError()))

    async def test_semaforo_limita_concurrencia(self):
        import asyncio
        activas = maxima = 0

        class Lento(Falso):
            async def generate(self, *a, **k):
                nonlocal activas, maxima
                activas += 1
                maxima = max(maxima, activas)
                await asyncio.sleep(0.01)
                activas -= 1
                return resp('ok')
        m = manager({Provider.OPENAI: Lento([])}, concurrencia=2)
        await asyncio.gather(*(m.generate(ChatRequest(**REQ)) for _ in range(8)))
        self.assertEqual(maxima, 2)


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_entrega_tokens_en_orden(self):
        m = manager({Provider.OPENAI: Falso(['ok'], tokens=('Ho', 'la', '!'))})
        self.assertEqual([t async for t in m.stream(ChatRequest(**REQ))], ['Ho', 'la', '!'])

    async def test_reintenta_si_falla_antes_del_primer_token(self):
        cliente = Falso([rate_limit(), 'ok'])
        m = manager({Provider.OPENAI: cliente})
        self.assertEqual([t async for t in m.stream(ChatRequest(**REQ))], ['a', 'b'])
        self.assertEqual(cliente.llamadas, 2)

    async def test_corte_a_mitad_no_duplica_texto(self):
        cliente = Falso(['corta_tras_1', 'ok'])
        recibidos = []
        with self.assertRaises(StreamInterrumpido):
            async for token in manager({Provider.OPENAI: cliente}).stream(ChatRequest(**REQ)):
                recibidos.append(token)
        self.assertEqual(recibidos, ['a'])
        self.assertEqual(cliente.llamadas, 1)


class ClientesStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_stream_filtra_deltas(self):
        async def eventos():
            for tipo, delta in (('response.created', None), ('response.output_text.delta', 'Ho'),
                                ('response.output_text.delta', 'la'), ('response.completed', None)):
                yield MagicMock(type=tipo, delta=delta)
        with patch('ejercicios.llm_factory.AsyncOpenAI') as sdk:
            sdk.return_value.responses.create = AsyncMock(return_value=eventos())
            cliente = OpenAIClient(SecretStr('k'), 'm')
            self.assertEqual([t async for t in cliente.stream(U, temperature=0.2, max_tokens=50)], ['Ho', 'la'])
            sdk.return_value.responses.create.assert_awaited_once_with(
                model='m', input=[{'role': 'user', 'content': 'p'}], stream=True, temperature=0.2, max_output_tokens=50)

    async def test_anthropic_stream_usa_text_stream(self):
        async def textos():
            for t in ('Ho', 'la'):
                yield t
        contexto = MagicMock()
        contexto.__aenter__ = AsyncMock(return_value=MagicMock(text_stream=textos()))
        contexto.__aexit__ = AsyncMock(return_value=False)
        with patch('ejercicios.llm_factory.AsyncAnthropic') as sdk:
            sdk.return_value.messages.stream = MagicMock(return_value=contexto)
            cliente = AnthropicClient(SecretStr('k'), 'm')
            self.assertEqual([t async for t in cliente.stream(U, temperature=0.5)], ['Ho', 'la'])
            sdk.return_value.messages.stream.assert_called_once_with(
                model='m', messages=[{'role': 'user', 'content': 'p'}], max_tokens=512, thinking={'type': 'disabled'}, temperature=0.5)


if __name__ == '__main__':
    unittest.main()
