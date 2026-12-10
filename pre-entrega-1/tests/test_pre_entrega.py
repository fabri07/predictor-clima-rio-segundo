import asyncio
import unittest
from unittest.mock import patch

import anthropic
import httpx
from pydantic import ValidationError

import fabrica
from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from config import Settings
from fabrica import LLMError, generar_con_reintentos, stream_con_reintentos
from schemas import ChatMessage, GenerationParams, ModelResponse

REAL_SLEEP = asyncio.sleep  # el parche de fabrica.asyncio.sleep afecta al módulo global
MSG = [ChatMessage(role="system", content="s"), ChatMessage(role="user", content="hola")]
PARAMS = GenerationParams()


def _error_red():
    return anthropic.APIConnectionError(request=httpx.Request("POST", "http://x"))


class Falso(BaseLLMClient):
    def __init__(self, fallos=0, error=None, fragmentos=("a", "b")):
        self.fallos, self.error, self.llamadas, self.fragmentos = fallos, error, 0, fragmentos

    async def generate(self, messages, params):
        self.llamadas += 1
        if self.llamadas <= self.fallos:
            raise self.error
        return ModelResponse(provider="falso", model="m", content="ok")

    async def stream(self, messages, params):
        self.llamadas += 1
        if self.llamadas <= self.fallos:
            raise self.error
        for f in self.fragmentos:
            yield f


class TestSchemas(unittest.TestCase):
    def test_temperatura_fuera_de_rango(self):
        for t in (-0.1, 2.1):
            with self.assertRaises(ValidationError):
                GenerationParams(temperature=t)
        GenerationParams(temperature=0), GenerationParams(temperature=2)

    def test_mensaje_invalido(self):
        with self.assertRaises(ValidationError):
            ChatMessage(role="robot", content="x")
        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="")


class TestAnthropic(unittest.TestCase):
    def test_no_envia_temperature_y_separa_system(self):
        with patch("cliente_anthropic.settings") as s:
            s.anthropic_api_key.get_secret_value.return_value = "k"
            s.anthropic_model = "claude-haiku-5-5"
            op = AnthropicClient()._opciones(MSG, GenerationParams(temperature=1.5))
        self.assertNotIn("temperature", op)
        self.assertEqual(op["system"], "s")
        self.assertEqual([m["role"] for m in op["messages"]], ["user"])


class TestReintentos(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        p = patch("fabrica.asyncio.sleep", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    async def test_reintenta_y_se_recupera(self):
        c = Falso(fallos=2, error=_error_red())
        self.assertEqual((await generar_con_reintentos(c, MSG, PARAMS)).content, "ok")
        self.assertEqual(c.llamadas, 3)

    async def test_agota_intentos_con_error_controlado(self):
        with self.assertRaises(LLMError):
            await generar_con_reintentos(Falso(fallos=9, error=_error_red()), MSG, PARAMS)

    async def test_error_permanente_no_reintenta(self):
        resp = httpx.Response(401, request=httpx.Request("POST", "http://x"))
        c = Falso(fallos=9, error=anthropic.AuthenticationError("mala", response=resp, body=None))
        with self.assertRaises(LLMError):
            await generar_con_reintentos(c, MSG, PARAMS)
        self.assertEqual(c.llamadas, 1)

    async def test_streaming_entrega_fragmentos(self):
        self.assertEqual([f async for f in stream_con_reintentos(Falso(), MSG, PARAMS)], ["a", "b"])

    async def test_streaming_reintenta_antes_del_primer_fragmento(self):
        c = Falso(fallos=1, error=_error_red())
        self.assertEqual([f async for f in stream_con_reintentos(c, MSG, PARAMS)], ["a", "b"])

    async def test_timeout_es_temporal(self):
        class Lento(Falso):
            async def generate(self, messages, params):
                self.llamadas += 1
                await REAL_SLEEP(5)
        with self.assertRaises(LLMError):
            await generar_con_reintentos(Lento(), MSG, PARAMS, intentos=1, timeout=0.01)


class TestFabrica(unittest.TestCase):
    def test_falta_key_y_proveedor_desconocido(self):
        with patch.object(fabrica, "settings", Settings(_env_file=None, llm_provider="openai")):
            with self.assertRaises(LLMError):
                fabrica.crear_cliente()
        with patch.object(fabrica, "settings", Settings(_env_file=None, llm_provider="mock")):
            with self.assertRaises(LLMError):
                fabrica.crear_cliente()


if __name__ == "__main__":
    unittest.main()
