import unittest
from unittest.mock import patch

from pydantic import BaseModel

from src.llm_client import LLMClient


class _Output(BaseModel):
    value: str


class LLMClientRoutingTests(unittest.TestCase):
    def _client(self) -> LLMClient:
        client = LLMClient.__new__(LLMClient)
        client.gemini_client = object()
        client.groq_client = object()
        client.calls_made = 0
        return client

    def test_groq_is_primary_when_configured(self):
        client = self._client()
        expected = _Output(value="groq")

        with (
            patch("src.llm_client.settings.primary_llm_provider", "groq"),
            patch("src.llm_client.settings.max_llm_calls_per_run", 10),
            patch("src.llm_client.settings.llm_call_delay_sec", 0),
            patch.object(client, "_call_groq_structured", return_value=expected) as groq_call,
            patch.object(client, "_call_gemini_structured") as gemini_call,
        ):
            result = client.generate_structured("prompt", _Output)

        self.assertEqual(result, expected)
        groq_call.assert_called_once()
        gemini_call.assert_not_called()

    def test_gemini_is_used_after_groq_failure(self):
        client = self._client()
        expected = _Output(value="gemini")

        with (
            patch("src.llm_client.settings.primary_llm_provider", "groq"),
            patch("src.llm_client.settings.max_llm_calls_per_run", 10),
            patch("src.llm_client.settings.max_validation_retries", 0),
            patch("src.llm_client.settings.llm_call_delay_sec", 0),
            patch("src.llm_client.settings.primary_llm_model", "gemini-3.1-flash-lite"),
            patch.object(client, "_call_groq_structured", side_effect=RuntimeError("Groq unavailable")),
            patch.object(client, "_call_gemini_structured", return_value=expected) as gemini_call,
        ):
            result = client.generate_structured("prompt", _Output)

        self.assertEqual(result, expected)
        gemini_call.assert_called_once()
        self.assertEqual(gemini_call.call_args.kwargs["model_name"], "gemini-3.1-flash-lite")


if __name__ == "__main__":
    unittest.main()
