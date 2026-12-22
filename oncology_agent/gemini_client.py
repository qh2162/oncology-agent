"""Minimal Gemini generateContent client with function-calling support.

The API key is read from the $GEMINI_API_KEY environment variable and
sent as the x-goog-api-key header. The key is never logged or printed.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

HOST = "generativelanguage.googleapis.com"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):  # noqa: D102
        raise RuntimeError("redirect refused, verify the endpoint")


class GeminiClient:
    """Thin generateContent client; key from $GEMINI_API_KEY only."""

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.3):
        self.model = model
        self.temperature = temperature

    def generate(self, contents: list, tools: list | None = None,
                 system_instruction: str | None = None) -> dict:
        """One generateContent call. Returns the model's content dict
        ({"role": "model", "parts": [...]}) verbatim, so thought signatures
        on functionCall parts are preserved when echoed back."""
        body: dict = {
            "contents": contents,
            "generationConfig": {"temperature": self.temperature},
        }
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if tools:
            body["tools"] = [{"functionDeclarations": tools}]
            body["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}

        url = f"https://{HOST}/v1beta/models/{self.model}:generateContent"
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self._authorize(request)
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(request, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"Gemini HTTP {e.code}: {detail}") from e
        try:
            return data["candidates"][0]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"Unexpected Gemini response: {json.dumps(data)[:500]}") from e

    @staticmethod
    def _authorize(request: urllib.request.Request) -> None:
        env_key = os.environ.get("GEMINI_API_KEY")
        if not env_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set")
        request.add_header("x-goog-api-key", env_key)
