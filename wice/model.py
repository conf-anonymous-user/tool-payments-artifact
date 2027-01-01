"""A model behind an OpenAI-compatible endpoint (vLLM in our runs)."""

import json
import os

import httpx
from openai import APIConnectionError, APITimeoutError, OpenAI

from wice.agent import Reply, ToolCall

BASE_URL = os.environ.get("WICE_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.environ.get("WICE_API_KEY", "local")
MAX_TOKENS = int(os.environ.get("WICE_MAX_TOKENS", "1024"))
# Model-specific request options, e.g. {"chat_template_kwargs": {"enable_thinking": false}}.
EXTRA_BODY = json.loads(os.environ.get("WICE_EXTRA_BODY", "{}"))
# A healthy stream sends tokens continuously; a longer silence means a dropped connection.
READ_TIMEOUT = float(os.environ.get("WICE_READ_TIMEOUT", "120"))
ATTEMPTS = int(os.environ.get("WICE_ATTEMPTS", "5"))


class OpenAIModel:
    def __init__(self, name: str, seed: int = 0, temperature: float = 0.0):
        self.name = name
        self.seed = seed
        self.temperature = temperature
        self.client = OpenAI(
            base_url=BASE_URL,
            api_key=API_KEY,
            timeout=httpx.Timeout(READ_TIMEOUT, connect=30),
            max_retries=3,
        )

    def chat(self, messages: list, tools: list) -> Reply:
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return self._chat(messages, tools)
            except (APITimeoutError, APIConnectionError, httpx.TransportError):
                if attempt == ATTEMPTS:
                    raise
        raise AssertionError("unreachable")

    def _chat(self, messages: list, tools: list) -> Reply:
        # Streaming keeps bytes flowing, so long generations outlast proxy idle timeouts.
        stream = self.client.chat.completions.create(
            model=self.name,
            messages=messages,
            tools=tools or None,
            temperature=self.temperature,
            seed=self.seed,
            max_tokens=MAX_TOKENS,
            extra_body=EXTRA_BODY or None,
            stream=True,
        )
        content = []
        reasoning = []
        calls = {}  # index -> [id, name parts, argument parts]
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                content.append(delta.content)
            # vLLM names the field reasoning_content or reasoning, depending on version.
            extra = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if extra:
                reasoning.append(extra)
            for c in delta.tool_calls or []:
                entry = calls.setdefault(c.index, ["", [], []])
                if c.id:
                    entry[0] = c.id
                if c.function and c.function.name:
                    entry[1].append(c.function.name)
                if c.function and c.function.arguments:
                    entry[2].append(c.function.arguments)
        tool_calls = [
            ToolCall(entry[0] or f"call_{i}", "".join(entry[1]), "".join(entry[2]))
            for i, entry in sorted(calls.items())
        ]
        return Reply("".join(content), tool_calls, "".join(reasoning))


def settings() -> dict:
    """The request settings, logged with every episode."""
    return {"max_tokens": MAX_TOKENS, "extra_body": EXTRA_BODY}
