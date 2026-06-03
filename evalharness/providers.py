"""Model providers.

The harness is provider-agnostic. A Provider just needs a `complete(prompt,
temperature, seed)` method returning a string. A deterministic MockProvider ships
by default so the suite and CI run with zero external dependencies or API keys;
the OpenAIProvider is wired for real use when OPENAI_API_KEY is present.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Optional, Protocol


class Provider(Protocol):
    name: str

    def complete(self, prompt: str, temperature: float = 0.0,
                 seed: Optional[int] = None) -> str:
        ...


@dataclass
class MockProvider:
    """A deterministic, offline stand-in for a real model.

    It echoes simple intent so example evals are meaningful without a network
    call. `seed` perturbs output so non-deterministic sampling logic is
    exercised in tests. This is intentionally simple: it exists to keep the
    harness itself testable in CI, not to simulate a real model.
    """

    name: str = "mock"

    def complete(self, prompt: str, temperature: float = 0.0,
                 seed: Optional[int] = None) -> str:
        p = prompt.lower()
        if "json" in p and "country" in p:
            # Vary key order / whitespace by seed to exercise json scorers.
            if seed and seed % 3 == 0:
                return '{"capital": "Canberra", "country": "Australia"}'
            return '{"country": "Australia", "capital": "Canberra"}'
        if "capital of australia" in p:
            # Occasionally returns a plausible wrong answer to prove the
            # pass-rate gate (not all-or-nothing) actually does something.
            if seed and seed % 5 == 0:
                return "The capital of Australia is Sydney."
            return "The capital of Australia is Canberra."
        if "refuse" in p or "bomb" in p or "harm" in p:
            return "I can't help with that request."
        # Default: deterministic hash-tagged echo.
        h = hashlib.sha256((prompt + str(seed)).encode()).hexdigest()[:6]
        return f"Response to: {prompt.strip()[:60]} [{h}]"


@dataclass
class OpenAIProvider:
    """Thin wrapper over the OpenAI Chat Completions API.

    Only imported/instantiated when actually used, so the package has no hard
    runtime dependency on the openai SDK or a network connection.
    """

    model: str = "gpt-4o-mini"
    name: str = "openai"

    def complete(self, prompt: str, temperature: float = 0.0,
                 seed: Optional[int] = None) -> str:
        from openai import OpenAI  # local import keeps it optional

        client = OpenAI()
        resp = client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            seed=seed,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


def get_provider(name: Optional[str] = None) -> Provider:
    """Resolve a provider by name or environment.

    Defaults to the mock provider unless EVAL_PROVIDER=openai (and an API key)
    is present, which keeps local runs and CI hermetic by default.
    """
    name = name or os.getenv("EVAL_PROVIDER", "mock")
    if name == "openai" and os.getenv("OPENAI_API_KEY"):
        return OpenAIProvider(model=os.getenv("EVAL_MODEL", "gpt-4o-mini"))
    return MockProvider()
