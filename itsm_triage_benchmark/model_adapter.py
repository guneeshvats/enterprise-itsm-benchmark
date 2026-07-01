"""
model_adapter.py — Unified interface for calling LLMs via ServiceNow AIDE platform.

Uses aide.call_llm() for external models (GPT-4, Claude, Gemini) and 
aide.predict() for internal models (nowllm_v1, llm_generic).

Reference: AIDE notebook documentation
"""

import os
import json
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from benchmark_utils import logger, RateLimiter


# ============================================================================
# Abstract base
# ============================================================================

class BaseLLMAdapter(ABC):
    """Base class for LLM adapters."""

    def __init__(self, model_name: str, temperature: float = 0.0, max_tokens: int = 512):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send a prompt and return the raw text response."""
        ...

    def __repr__(self):
        return f"{self.__class__.__name__}(model={self.model_name})"


# ============================================================================
# AIDE call_llm adapter — for external models (GPT, Claude, Gemini)
# ============================================================================

class AIDEExternalAdapter(BaseLLMAdapter):
    """
    Calls external LLMs through AIDE's call_llm() interface.

    Usage from AIDE notebook:
        from aide import AIDE, EVAL
        aide = AIDE()
        eval_obj = EVAL()
        eval_obj.models()  # list available models
        aide.call_llm(model="GPT4.1", payload={...})

    Each provider has its own payload format:
        - OpenAI (GPT4.1, GPT4o, o3-mini): messages with role/content blocks
        - Anthropic (Claude 3.5 Sonnet): messages with max_tokens/temperature
        - Google (Gemini 2.5 Pro): contents with role/parts
    """

    # Map friendly names to AIDE model identifiers (from eval.models() output)
    MODEL_REGISTRY = {
        # OpenAI models — use exact model_name from eval.models()
        "gpt-5.2": "gpt-5.2",
        "gpt-4.1": "gpt-4.1",
        "gpt-4.1-mini": "gpt-4.1-mini",
        "gpt-4.1-nano": "gpt-4.1-nano",
        "gpt-4o-mini": "gpt-4o-mini",
        "gpt4": "gpt4",
        "o3-mini": "o3-mini",
        "gpt-oss-120b": "gpt-oss-120b",
        # Anthropic models
        "claude-3.7-sonnet": "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
        "claude-sonnet-4.5": "claude-sonnet-4-5",
        "claude-small": "claude_small",
        # Google models
        "gemini-2.5-pro": "gemini-2.5-pro",
        "gemini-2.5-flash": "gemini-2.5-flash",
        "gemini-2.5-flash-lite": "gemini-2.5-flash-lite",
        "gemini-3-pro-preview": "gemini-3-pro-preview",
        # ServiceNow internal
        "apriel-1.6-15b": "Apriel-1.6-15b-Thinker",
        "apriel-guard": "Apriel-Guard",
    }

    OPENAI_MODELS = {"gpt-5.2", "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
                     "gpt-4o-mini", "gpt4", "o3-mini", "gpt-oss-120b"}
    ANTHROPIC_MODELS = {"us.anthropic.claude-3-7-sonnet-20250219-v1:0",
                        "claude-sonnet-4-5", "claude_small"}
    GEMINI_MODELS = {"gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite",
                     "gemini-3-pro-preview"}

    def __init__(self, model_name: str, aide_instance=None, **kwargs):
        super().__init__(model_name, **kwargs)
        self.aide = aide_instance
        self.aide_model_name = self.MODEL_REGISTRY.get(model_name, model_name)
        self._provider = self._detect_provider()
        logger.info(f"AIDE adapter: {model_name} -> {self.aide_model_name} (provider: {self._provider})")

    def _detect_provider(self) -> str:
        if self.aide_model_name in self.OPENAI_MODELS:
            return "openai"
        elif self.aide_model_name in self.ANTHROPIC_MODELS:
            return "anthropic"
        elif self.aide_model_name in self.GEMINI_MODELS:
            return "gemini"
        else:
            return "openai"  # default

    def _build_payload(self, system_prompt: str, user_prompt: str) -> dict:
        """Build provider-specific payload for aide.call_llm()."""

        if self._provider == "openai":
            # OpenAI format — simple messages with string content
            # Uses max_completion_tokens (not max_tokens) for GPT-5.2
            return {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": self.temperature,
                "max_completion_tokens": self.max_tokens,
                "stream": False,
            }

        elif self._provider == "anthropic":
            # Anthropic format — max_tokens/temperature at top, messages array
            return {
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"{system_prompt}\n\n{user_prompt}"}
                        ]
                    }
                ]
            }

        elif self._provider == "gemini":
            # Gemini format — contents with role/parts
            return {
                "contents": {
                    "role": "user",
                    "parts": [
                        {"text": f"{system_prompt}\n\n{user_prompt}"}
                    ]
                }
            }

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if self.aide is None:
            raise RuntimeError(
                "AIDE instance not provided. Initialize with: "
                "from aide import AIDE; aide = AIDE(); "
                "adapter = AIDEExternalAdapter('gpt-4.1', aide_instance=aide)"
            )
        payload = self._build_payload(system_prompt, user_prompt)
        response = self.aide.call_llm(model=self.aide_model_name, payload=payload)
        return self._extract_text(response)

    def _extract_text(self, response) -> str:
        """Extract the actual text content from AIDE call_llm response."""
        # If string, might be JSON-encoded response
        if isinstance(response, str):
            try:
                response = json.loads(response)
            except (json.JSONDecodeError, TypeError):
                return response.strip()

        if isinstance(response, dict):
            # OpenAI format: choices[0].message.content
            if "choices" in response:
                choices = response.get("choices", [])
                if isinstance(choices, list) and len(choices) > 0:
                    first = choices[0]
                    if isinstance(first, dict):
                        msg = first.get("message", {})
                        if isinstance(msg, dict):
                            content = msg.get("content", "")
                            if content:
                                return str(content).strip()
                        # fallback: text field
                        if "text" in first:
                            return str(first["text"]).strip()

            # Anthropic format: content[0].text
            if "content" in response and isinstance(response["content"], list):
                for block in response["content"]:
                    if isinstance(block, dict) and "text" in block:
                        return block["text"].strip()

            # Gemini format: candidates[0].content.parts[0].text
            if "candidates" in response:
                try:
                    return response["candidates"][0]["content"]["parts"][0]["text"].strip()
                except (KeyError, IndexError):
                    pass

            # Direct text/response fields
            if "text" in response:
                return str(response["text"]).strip()
            if "response" in response:
                return str(response["response"]).strip()
            if "message" in response:
                msg = response["message"]
                if isinstance(msg, dict):
                    return str(msg.get("content", "")).strip()

        return str(response).strip()


# ============================================================================
# AIDE predict adapter — for internal/Triton models
# ============================================================================

class AIDEPredictAdapter(BaseLLMAdapter):
    """
    Calls internal models via aide.predict() (nowllm_v1, llm_generic).

    Example:
        aide.predict(model="llm_generic",
                     prompt=json.dumps(json_prompt),
                     options=json.dumps(options),
                     request_metadata=json.dumps(metadata))
    """

    def __init__(self, model_name: str = "llm_generic", aide_instance=None,
                 environment: str = "dart_bwi", **kwargs):
        super().__init__(model_name, **kwargs)
        self.aide = aide_instance
        self.environment = environment

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if self.aide is None:
            raise RuntimeError("AIDE instance not provided.")

        json_prompt = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        options = {
            "max_tokens": self.max_tokens,
            "temperature": str(self.temperature),
            "response_format": {"type": "json_object"},
        }
        request_metadata = {"trace_id": f"benchmark_{int(time.time())}"}

        response = self.aide.predict(
            model=self.model_name,
            prompt=json.dumps(json_prompt),
            options=json.dumps(options),
            request_metadata=json.dumps(request_metadata),
        )

        if isinstance(response, str):
            return response.strip()
        if isinstance(response, dict) and "response" in response:
            return str(response["response"]).strip()
        return str(response).strip()


# ============================================================================
# Mock adapter
# ============================================================================

class MockAdapter(BaseLLMAdapter):
    """Returns plausible mock responses for testing without AIDE access."""

    MOCK_RESPONSES = {
        "categorization": '{"category": "Software", "subcategory": "Operating System"}',
        "priority_assignment": '{"priority": 3}',
        "assignment_group_routing": '{"assignment_group": "Service Desk"}',
        "response_generation": '{"response": "Thank you for reporting this issue. We have received your incident and a technician will investigate shortly."}',
    }

    def __init__(self, model_name: str = "mock-model", **kwargs):
        super().__init__(model_name, **kwargs)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        prompt_lower = system_prompt.lower()
        if "routing" in prompt_lower or "assignment group" in prompt_lower:
            task = "assignment_group_routing"
        elif "priority" in prompt_lower:
            task = "priority_assignment"
        elif "initial response" in prompt_lower or "writing an initial" in prompt_lower:
            task = "response_generation"
        elif "categorization" in prompt_lower or "category and subcategory" in prompt_lower:
            task = "categorization"
        else:
            task = "categorization"
        return self.MOCK_RESPONSES.get(task, '{"result": "mock response"}')


# ============================================================================
# Factory
# ============================================================================

def create_adapter(model_config: dict, aide_instance=None) -> BaseLLMAdapter:
    """Create an LLM adapter from config dict."""
    provider = model_config.get("provider", "mock")

    if provider == "aide_external":
        return AIDEExternalAdapter(
            model_name=model_config.get("name", "gpt-4.1"),
            aide_instance=aide_instance,
            temperature=model_config.get("temperature", 0.0),
            max_tokens=model_config.get("max_tokens", 512),
        )
    elif provider == "aide_predict":
        return AIDEPredictAdapter(
            model_name=model_config.get("name", "llm_generic"),
            aide_instance=aide_instance,
            environment=model_config.get("environment", "dart_bwi"),
            temperature=model_config.get("temperature", 0.0),
            max_tokens=model_config.get("max_tokens", 512),
        )
    elif provider == "mock":
        return MockAdapter(
            model_name=model_config.get("name", "mock-model"),
            temperature=model_config.get("temperature", 0.0),
            max_tokens=model_config.get("max_tokens", 512),
        )
    else:
        raise ValueError(f"Unknown provider: {provider}. Use: aide_external, aide_predict, or mock")


def create_all_adapters(config: dict, aide_instance=None) -> dict:
    """Create adapters for all enabled models in the config."""
    adapters = {}
    for mcfg in config.get("models", []):
        if not mcfg.get("enabled", True):
            continue
        name = mcfg["name"]
        try:
            adapters[name] = create_adapter(mcfg, aide_instance=aide_instance)
            logger.info(f"Created adapter: {adapters[name]}")
        except Exception as e:
            logger.warning(f"Could not create adapter for {name}: {e}")
    return adapters


def list_available_models(eval_instance=None):
    """List available external models from AIDE EVAL."""
    if eval_instance is None:
        logger.warning("No EVAL instance provided.")
        return None
    return eval_instance.models()