"""
utils.py — Shared helper functions for the benchmark.
"""

import yaml
import json
import os
import time
import logging
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the benchmark logger."""
    logger = logging.getLogger("itsm_benchmark")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s — %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


logger = setup_logging()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_json(data: Any, path: str) -> None:
    """Save data as pretty-printed JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"Saved JSON → {path}")


def load_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def ensure_dir(path: str) -> str:
    """Create directory if it doesn't exist and return the path."""
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------

class RateLimiter:
    """Simple token-bucket rate limiter."""

    def __init__(self, requests_per_minute: int = 60):
        self.interval = 60.0 / requests_per_minute
        self._last_call = 0.0

    def wait(self):
        now = time.time()
        elapsed = now - self._last_call
        if elapsed < self.interval:
            time.sleep(self.interval - elapsed)
        self._last_call = time.time()


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def extract_json_from_response(text: str) -> Optional[Dict]:
    """
    Try to extract a task JSON object from an LLM response string.
    Handles: markdown code fences, bare JSON, and full API response strings.
    """
    import re

    if not text or not isinstance(text, str):
        return None

    text = text.strip()

    # If the text looks like a full API response (has "choices"), extract content first
    if '"choices"' in text and '"message"' in text:
        try:
            api_resp = json.loads(text)
            if isinstance(api_resp, dict) and "choices" in api_resp:
                content = api_resp["choices"][0]["message"]["content"]
                text = str(content).strip()
        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
            pass

    # Try code-fenced JSON first
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try to find a small task JSON (category, priority, assignment_group, response)
    # Look for JSON objects that contain our expected keys
    for pattern in [
        r'\{[^{}]*"category"[^{}]*\}',
        r'\{[^{}]*"priority"[^{}]*\}',
        r'\{[^{}]*"assignment_group"[^{}]*\}',
        r'\{[^{}]*"response"[^{}]*\}',
    ]:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    # Fallback: try first JSON object found
    match = re.search(r"\{[^{}]+\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Last resort: try the whole string as JSON
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    return None