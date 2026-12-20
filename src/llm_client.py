"""Thin LLM wrapper (Google Gemini free tier by default). Key comes from the environment only."""
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "gemini-2.5-flash"   # override with GEMINI_MODEL; check current free-tier models


class LLMError(Exception):
    """Generic LLM failure (message is safe to show to users)."""


class MissingAPIKeyError(LLMError):
    pass


class RateLimitError(LLMError):
    pass


class AgentParseError(Exception):
    """An agent reply could not be parsed into the expected structure."""


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        """Return the model's raw text reply (expected to be JSON)."""


def extract_json(text: str) -> Dict[str, Any]:
    """Parse a JSON object from a reply, tolerating ```json fences and stray prose."""
    if not text or not text.strip():
        raise AgentParseError("Empty reply from model.")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise AgentParseError("No JSON object found in model reply.")
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise AgentParseError("Model reply contained invalid JSON.") from exc
    if not isinstance(data, dict):
        raise AgentParseError("Model reply JSON is not an object.")
    return data


class GeminiClient(BaseLLMClient):
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, max_retries: int = 2):
        self._api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self._api_key:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your free Gemini API key.")
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.max_retries = max_retries
        try:
            from google import genai
            self._client = genai.Client(api_key=self._api_key)
        except Exception as exc:
            raise LLMError("Could not initialise the Gemini client (is google-genai installed?).") from exc

    def _safe(self, message: str) -> str:
        return message.replace(self._api_key, "***")

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        from google.genai import types
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=0.0, response_mime_type="application/json")
        for attempt in range(self.max_retries + 1):
            try:
                reply = self._client.models.generate_content(
                    model=self.model, contents=prompt, config=config)
                if not reply.text:
                    raise LLMError("The model returned an empty reply.")
                return reply.text
            except LLMError:
                raise
            except Exception as exc:
                msg = self._safe(str(exc)).lower()
                logger.warning("Gemini call failed (attempt %d): %s", attempt + 1, type(exc).__name__)
                if "429" in msg or "resource_exhausted" in msg or "quota" in msg:
                    if attempt < self.max_retries:
                        time.sleep(2 ** (attempt + 1))
                        continue
                    raise RateLimitError("Gemini rate limit reached. Wait a minute and try again.") from None
                if "api key" in msg or "401" in msg or "403" in msg or "permission" in msg:
                    raise LLMError("Gemini rejected the API key. Check GEMINI_API_KEY.") from None
                raise LLMError("The Gemini API request failed. Please try again.") from None
        raise LLMError("The Gemini API request failed.")
