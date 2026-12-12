"""OpenRouter client with retries and model fallback."""
import json
import re
import time

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
AUTO_FREE_MODEL = "openrouter/free"


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def list_free_models() -> list[str]:
    """Ask OpenRouter which models are free now. Falls back to its automatic free router."""
    try:
        resp = requests.get(OPENROUTER_MODELS_URL, timeout=15)
        resp.raise_for_status()
        models = resp.json().get("data", [])
    except (requests.RequestException, ValueError):
        return [AUTO_FREE_MODEL]
    free = set()
    for model in models:
        pricing = model.get("pricing") or {}
        try:
            if float(pricing["prompt"]) == 0 and float(pricing["completion"]) == 0:
                free.add(model["id"])
        except (KeyError, TypeError, ValueError):
            continue
    return [AUTO_FREE_MODEL] + sorted(free - {AUTO_FREE_MODEL})


def _call_once(api_key, model, messages, temperature, timeout) -> str:
    try:
        resp = requests.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": messages, "temperature": temperature},
            timeout=timeout,
        )
    except requests.RequestException as e:
        raise LLMError(f"network error: {type(e).__name__}") from e
    if resp.status_code != 200:
        raise LLMError(f"status {resp.status_code}: {resp.text[:300]}", resp.status_code)
    try:
        content = resp.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise LLMError("unexpected response format") from e
    if not content or not content.strip():
        raise LLMError("empty response")
    return content


def call_llm(api_key, models, messages, temperature=0.2, timeout=60, retries=2, parse=None, sleep=time.sleep):
    """Try each model in turn and return (result, model).

    `parse` turns the raw text into the result; if it raises ValueError the call is retried,
    so one malformed JSON reply does not fail the whole analysis.
    """
    last_error = "no models given"
    for model in models:
        for attempt in range(1, retries + 1):
            try:
                text = _call_once(api_key, model, messages, temperature, timeout)
                return (parse(text) if parse else text), model
            except LLMError as e:
                if e.status == 401:
                    raise LLMError("OpenRouter rejected the API key.", 401) from e
                last_error = f"[{model}] {e}"
                if e.status in (400, 404):
                    break  # retrying the same model will not help
            except ValueError as e:
                last_error = f"[{model}] {e}"
            if attempt < retries:
                sleep(1.2 * attempt)
    raise LLMError(f"All models failed. Last error: {last_error}")


def parse_json_object(raw: str) -> dict:
    """Read the first JSON object in a reply, ignoring code fences or text around it."""
    for match in re.finditer(r"\{", raw):
        try:
            value, _ = json.JSONDecoder().raw_decode(raw[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("model did not return a JSON object")
