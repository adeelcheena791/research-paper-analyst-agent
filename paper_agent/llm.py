"""Client for OpenAI-compatible chat APIs, with automatic fallback between services.

Order: a custom service if LLM_BASE_URL is set, then Google Gemini if GEMINI_API_KEY is set,
then Kilo's free models, which need no key but are slower.
"""
import json
import logging
import os
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import NamedTuple

import requests

log = logging.getLogger("paper_analyst.llm")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
KILO_URL = "https://api.kilo.ai/api/gateway"


class Target(NamedTuple):
    model: str
    base_url: str
    api_key: str = ""

    def __str__(self) -> str:
        return self.model


def configured_targets(env=os.environ) -> list[Target]:
    targets = []
    if env.get("LLM_BASE_URL"):
        models = [m.strip() for m in env.get("LLM_MODELS", "").split(",") if m.strip()]
        targets += [Target(m, env["LLM_BASE_URL"].rstrip("/"), env.get("LLM_API_KEY", "")) for m in models]
    if env.get("GEMINI_API_KEY"):
        key = env["GEMINI_API_KEY"].strip()
        targets += [Target(m, GEMINI_URL, key) for m in ("gemini-flash-latest", "gemini-flash-lite-latest")]
    free = ("nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3.5-lightning:free", "kilo-auto/free")
    return targets + [Target(m, KILO_URL) for m in free]


TARGETS = configured_targets()


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _call_once(target: Target, messages: list[dict], temperature: float, timeout: float) -> str:
    headers = {"Authorization": f"Bearer {target.api_key}"} if target.api_key else {}
    try:
        resp = requests.post(
            f"{target.base_url}/chat/completions", headers=headers, timeout=timeout,
            json={"model": target.model, "messages": messages, "temperature": temperature},
        )
    except requests.RequestException as e:
        raise LLMError(f"network error: {type(e).__name__}") from e
    if resp.status_code != 200:
        raise LLMError(f"status {resp.status_code}: {resp.text[:200]}", resp.status_code)
    try:
        content = resp.json()["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise LLMError("unexpected response format") from e
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if not content:
        raise LLMError("empty response")
    return content


def call_llm(messages, temperature=0.2, timeout=90, parse=None, targets=None, rounds=2, patience=15,
             sleep=time.sleep):
    """Return (result, model) from the first model that gives a usable reply.

    Models start in order. The next one starts when the previous one fails, or when nothing has
    answered within `patience` seconds, so one slow model cannot hold everybody up.
    `parse` turns the text into the result; a ValueError from it counts as a failed reply.
    """
    targets = targets or TARGETS
    last_error = "no AI service configured"

    def attempt(target):
        text = _call_once(target, messages, temperature, timeout)
        return parse(text) if parse else text

    for round_number in range(rounds):
        if round_number:
            sleep(5)
        pool = ThreadPoolExecutor(max_workers=len(targets))
        waiting = list(targets)
        running = {}
        try:
            while waiting or running:
                if waiting:
                    target = waiting.pop(0)
                    running[pool.submit(attempt, target)] = target
                done, _ = wait(running, timeout=patience if waiting else None, return_when=FIRST_COMPLETED)
                for job in done:
                    target = running.pop(job)
                    try:
                        return job.result(), str(target)
                    except (LLMError, ValueError) as e:
                        last_error = f"{target}: {e}"
                        log.warning("AI call failed: %s", last_error)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    raise LLMError(f"Every AI model is busy or failed. ({last_error})")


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
