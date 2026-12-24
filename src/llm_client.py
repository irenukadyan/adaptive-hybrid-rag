"""
Module: llm_client.py
Purpose:
    Provides a vendor-agnostic HTTP client for OpenAI-compatible LLM endpoints (Groq, Azure,
    OpenAI, or self-hosted air-gapped vLLM / Ollama). Reads `base_url` and `api_key_env`
    solely from `configs/rag_config.json` with persistent TCP/TLS connection pooling and
    Exponential Backoff with Jitter for HTTP 429 resilience.
"""

import os
import time
import random
import requests
from dotenv import load_dotenv

load_dotenv()

class ResilientLLMClient:
    """Config-driven HTTP client with connection pooling and jittered exponential backoff."""

    def __init__(self, llm_cfg: dict, max_retries: int = 4):
        """
        Initializes the LLM client from the `llm_provider` block in `configs/rag_config.json`.

        Args:
            llm_cfg: Dictionary containing `base_url`, `api_key_env`, `fast_model`, and `reasoning_model`.
            max_retries: Maximum retry attempts on HTTP 429 or transient 5xx responses.
        """
        self.base_url = llm_cfg.get("base_url", "https://groq.com")
        self.api_key = os.environ.get(llm_cfg.get("api_key_env", "GROQ_API_KEY"), "local-no-key")
        self.max_retries = max_retries

        # Reuse underlying TCP/TLS connections across multi-turn queries and GraphRAG indexing
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        })

    def chat(self, messages: list[dict], model: str, json_mode: bool = False, max_tokens: int = 1500) -> str:
        """Executes a deterministic (`temperature=0`) chat completion request with retry protection."""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "reasoning_effort": "low"
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(self.base_url, json=payload, timeout=(5, 35))
                if resp.status_code == 200:
                    return resp.json()["choices"][0]["message"]["content"].strip()
                if resp.status_code in {429, 500, 502, 503}:
                    time.sleep((2 ** attempt) + random.uniform(0.1, 0.8))
                    continue
                raise RuntimeError(f"LLM API Error {resp.status_code}: {resp.text}")
            except requests.RequestException:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep((2 ** attempt) + random.uniform(0.1, 0.8))

        raise RuntimeError("Exceeded max_retries on LLM API call.")
