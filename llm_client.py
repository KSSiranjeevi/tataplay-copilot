"""llm_client.py -- a reliable client for a chat-completion API (Part D, task 1).

By default every call goes to the offline mock (mock_llm.post): no key, no network, no cost.
To use a real endpoint, set the environment variables BEFORE running (nothing is ever written in the code):
    LLM_MODE=live        switches call_llm to requests.post
    LLM_API_KEY=...      your key, read from the environment only
    LLM_URL=...          optional: the endpoint; by default the same address the mock imitates
"""

import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05          # seconds; the wait before retry number n is BASE_DELAY * 2**n
MAX_RETRIES = 3            # retries on rate limiting (429) only
MOCK_KEY = "mock-key"      # the mock accepts any non-empty text; this is NOT a real key

log = logging.getLogger("llm_client")

# Counters that the demonstrations read. reset_stats() sets them to zero.
stats = {"posts": 0, "rate_limited": 0, "recovered": 0, "last_finish_reason": None}


class LLMError(Exception):
    """Raised when the API answers with an error that retrying cannot fix (or retries ran out)."""

    def __init__(self, message, status_code=None):
        """Keep the error text and the HTTP status code (for example 401, 404 or 429) that caused it."""
        super().__init__(message)
        self.status_code = status_code


def reset_stats():
    """Set the call counters in `stats` back to zero (call it together with mock_llm.reset())."""
    stats.update({"posts": 0, "rate_limited": 0, "recovered": 0, "last_finish_reason": None})


def _live_mode():
    """Return True when the environment variable LLM_MODE is set to 'live'."""
    return os.environ.get("LLM_MODE", "").strip().lower() == "live"


def _build_headers(api_key):
    """Build the request headers. An empty key means NO Authorization header (used to show the 401 error)."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _build_payload(messages, temperature, max_tokens):
    """Build the JSON body: model, messages, temperature and max_tokens."""
    return {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}


def _post_function():
    """Return the function that sends the request: requests.post in live mode, mock_llm.post otherwise."""
    if _live_mode():
        import requests          # imported only when it is needed, so the offline mode has no extra requirement
        return lambda url, headers, json: requests.post(url, headers=headers, json=json, timeout=30)
    return lambda url, headers, json: mock_llm.post(url, headers=headers, json=json)


def _error_message(response):
    """Read the error text out of an API error response (falls back to the raw text)."""
    try:
        return response.json()["error"]["message"]
    except Exception:
        return getattr(response, "text", "no details")


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Send `messages` to the chat API and return the reply text.

    - 200: return the text (and note it in the log when finish_reason is "length": the reply was cut short).
    - 429: wait BASE_DELAY * 2**n seconds and retry, at most MAX_RETRIES times.
    - 400, 401, 404: raise LLMError at once, without retrying.
    `url` and `api_key` are optional overrides (the demonstrations use them to provoke errors).
    """
    live = _live_mode()
    if url is None:
        url = os.environ.get("LLM_URL", mock_llm.URL) if live else mock_llm.URL
    if api_key is None:
        api_key = os.environ.get("LLM_API_KEY", "") if live else MOCK_KEY
    headers = _build_headers(api_key)
    payload = _build_payload(messages, temperature, max_tokens)
    post = _post_function()

    had_429 = False
    for n in range(MAX_RETRIES + 1):
        stats["posts"] += 1
        response = post(url, headers, payload)
        status = response.status_code

        if status == 200:
            choice = response.json()["choices"][0]
            stats["last_finish_reason"] = choice.get("finish_reason")
            if choice.get("finish_reason") == "length":
                log.warning("Reply was cut short (finish_reason='length'); raise max_tokens if you need all of it.")
            if had_429:
                stats["recovered"] += 1
            return choice["message"]["content"]

        if status == 429:
            stats["rate_limited"] += 1
            had_429 = True
            if n == MAX_RETRIES:
                raise LLMError("Still rate limited after 3 retries.", 429)
            time.sleep(BASE_DELAY * 2 ** n)
            continue

        if status in (400, 401, 404):
            raise LLMError(f"HTTP {status}: {_error_message(response)}", status)
        raise LLMError(f"Unexpected HTTP status {status}: {_error_message(response)}", status)
