import os
import time
import warnings
import requests
import mock_llm

BASE_DELAY = 0.05
MOCK_API_KEY = "mock-key"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the mock or live API.

    Retries HTTP 429 responses up to three times. Returns the assistant's
    response text when the request succeeds with HTTP 200.
    """
    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        url = os.getenv("LLM_URL", LIVE_URL)
        api_key = os.getenv("OPENROUTER_API_KEY") or MOCK_API_KEY

        if not api_key:
            raise RuntimeError(
                "Live mode requires the OPENROUTER_API_KEY environment variable."
            )

        post_request = requests.post

    elif mode == "mock":
        url = mock_llm.URL
        api_key = os.getenv("OPENROUTER_API_KEY", MOCK_API_KEY)
        post_request = mock_llm.post

    else:
        raise ValueError(
            "Invalid LLM_MODE. Use 'mock' or 'live'."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(4):
        response = post_request(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            result = response.json()

            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The response was cut short because max_tokens was reached.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < 3:
                wait_time = BASE_DELAY * (2 ** attempt)
                time.sleep(wait_time)
                continue

            raise RuntimeError(
                "LLM request failed: HTTP 429 rate limit remained after 3 retries."
            )

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed: HTTP {response.status_code}. "
                f"Response: {response.text}"
            )

        raise RuntimeError(
            f"LLM request failed: HTTP {response.status_code}. "
            f"Response: {response.text}"
        )

