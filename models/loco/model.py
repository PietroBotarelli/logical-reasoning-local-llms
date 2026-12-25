"""Send reproducible requests to the local Ollama server."""

import json
import random
import sys
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
RETRY_DELAYS = (2, 5, 15, 30, 60)
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


def _generate(request):
    """Retry transient Ollama failures with the same encoded prompt and seed."""
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            with urlopen(request, timeout=300) as response:
                return json.load(response)["response"]
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
            if isinstance(error, HTTPError) and error.code not in RETRYABLE_STATUS:
                raise
            if attempt == len(RETRY_DELAYS):
                raise
            if isinstance(error, HTTPError):
                error.close()
            delay = RETRY_DELAYS[attempt]

            print(
                f"Ollama: {error}. Retry {attempt + 1}/{len(RETRY_DELAYS)} in {delay}s.",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)


class QA:
    """Use a separate seed sequence so dataset sampling cannot affect generation."""

    def __init__(self, model):
        self.tag = model
        self.rng = random.Random(1337)

    def infer_fact(self, prompts):
        answers = []
        for prompt in prompts:
            payload = {
                "model": self.tag,
                "prompt": prompt,
                "raw": False,
                "think": False,
                "stream": False,
                "options": {
                    "num_predict": 4,
                    "temperature": 1.0,
                    "top_k": 50,
                    "top_p": 1.0,
                    "repeat_penalty": 1.0,
                    "seed": self.rng.randrange(2**31),
                },
            }
            request = Request(
                OLLAMA_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            # Reproduce the prompt-plus-completion format expected by LoCo-LMs.
            answers.append(prompt + _generate(request))
        return answers
