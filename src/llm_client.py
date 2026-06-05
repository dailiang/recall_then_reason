import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
import openai
import os

_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(_env_path)

_client = openai.OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_API_BASE"),
)
MODEL = os.getenv("LLM_MODEL_NAME", "DeepSeek-R1-0528")

_THINK_RE = re.compile(
    r"<(?:think|thinking|reasoning|thought|scratchpad)>.*?</(?:think|thinking|reasoning|thought|scratchpad)>",
    re.DOTALL,
)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def _repair_json(raw: str) -> str:
    """Best-effort fixes for common malformed JSON from weak models."""
    raw = re.sub(r"```(?:json)?\s*", "", raw)
    raw = re.sub(r",\s*([}\]])", r"\1", raw)
    raw = re.sub(r"(?<![\\])\'", '"', raw)
    for wrong, right in [("True", "true"), ("False", "false"), ("None", "null")]:
        raw = raw.replace(wrong, right)
    return raw


def _try_parse(raw: str) -> dict | None:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _extract_json(text: str) -> dict:
    text = _strip_thinking(text)

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        result = _try_parse(fence_match.group(1))
        if result is not None:
            return result

    m = _JSON_RE.search(text)
    if not m:
        raise ValueError("No JSON object found in response")
    raw = m.group()

    result = _try_parse(raw)
    if result is not None:
        return result

    repaired = _repair_json(raw)
    result = _try_parse(repaired)
    if result is not None:
        return result

    # Last resort: find balanced brace pairs and try each as JSON
    for start in range(len(text)):
        if text[start] != '{':
            continue
        depth = 0
        in_str = False
        esc = False
        for end in range(start, len(text)):
            ch = text[end]
            if esc:
                esc = False
                continue
            if ch == '\\' and in_str:
                esc = True
                continue
            if ch == '"' and not esc:
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    candidate = text[start:end + 1]
                    result = _try_parse(candidate)
                    if result is not None:
                        return result
                    result = _try_parse(_repair_json(candidate))
                    if result is not None:
                        return result
                    break

    raise ValueError("Failed to extract valid JSON from response")


def call_llm(prompt: str, max_retries: int = 3, timeout: float = 120) -> dict:
    for attempt in range(1, max_retries + 1):
        try:
            resp = _client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=16384,
                timeout=timeout,
                stream=False,
            )
            raw = resp.choices[0].message.content or ""
            return _extract_json(raw)
        except Exception as e:
            print(f"  [attempt {attempt}/{max_retries}] {type(e).__name__}: {e}")
            if attempt == max_retries:
                raise
            time.sleep(2 * attempt)


def call_llm_parallel(prompt: str, n: int = 3) -> list[dict]:
    results = [None] * n
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = {pool.submit(call_llm, prompt): i for i in range(n)}
        for fut in as_completed(futures):
            idx = futures[fut]
            results[idx] = fut.result()
    return results