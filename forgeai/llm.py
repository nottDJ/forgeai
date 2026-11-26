"""Thin, backend-agnostic LLM client.

ForgeAI talks to any OpenAI-compatible endpoint, so the same code runs on:
  * Ollama            (FORGE_BASE_URL=http://localhost:11434/v1, FORGE_MODEL=qwen2.5:3b)
  * llama.cpp server  (FORGE_BASE_URL=http://localhost:8080/v1)
  * Groq free tier    (FORGE_BASE_URL=https://api.groq.com/openai/v1, FORGE_API_KEY=...)

Small open models are unreliable at structured output, so every JSON call goes
through: response_format=json -> tolerant parsing -> one repair retry -> caller
supplied default. Every call is counted against the run budget and cached on
disk (keyed on the full request) so re-runs are cheap and reproducible.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APITimeoutError, OpenAI


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cache_hits: int = 0
    replayed_tokens: int = 0
    replayed_seconds: float = 0.0
    by_stage: dict = field(default_factory=dict)

    def add(self, stage: str, p: int, c: int, s: float):
        self.calls += 1
        self.prompt_tokens += p
        self.completion_tokens += c
        self.seconds += s
        st = self.by_stage.setdefault(stage, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0})
        st["calls"] += 1
        st["prompt_tokens"] += p
        st["completion_tokens"] += c
        st["seconds"] = round(st["seconds"] + s, 2)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self):
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "replayed_tokens": self.replayed_tokens,
            "replayed_seconds": round(self.replayed_seconds, 1),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "seconds": round(self.seconds, 1),
            "by_stage": self.by_stage,
        }


class LLM:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 cache_dir: str | None = None, token_budget: int | None = None, max_tokens: int = 700,
                 timeout: float = 600):
        self.base_url = base_url or os.getenv("FORGE_BASE_URL", "http://localhost:11434/v1")
        self.model = model or os.getenv("FORGE_MODEL", "qwen2.5:3b")
        self.client = OpenAI(base_url=self.base_url, api_key=api_key or os.getenv("FORGE_API_KEY", "not-needed"),
                             timeout=timeout, max_retries=2)
        self.cache_dir = Path(cache_dir or os.getenv("FORGE_CACHE", ".forge_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.usage = Usage()
        self.token_budget = token_budget
        self.max_tokens = max_tokens

    # ------------------------------------------------------------------ core
    def _key(self, payload: dict) -> Path:
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
        return self.cache_dir / f"{h}.json"

    def chat(self, messages: list[dict], *, stage: str = "misc", temperature: float = 0.0,
             json_mode: bool = False, max_tokens: int | None = None, seed: int = 7) -> str:
        if self.token_budget and self.usage.total_tokens >= self.token_budget:
            raise BudgetExceeded(f"token budget {self.token_budget} exhausted")
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "json": json_mode, "max_tokens": max_tokens or self.max_tokens, "seed": seed}
        path = self._key(payload)
        if path.exists():
            cached = json.loads(path.read_text())
            self.usage.cache_hits += 1
            self.usage.replayed_tokens += cached.get("prompt_tokens", 0) + cached.get("completion_tokens", 0)
            self.usage.replayed_seconds += cached.get("seconds", 0.0)
            return cached["content"]
        kwargs: dict[str, Any] = dict(model=self.model, messages=messages, temperature=temperature,
                                      max_tokens=max_tokens or self.max_tokens, seed=seed)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.time()
        for attempt in range(8):  # survive a restarting local server (OOM, laptop sleep) instead of losing the run
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except (APIConnectionError, APITimeoutError):
                if attempt == 7:
                    raise
                time.sleep(15 * (attempt + 1))
        dt = time.time() - t0
        content = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        p = getattr(u, "prompt_tokens", 0) or _approx_tokens(messages)
        c = getattr(u, "completion_tokens", 0) or len(content) // 4
        self.usage.add(stage, p, c, dt)
        path.write_text(json.dumps({"content": content, "stage": stage, "prompt_tokens": p,
                                    "completion_tokens": c, "seconds": round(dt, 2), "model": self.model}))
        return content

    def json(self, messages: list[dict], *, stage: str = "misc", default: Any = None,
             temperature: float = 0.0, max_tokens: int | None = None, required: list[str] | None = None) -> Any:
        """Ask for JSON; parse tolerantly; one repair attempt; fall back to default."""
        raw = self.chat(messages, stage=stage, temperature=temperature, json_mode=True, max_tokens=max_tokens)
        data = parse_json(raw)
        if data is not None and _has_keys(data, required):
            return data
        repair = messages + [
            {"role": "assistant", "content": raw[:2000]},
            {"role": "user", "content": "That was not valid JSON with the required keys"
             + (f" {required}" if required else "") + ". Reply again with ONLY the corrected JSON object."},
        ]
        raw2 = self.chat(repair, stage=stage + ":repair", temperature=0.0, json_mode=True, max_tokens=max_tokens)
        data = parse_json(raw2)
        if data is not None and _has_keys(data, required):
            return data
        return default


def _has_keys(data: Any, required: list[str] | None) -> bool:
    if not required:
        return True
    return isinstance(data, dict) and all(k in data for k in required)


def _approx_tokens(messages: list[dict]) -> int:
    return sum(len(m.get("content", "")) for m in messages) // 4


def parse_json(text: str) -> Any:
    """Tolerant JSON extraction: strips code fences, finds the outermost object/array."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        s, e = t.find(open_c), t.rfind(close_c)
        if s != -1 and e > s:
            chunk = t[s:e + 1]
            for candidate in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
                try:
                    return json.loads(candidate)
                except Exception:
                    continue
    return None


def load_prompt(name: str, **kw) -> str:
    """Prompts live in forgeai/prompts/*.md so they are versioned and reviewable."""
    text = (Path(__file__).parent / "prompts" / f"{name}.md").read_text()
    for k, v in kw.items():
        text = text.replace("{{" + k + "}}", v if isinstance(v, str) else json.dumps(v, indent=1))
    return text
