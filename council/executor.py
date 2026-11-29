"""Model executor — OpenRouter HTTPS client + OpenCode CLI backend.

Two backends, routed per model (`backend: openrouter | opencode`):
- openrouter: one HTTPS endpoint covers most free + paid models.
- opencode: shells out to `opencode run -m <provider/model>`. Auth is
  opencode's own business (its auth.json/env); the council never sees
  those keys. Any model opencode knows becomes a council mind.

Keys come from the environment via `model.api_key_env` — never logged,
never written to disk, never passed into the verifier sandbox.
"""
from __future__ import annotations

import json
import os
import posixpath
import random
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


class ExecutorError(Exception):
    """Raised when a model call can't be completed (missing key, HTTP
    error, timeout, malformed response). Never includes the key."""


@dataclass
class ExecutorResult:
    model_id: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0
    error: Optional[str] = None  # set when the call itself failed

    @property
    def ok(self) -> bool:
        return self.error is None

    def estimated_cost_usd(self, cost_per_1k_input: float,
                           cost_per_1k_output: float) -> float:
        return (self.prompt_tokens / 1000 * cost_per_1k_input
                + self.completion_tokens / 1000 * cost_per_1k_output)


def _api_key(model) -> str:
    key = os.environ.get(model.api_key_env)
    if not key:
        raise ExecutorError(
            f"model '{model.id}' needs env var {model.api_key_env} — "
            f"set it before running"
        )
    return key


def build_prompt(task_description: str, file_context: Dict[str, str]) -> str:
    """Assemble the bake-off prompt: task + target file contents + a
    unified-diff-only instruction so the harness can apply + verify."""
    parts = [
        f"TASK: {task_description}",
        "",
        "CONTEXT FILES (current contents):",
    ]
    for path, content in file_context.items():
        parts += [f"--- {path} ---", content, ""]
    parts += [
        "INSTRUCTIONS:",
        "Propose the change as a unified diff (git format, `--- a/...` / `+++ b/...`).",
        "Output ONLY the diff inside a ```diff fenced block, no explanation.",
        "If the task needs no change, output an empty diff block.",
    ]
    return "\n".join(parts)


_EXT_TO_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".go": "go",
    ".rs": "rust",
    ".sh": "bash",
    ".sql": "sql",
    ".html": "html",
    ".css": "css",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
}


def build_create_prompt(
    task_description: str,
    filename: str,
    multi_file: bool = False,
) -> str:
    """Assemble a greenfield prompt: the model writes whole file(s), not a
    diff. Adapts language hints from `filename` and supports multi-file
    scaffolding when `multi_file=True`."""
    ext = Path(filename).suffix.lower()
    lang = _EXT_TO_LANG.get(ext, "")
    fence = f"```{lang}" if lang else "```"

    if multi_file:
        return "\n".join([
            f"TASK: {task_description}",
            "",
            f"Write a complete, runnable implementation (entry file: {filename}).",
            "You may create multiple files (including tests or helper modules).",
            "For EACH file, output a header line `=== FILE: <relative/path> ===`",
            f"immediately followed by a fenced code block ({fence} ... ```).",
            "Rules:",
            "- Keep all paths relative (no leading `/` or `..`).",
            "- Code must parse/compile and run cleanly.",
            "- Output ONLY the file headers and fenced code blocks.",
        ])

    rules = [
        f"Write a complete, runnable file named {filename}.",
        "Rules:",
    ]
    if ext == ".py":
        rules.append("- Use only the Python standard library unless the task says otherwise.")
        rules.append("- The file must parse and import cleanly (it will be checked).")
    else:
        rules.append("- Keep dependencies minimal and ensure the file is valid and complete.")
    rules.append(
        f"- Output ONLY the file contents inside a single fenced code block "
        f"({fence} ... ```), no explanation before or after."
    )
    return "\n".join([f"TASK: {task_description}", "", *rules])


def build_review_prompt(task_description: str, filename: str, peer_code: str,
                        author_id: str) -> str:
    """Ask one model to REVIEW a peer's code as numbered corrections.
    The author must answer each one in the revise round — correct it or
    justify keeping it — so reviews become corrections, not ambiance."""
    return "\n".join([
        f"TASK: {task_description}",
        "",
        f"REVIEW a peer's solution ({filename}, written by {author_id}).",
        "Reply ONLY with a numbered list of concrete corrections:",
        "1. <file line or function> — <what is wrong> — <how to fix it>",
        "2. ...",
        "Rules: be specific and actionable. If something is good, say so in",
        "one line at the end under KEEP:. No code blocks, no rewrite —",
        "corrections only, the author applies them.",
        "",
        f"--- {author_id}'s {filename} ---",
        peer_code[:20000],
    ])


def build_critique_prompt(task_description: str, filename: str, code: str,
                          verifier_notes: str = "",
                          human_notes: str = "",
                          peer_reviews: str = "") -> str:
    """Assemble the revise round: the model gets a peer's code plus what
    the verifier said, and returns a better whole file."""
    parts = [
        f"TASK: {task_description}",
        "",
        f"A peer model wrote this {filename}. Improve it — fix bugs,",
        "handle edge cases, keep what works. Return the COMPLETE improved",
        "file, not a diff.",
        "",
        f"--- current {filename} ---",
        code[:20000],
        "",
        "First, answer every numbered correction from the peer review,",
        "one per line: `FIXED: <n>` or `KEPT: <n> because <reason>`.",
        "Then output the full file. A correction you silently ignore is",
        "a bug you chose to keep.",
        "",
    ]
    if verifier_notes:
        parts += ["VERIFIER SAID:", verifier_notes[:2000], ""]
    if peer_reviews:
        parts += ["PEER REVIEW SAID:", peer_reviews[:3000], ""]
    if human_notes:
        parts += ["THE HUMAN PLAYTESTED IT AND SAID:",
                  human_notes[:2000],
                  "Address every point. ", ""]
    parts += [
        "Output ONLY the full file inside a single ```python fenced block,",
        "no explanation before or after.",
    ]
    return "\n".join(parts)


def extract_code_block(text: str) -> Optional[str]:
    """Pull the first fenced code block out of a response. Prefers a
    ```python block, falls back to any fenced block. Returns None if the
    model chatted instead of writing code.

    Uses the original `text` for both the search and the slice so that
    Unicode characters with multi-byte UTF-8 encodings don't cause
    off-by-one mismatches between `text` and `text.lower()`."""
    for marker in ("```python", "```py", "```"):
        # Search case-insensitively in lowered copy, but slice from original.
        marker_lower = marker.lower()
        search_in = text.lower()
        start = search_in.find(marker_lower)
        if start == -1:
            continue
        body_start = start + len(marker)
        # Skip optional language tag remainder on the opening fence line.
        newline = text.find("\n", body_start)
        if newline == -1:
            continue
        content_start = newline + 1
        end = text.find("```", content_start)
        if end == -1:
            continue
        code = text[content_start:end].rstrip("\n")
        if code.strip():
            return code
    return None


_FILE_HEADER_RE = re.compile(
    r"^===\s*FILE:\s*(.+?)\s*===\s*$", re.MULTILINE
)
_FENCE_WITH_PATH_RE = re.compile(
    r"```(?:[a-zA-Z0-9_+-]+:)?([^\s`\n]*[/\\\.][^\s`\n]*)\s*\n(.*?)```",
    re.DOTALL,
)


def _safe_rel_path(raw: str) -> Optional[str]:
    """Normalize a model-emitted relative file path; reject escapes or absolute paths."""
    cleaned = raw.strip().strip("`'\"").replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        return None
    norm = posixpath.normpath(cleaned)
    if norm in ("", ".") or norm.startswith("..") or "/../" in norm:
        return None
    if len(norm) >= 2 and norm[1] == ":":  # Windows drive letter
        return None
    return norm


def extract_files(text: str, default_filename: str) -> Dict[str, str]:
    """Extract one or more files from a model response.

    Supports:
    1. `=== FILE: relative/path.py ===` headers followed by a fenced block.
    2. Fenced blocks with a path tag like ```` ```python:app.py ````.
    3. Single-file fallback via `extract_code_block(text)` -> `{default_filename: code}`.
    """
    files: Dict[str, str] = {}
    headers = list(_FILE_HEADER_RE.finditer(text))
    if headers:
        for idx, match in enumerate(headers):
            rel = _safe_rel_path(match.group(1))
            start = match.end()
            end = headers[idx + 1].start() if idx + 1 < len(headers) else len(text)
            chunk = text[start:end]
            code = extract_code_block(chunk)
            if rel and code:
                files[rel] = code
        if files:
            return files

    for match in _FENCE_WITH_PATH_RE.finditer(text):
        rel = _safe_rel_path(match.group(1))
        code = match.group(2).rstrip("\n")
        if rel and code.strip():
            files[rel] = code
    if files:
        return files

    single = extract_code_block(text)
    if single:
        safe_default = _safe_rel_path(Path(default_filename).name) or Path(default_filename).name
        return {safe_default: single}
    return {}


def extract_diff(text: str) -> Optional[str]:
    """Pull the first ```diff ... ``` block out of a response. Returns None
    if no fenced block exists (model chatted instead of diffing)."""
    search_in = text.lower()
    start_markers = ["```diff", "```patch", "```"]
    for marker in start_markers:
        start = search_in.find(marker.lower())
        if start == -1:
            continue
        body_start = start + len(marker)
        # Skip optional label remainder on the opening fence line.
        newline = text.find("\n", body_start)
        if newline == -1:
            continue
        content_start = newline + 1
        end = text.find("```", content_start)
        if end == -1:
            continue
        diff = text[content_start:end].strip()
        if diff:
            return diff
    stripped = text.strip()
    if stripped.startswith("--- ") or stripped.startswith("diff --git"):
        return stripped
    return None


TRANSIENT_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}
RETRY_DELAY_SECONDS = 5


def _is_transient(exc: BaseException) -> bool:
    """Whether a failed call is worth one retry: dropped connections,
    timeouts, rate limits, and provider 5xx. Auth/validation errors and
    malformed payloads fail fast instead."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_HTTP_CODES
    return isinstance(exc, (TimeoutError, OSError))


def call_model(model, prompt: str, timeout_seconds: int = 120,
               retries: int = 1,
               workdir: Optional[Path] = None,
               max_tokens: int = 4096) -> ExecutorResult:
    """Run one model call via the model's backend. Transient failures
    retry once; anything definitive fails fast.

    Backends: openrouter | openai_compatible (Groq, Ollama, OpenAI,
    Together, ...) | anthropic (native Messages API) | google (native
    GenerateContent API) | opencode (local CLI, owns its own auth).

    `max_tokens` defaults to 4096 for direct `call_model` calls; fan-outs
    (`safe_call`) default to 16384, and `model.max_output_tokens` overrides both.
    """
    effective_max_tokens = getattr(model, "max_output_tokens", None) or max_tokens
    backend = getattr(model, "backend", "openrouter")
    if backend == "opencode":
        return call_opencode(model, prompt, timeout_seconds, retries, workdir)
    if backend == "anthropic":
        return call_anthropic(model, prompt, timeout_seconds, retries, effective_max_tokens)
    if backend == "google":
        return call_google(model, prompt, timeout_seconds, retries, effective_max_tokens)
    return call_openrouter(model, prompt, timeout_seconds, retries, effective_max_tokens)


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff with jitter (attempt is 1-based after increment)."""
    base = RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
    return base + random.uniform(0, min(1.0, base * 0.25))


def _post_json(req: urllib.request.Request, model_id: str,
               timeout_seconds: int, retries: int):
    """POST with exponential backoff on transient failures. Returns the parsed
    payload. Non-transient HTTP errors raise ExecutorError with the
    provider's message (truncated)."""
    attempt = 0
    while True:
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                return json.load(resp)
        except Exception as exc:  # noqa: BLE001 — classified below
            transient = _is_transient(exc)
            if transient and attempt < retries:
                attempt += 1
                time.sleep(_backoff_delay(attempt))
                continue
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    detail = exc.read().decode()[:500]
                except Exception:
                    detail = ""
                raise ExecutorError(
                    f"model '{model_id}' HTTP {exc.code}: {detail or exc.reason}"
                    + (f" (after {attempt + 1} tries)" if attempt else "")
                ) from exc
            if isinstance(exc, TimeoutError):
                raise ExecutorError(
                    f"model '{model_id}' timed out after {timeout_seconds}s"
                    + (f" (after {attempt + 1} tries)" if attempt else "")
                ) from exc
            if isinstance(exc, OSError):
                raise ExecutorError(
                    f"model '{model_id}' request failed: {exc}"
                    + (f" (after {attempt + 1} tries)" if attempt else "")
                ) from exc
            raise


def call_openrouter(model, prompt: str, timeout_seconds: int = 120,
                    retries: int = 1,
                    max_tokens: int = 4096) -> ExecutorResult:
    """OpenAI-compatible chat completions (OpenRouter, Groq, Ollama,
    OpenAI, Together, ...). `model.endpoint` is the full completions URL,
    `model.id` the provider's model name, key from `api_key_env`."""
    from council.registry import ModelEntry  # local import: keeps module import-light

    assert isinstance(model, ModelEntry)
    key = _api_key(model)
    body = json.dumps({
        "model": model.id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }).encode()

    req = urllib.request.Request(
        model.endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "society-of-minds-council/0.1",
            "HTTP-Referer": "https://github.com/society-of-minds-council",
            "X-Title": "Society of Minds Council",
        },
        method="POST",
    )
    started = time.monotonic()
    payload = _post_json(req, model.id, timeout_seconds, retries)

    latency = time.monotonic() - started
    try:
        text = payload["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        preview = json.dumps(payload)[:300]
        raise ExecutorError(
            f"model '{model.id}' returned an unexpected response shape: {preview}"
        ) from exc
    usage = payload.get("usage", {}) or {}
    return ExecutorResult(
        model_id=model.id,
        text=text,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        latency_seconds=latency,
    )


def call_anthropic(model, prompt: str, timeout_seconds: int = 120,
                   retries: int = 1,
                   max_tokens: int = 4096) -> ExecutorResult:
    """Native Anthropic Messages API. `model.endpoint` is the messages URL
    (`https://api.anthropic.com/v1/messages`), `model.id` the Anthropic
    model name. `max_tokens` defaults to 4096 for bake-off outputs."""
    from council.registry import ModelEntry

    assert isinstance(model, ModelEntry)
    key = _api_key(model)
    body = json.dumps({
        "model": model.id,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        model.endpoint,
        data=body,
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "society-of-minds-council/0.1",
        },
        method="POST",
    )
    started = time.monotonic()
    payload = _post_json(req, model.id, timeout_seconds, retries)
    latency = time.monotonic() - started
    try:
        text = "".join(
            block.get("text", "") for block in payload["content"]
            if isinstance(block, dict) and block.get("type") == "text"
        )
        if not text:
            raise ValueError("no text blocks")
    except (KeyError, TypeError, ValueError) as exc:
        preview = json.dumps(payload)[:300]
        raise ExecutorError(
            f"model '{model.id}' returned an unexpected response shape: {preview}"
        ) from exc
    usage = payload.get("usage", {}) or {}
    return ExecutorResult(
        model_id=model.id,
        text=text,
        prompt_tokens=int(usage.get("input_tokens") or 0),
        completion_tokens=int(usage.get("output_tokens") or 0),
        latency_seconds=latency,
    )


def call_google(model, prompt: str, timeout_seconds: int = 120,
                retries: int = 1,
                max_tokens: int = 4096) -> ExecutorResult:
    """Native Google GenerateContent API. `model.endpoint` is the models
    base (`https://generativelanguage.googleapis.com/v1beta/models`);
    the key travels in the x-goog-api-key header, never the URL."""
    from council.registry import ModelEntry

    assert isinstance(model, ModelEntry)
    key = _api_key(model)
    url = f"{model.endpoint.rstrip('/')}/{model.id}:generateContent"
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "x-goog-api-key": key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "society-of-minds-council/0.1",
        },
        method="POST",
    )
    started = time.monotonic()
    payload = _post_json(req, model.id, timeout_seconds, retries)
    latency = time.monotonic() - started
    try:
        parts = payload["candidates"][0]["content"]["parts"]
        text = "".join(
            part.get("text", "") for part in parts if isinstance(part, dict))
        if not text:
            raise ValueError("no text parts")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        preview = json.dumps(payload)[:300]
        raise ExecutorError(
            f"model '{model.id}' returned an unexpected response shape: {preview}"
        ) from exc
    usage = payload.get("usageMetadata", {}) or {}
    return ExecutorResult(
        model_id=model.id,
        text=text,
        prompt_tokens=int(usage.get("promptTokenCount") or 0),
        completion_tokens=int(usage.get("candidatesTokenCount") or 0),
        latency_seconds=latency,
    )


def _collect_text_nodes(node, out: List[str]) -> None:
    """Best-effort harvest of assistant text from `opencode run --format
    json` events. Schema may drift across versions, so this gathers every
    string under text-ish keys instead of trusting one exact shape."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("text", "content", "message", "output", "result"):
                if isinstance(value, str) and value.strip():
                    out.append(value)
                else:
                    _collect_text_nodes(value, out)
            elif isinstance(value, (dict, list)):
                _collect_text_nodes(value, out)
    elif isinstance(node, list):
        for item in node:
            _collect_text_nodes(item, out)


def _parse_opencode_output(stdout: str) -> str:
    """Extract the agent's answer from `--format json` output. Falls back
    to raw stdout — fenced code blocks survive either way, which is all
    the harness strictly needs."""
    text = stdout.strip()
    if not text:
        return ""
    events: List[object] = []
    try:
        events.append(json.loads(text))
    except ValueError:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    if not events:
        return text  # not JSON at all — treat the whole thing as the answer
    found: List[str] = []
    for event in events:
        _collect_text_nodes(event, found)
    # Drop echoes of our own prompt (some formats repeat the input).
    found = [t for t in found if len(t) > 20]
    return "\n\n".join(found).strip() or text


def call_opencode(model, prompt: str, timeout_seconds: int = 180,
                  retries: int = 1,
                  workdir: Optional[Path] = None) -> ExecutorResult:
    """Run one prompt through `opencode run -m <provider/model>`.

    For opencode-backend entries, `model.endpoint` holds the opencode
    model id (`provider/model`); auth is opencode's own business.
    """
    from council.registry import ModelEntry

    assert isinstance(model, ModelEntry)
    if shutil.which("opencode") is None:
        raise ExecutorError(
            f"model '{model.id}' needs the opencode CLI on PATH "
            f"(backend: opencode) — install it or drop this mind"
        )
    opencode_model = (model.endpoint or "").strip()
    if not opencode_model or opencode_model.startswith("http"):
        raise ExecutorError(
            f"model '{model.id}' has backend opencode but no opencode model id "
            f"in `endpoint` (want `provider/model`, e.g. anthropic/claude-sonnet-4-5)"
        )
    cmd = ["opencode", "run", "--model", opencode_model, "--format", "json", prompt]
    started = time.monotonic()
    attempt = 0
    while True:
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            break
        except subprocess.TimeoutExpired as exc:
            if attempt < retries:
                attempt += 1
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            raise ExecutorError(
                f"model '{model.id}' (opencode) timed out after {timeout_seconds}s"
            ) from exc
        except OSError as exc:
            if attempt < retries:
                attempt += 1
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            raise ExecutorError(
                f"model '{model.id}' (opencode) failed to launch: {exc}") from exc
    latency = time.monotonic() - started
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "unknown error").strip()[:500]
        raise ExecutorError(f"model '{model.id}' (opencode) exited {proc.returncode}: {err}")
    text = _parse_opencode_output(proc.stdout or "")
    if not text:
        raise ExecutorError(
            f"model '{model.id}' (opencode) returned no usable text")
    return ExecutorResult(model_id=model.id, text=text, latency_seconds=latency)


def safe_call(model, prompt: str, timeout_seconds: int = 120,
              workdir: Optional[Path] = None,
              max_tokens: int = 16384) -> ExecutorResult:
    """Like `call_model` but returns a failed result instead of raising —
    the compare harness must record per-model failures, not abort."""
    started = time.monotonic()
    try:
        return call_model(model, prompt, timeout_seconds, workdir=workdir, max_tokens=max_tokens)
    except ExecutorError as exc:
        return ExecutorResult(model_id=model.id, text="", error=str(exc),
                              latency_seconds=time.monotonic() - started)
