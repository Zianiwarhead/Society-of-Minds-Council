"""Bake-off harness — same prompt to N models, verify each in isolation.

Safety: the working tree is never touched. Each model's diff is applied
to a temp copy of the project (`git apply`), and the verifier runs there.
A model that chats instead of diffing is recorded as NO_DIFF — not a
verifier failure, just a non-applicable answer.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from council import executor as _executor
from council import ratelimit as _ratelimit
from council.config import CouncilConfig
from council.registry import ModelEntry
from council.task import Task
from council.verifier import run_verifier

MAX_CONTEXT_FILES = 20
MAX_TOTAL_CONTEXT_CHARS = 400000


@dataclass
class CompareRow:
    model_id: str
    cost_tier: str
    call_ok: bool
    diff_found: bool
    verifier_pass: Optional[bool]  # None when not applicable (no diff / call failed)
    verify_error: bool = False
    latency_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    est_cost_usd: float = 0.0
    error: Optional[str] = None

    @property
    def verdict(self) -> str:
        if not self.call_ok:
            return "CALL_FAIL"
        if not self.diff_found:
            return "NO_DIFF"
        if self.verify_error:
            return "VERIFY_ERROR"
        return "PASS" if self.verifier_pass else "FAIL"


def context_budget_for(model: ModelEntry) -> int:
    """Estimate a safe character budget for prompt context given the model's
    context_window (in tokens). Reserves 30% for instructions + output."""
    if not model.context_window or model.context_window <= 0:
        return MAX_TOTAL_CONTEXT_CHARS
    # ~3.5 chars per token, 70% available for context files
    estimated = int(model.context_window * 3.5 * 0.7)
    return max(2000, min(MAX_TOTAL_CONTEXT_CHARS, estimated))


def collect_context(
    task: Task,
    project_dir: Path,
    max_chars: int = MAX_TOTAL_CONTEXT_CHARS,
) -> Dict[str, str]:
    """Read target files for prompt context. Missing/unreadable files are
    skipped — a thinner prompt beats a crashed harness."""
    context: Dict[str, str] = {}
    total = 0
    for raw in task.target_paths[:MAX_CONTEXT_FILES]:
        p = Path(raw)
        if not p.is_absolute():
            p = project_dir / p
        if not p.is_file():
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        try:
            rel = str(p.relative_to(project_dir))
        except ValueError:
            rel = p.name
        budget = max_chars - total
        if budget <= 0:
            break
        context[rel] = text[:budget]
        total += len(context[rel])
    return context


def _slug(model_id: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in model_id)


def _normalize_diff_paths(diff: str) -> str:
    """Rewrite `---`/`+++` header paths with forward slashes. Models on a
    Windows-flavored streak emit `a/council\\task.py`; git apply won't
    resolve that to `council/task.py`. Body lines are left untouched."""
    out = []
    for line in diff.splitlines():
        if line.startswith(("--- ", "+++ ")) and "\\" in line:
            out.append(line.replace("\\", "/"))
        else:
            out.append(line)
    return "\n".join(out)


def _apply_diff(workdir: Path, diff: str) -> Optional[str]:
    """Apply a unified diff inside workdir. Returns None on success, else
    the error output (model produced a non-applicable diff).

    Tolerant by design: models miscount hunk headers constantly, so a
    strict apply is retried with `git apply --recount` (recompute counts
    from the hunk body). A diff whose *content* doesn't match the file is
    still a FAIL — and correctly so.
    """
    if shutil.which("git") is None:
        return "git not found on PATH — cannot apply diff"
    diff = _normalize_diff_paths(diff)
    if not diff.endswith("\n"):
        # Model outputs often drop the trailing newline; git apply
        # rejects the hunk as corrupt without it.
        diff += "\n"
    attempts = [
        ["git", "apply", "--whitespace=fix", "-"],
        ["git", "apply", "--whitespace=fix", "--recount", "-"],
    ]
    err = "git apply failed"
    for cmd in attempts:
        proc = subprocess.run(
            cmd,
            input=diff,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            return None
        err = (proc.stderr or proc.stdout or "git apply failed").strip()[:500]
    return err


@dataclass
class CompareReport:
    compare_id: str
    task_description: str
    rows: List[CompareRow] = field(default_factory=list)
    raw_responses: Dict[str, str] = field(default_factory=dict)
    codes: Dict[str, str] = field(default_factory=dict)  # latest verified code per model


_COPY_IGNORE_NAMES = (
    ".git", ".council", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".tox", ".venv", "venv", "node_modules", "dist", "build",
)


def _git_ls_files(project_dir: Path) -> Optional[List[str]]:
    """Return tracked + untracked non-ignored relative paths if `project_dir`
    is a git repo, or None to fall back to directory traversal."""
    if not (project_dir / ".git").exists() or shutil.which("git") is None:
        return None
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=project_dir,
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    raw = proc.stdout.decode("utf-8", errors="replace")
    return [p for p in raw.split("\0") if p and not p.startswith(".council/")]


def _fresh_copy(project_dir: Path) -> Path:
    """Copy the project (respecting .gitignore when inside a git repo, and
    skipping VCS/caches/venvs otherwise) into a temp dir. Working tree is
    never touched."""
    tmpdir = Path(tempfile.mkdtemp(prefix="council-compare-"))
    git_files = _git_ls_files(project_dir)
    if git_files is not None:
        for rel in git_files:
            src = project_dir / rel
            if not src.is_file():
                continue
            dest = tmpdir / rel
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
            except OSError:
                continue
        return tmpdir

    for item in project_dir.iterdir():
        if item.name in _COPY_IGNORE_NAMES:
            continue
        dest = tmpdir / item.name
        try:
            if item.is_dir():
                shutil.copytree(item, dest, ignore=shutil.ignore_patterns(
                    *_COPY_IGNORE_NAMES))
            else:
                shutil.copy2(item, dest)
        except OSError:
            continue
    return tmpdir


def _verify_create_result(model: ModelEntry, res, filename: str,
                          project_dir: Path, config: CouncilConfig) -> CompareRow:
    if not res.ok:
        return CompareRow(
            model.id, model.cost_tier, False, False, None, error=res.error)
    files = _executor.extract_files(res.text, filename)
    if not files:
        return CompareRow(
            model.id, model.cost_tier, True, False, None,
            latency_seconds=res.latency_seconds,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            est_cost_usd=res.estimated_cost_usd(
                model.cost_per_1k_input, model.cost_per_1k_output))
    tmpdir = _fresh_copy(project_dir)
    try:
        for rel_path, content in files.items():
            target = (tmpdir / rel_path).resolve()
            if tmpdir.resolve() not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                content if content.endswith("\n") else content + "\n",
                encoding="utf-8",
            )
        workdir = ((tmpdir / config.working_dir).resolve()
                   if config.working_dir != "." else tmpdir)
        vreport = run_verifier(config, workdir)
        failing = vreport.failing_step()
        err = None
        if failing is not None:
            err = (failing.stderr or failing.stdout or failing.error or "")[:300]
        return CompareRow(
            model.id, model.cost_tier, True, True, vreport.overall_pass,
            verify_error=vreport.verify_error,
            latency_seconds=res.latency_seconds,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            est_cost_usd=res.estimated_cost_usd(
                model.cost_per_1k_input, model.cost_per_1k_output),
            error=err or None)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def run_create(models: List[ModelEntry], filename: str, task_description: str,
               project_dir: Path, config: CouncilConfig, prompt: str,
               timeout_seconds: int = 180,
               max_workers: int = 4,
               on_progress: Optional[Callable[[str], None]] = None,
               first_pass: bool = False) -> CompareReport:
    """Greenfield bake-off: each model writes whole file(s). Saved into
    an isolated temp copy of the project and verified there."""
    compare_id = (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                  + "-" + uuid.uuid4().hex[:6])
    report = CompareReport(compare_id=compare_id, task_description=task_description)
    workers = max(1, min(len(models), max_workers))
    total = len(models)

    def _call(m: ModelEntry):
        with _ratelimit.get_limiter().slot(m):
            return m, _executor.safe_call(m, prompt, timeout_seconds,
                                          workdir=project_dir)

    rows_by_id: Dict[str, CompareRow] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_call, m): m for m in models}
        done_count = 0
        for fut in as_completed(futures):
            model, res = fut.result()
            done_count += 1
            report.raw_responses[model.id] = res.text if res.ok else ""
            row = _verify_create_result(model, res, filename, project_dir, config)
            rows_by_id[model.id] = row
            if on_progress:
                on_progress(f"  [{done_count}/{total}] {model.id} -> {row.verdict} ({res.latency_seconds:.1f}s)")
            if first_pass and row.verdict == "PASS":
                for pending in futures:
                    pending.cancel()
                break

    for model in models:
        if model.id in rows_by_id:
            report.rows.append(rows_by_id[model.id])
    return report


def _verify_diff_result(model: ModelEntry, res, project_dir: Path,
                        config: CouncilConfig) -> CompareRow:
    if not res.ok:
        return CompareRow(
            model.id, model.cost_tier, False, False, None, error=res.error)
    diff = _executor.extract_diff(res.text)
    if not diff:
        return CompareRow(
            model.id, model.cost_tier, True, False, None,
            latency_seconds=res.latency_seconds,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            est_cost_usd=res.estimated_cost_usd(
                model.cost_per_1k_input, model.cost_per_1k_output))
    tmpdir = _fresh_copy(project_dir)
    try:
        apply_err = _apply_diff(tmpdir, diff)
        if apply_err is not None:
            return CompareRow(
                model.id, model.cost_tier, True, True, False,
                latency_seconds=res.latency_seconds,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                est_cost_usd=res.estimated_cost_usd(
                    model.cost_per_1k_input, model.cost_per_1k_output),
                error=f"diff did not apply: {apply_err}")
        workdir = (tmpdir / config.working_dir).resolve() if config.working_dir != "." else tmpdir
        vreport = run_verifier(config, workdir)
        failing = vreport.failing_step()
        err = None
        if failing is not None:
            err = (failing.stderr or failing.stdout or failing.error or "")[:300]
        return CompareRow(
            model.id, model.cost_tier, True, True, vreport.overall_pass,
            verify_error=vreport.verify_error,
            latency_seconds=res.latency_seconds,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            est_cost_usd=res.estimated_cost_usd(
                model.cost_per_1k_input, model.cost_per_1k_output),
            error=err or None)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def run_compare(models: List[ModelEntry], task: Task, project_dir: Path,
               config: CouncilConfig, prompt: str,
               timeout_seconds: int = 120,
               max_workers: int = 4,
               on_progress: Optional[Callable[[str], None]] = None,
               first_pass: bool = False) -> CompareReport:
    compare_id = (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                  + "-" + uuid.uuid4().hex[:6])
    report = CompareReport(compare_id=compare_id, task_description=task.description)
    workers = max(1, min(len(models), max_workers))
    total = len(models)

    def _prompt_for(m: ModelEntry) -> str:
        budget = context_budget_for(m)
        if budget < MAX_TOTAL_CONTEXT_CHARS:
            ctx = collect_context(task, project_dir, max_chars=budget)
            return _executor.build_prompt(task.description, ctx)
        return prompt

    def _call(m: ModelEntry):
        with _ratelimit.get_limiter().slot(m):
            return m, _executor.safe_call(m, _prompt_for(m), timeout_seconds,
                                          workdir=project_dir)

    rows_by_id: Dict[str, CompareRow] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_call, m): m for m in models}
        done_count = 0
        for fut in as_completed(futures):
            model, res = fut.result()
            done_count += 1
            report.raw_responses[model.id] = res.text if res.ok else ""
            row = _verify_diff_result(model, res, project_dir, config)
            rows_by_id[model.id] = row
            if on_progress:
                on_progress(f"  [{done_count}/{total}] {model.id} -> {row.verdict} ({res.latency_seconds:.1f}s)")
            if first_pass and row.verdict == "PASS":
                for pending in futures:
                    pending.cancel()
                break

    for model in models:
        if model.id in rows_by_id:
            report.rows.append(rows_by_id[model.id])
    return report


def write_compare_report(project_dir: Path, report: CompareReport,
                         subdir: str = "compares") -> Path:
    """Persist responses + scoreboard under .council/<subdir>/<id>/."""
    outdir = project_dir / ".council" / subdir / report.compare_id
    outdir.mkdir(parents=True, exist_ok=True)
    for model_id, text in report.raw_responses.items():
        (outdir / f"{_slug(model_id)}.md").write_text(
            text or "(no response)", encoding="utf-8")
    summary = {
        "compare_id": report.compare_id,
        "task": report.task_description,
        "rows": [
            {"model": r.model_id, "tier": r.cost_tier, "verdict": r.verdict,
             "latency_s": round(r.latency_seconds, 2),
             "prompt_tokens": r.prompt_tokens,
             "completion_tokens": r.completion_tokens,
             "est_cost_usd": round(r.est_cost_usd, 6),
             "error": r.error}
            for r in report.rows
        ],
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"# Compare {report.compare_id}", "",
             f"task: {report.task_description}", "",
             "| model | tier | verdict | latency | tokens (in/out) | est. cost |",
             "|---|---|---|---|---|---|"]
    for r in report.rows:
        lines.append(
            f"| {r.model_id} | {r.cost_tier} | {r.verdict} | "
            f"{r.latency_seconds:.1f}s | {r.prompt_tokens}/{r.completion_tokens} | "
            f"${r.est_cost_usd:.6f} |")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return outdir
