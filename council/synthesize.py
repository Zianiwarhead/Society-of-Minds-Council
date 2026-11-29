"""General-purpose frontier council (`council ask`).

Works on ANY prompt — architecture, research, debugging, writing, planning,
or automation — without requiring a `.council.yaml` or code verifier:

  Phase 1 (answer)     : every mind answers independently.
  Phase 2 (critique)   : minds critique peers' answers for flaws/blind spots.
  Phase 3 (synthesize) : the top-ranked (or chosen) mind merges the strongest
                         insights and resolves every valid critique into one
                         definitive final answer.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional
from uuid import uuid4

from council import executor as _executor
from council import ratelimit as _ratelimit
from council.compare import _slug
from council.registry import ModelEntry


@dataclass
class AskReport:
    ask_id: str
    prompt: str
    synthesizer_id: str
    final_answer: str
    answers: Dict[str, str] = field(default_factory=dict)
    critiques: Dict[str, str] = field(default_factory=dict)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_s: float = 0.0
    error: Optional[str] = None


def _pick_synthesizer(models: List[ModelEntry], preferred_id: Optional[str] = None) -> ModelEntry:
    if preferred_id:
        for m in models:
            if m.id == preferred_id:
                return m
    return max(
        models,
        key=lambda m: (
            m.quality_score.value if m.quality_score.value is not None else -1,
            m.cost_tier != "free",
            m.cost_per_1k_input,
        ),
    )


def run_ask(
    models: List[ModelEntry],
    prompt: str,
    context_text: str = "",
    synthesizer_id: Optional[str] = None,
    timeout_seconds: int = 180,
    max_workers: int = 4,
    skip_critique: bool = False,
    on_progress: Optional[Callable[[str], None]] = None,
) -> AskReport:
    ask_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-ask-" + uuid4().hex[:6]
    synth = _pick_synthesizer(models, synthesizer_id)
    report = AskReport(ask_id=ask_id, prompt=prompt, synthesizer_id=synth.id, final_answer="")

    full_prompt = prompt if not context_text else f"{prompt}\n\n--- CONTEXT ---\n{context_text}"
    workers = max(1, min(len(models), max_workers))
    total = len(models)

    def _call_one(m: ModelEntry, p: str):
        with _ratelimit.get_limiter().slot(m):
            return m, _executor.safe_call(m, p, timeout_seconds)

    # Phase 1: independent answers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_call_one, m, full_prompt): m for m in models}
        done = 0
        for fut in as_completed(futures):
            m, res = fut.result()
            done += 1
            report.total_tokens += res.prompt_tokens + res.completion_tokens
            report.total_cost_usd += res.estimated_cost_usd(m.cost_per_1k_input, m.cost_per_1k_output)
            report.total_latency_s += res.latency_seconds
            if on_progress:
                status = f"{res.latency_seconds:.1f}s" if res.ok else f"ERR: {(res.error or '')[:60]}"
                on_progress(f"  answer [{done}/{total}] {m.id} ({status})")
            if res.ok and res.text.strip():
                report.answers[m.id] = res.text.strip()

    if not report.answers:
        report.error = "all models failed to answer"
        return report

    if len(report.answers) == 1:
        only_id, only_text = next(iter(report.answers.items()))
        report.synthesizer_id = only_id
        report.final_answer = only_text
        return report

    # Phase 2: peer critique
    if not skip_critique and len(report.answers) > 1:
        answers_block = "\n\n".join(
            f"=== ANSWER BY {mid} ===\n{txt[:16000]}"
            for mid, txt in report.answers.items()
        )
        critique_prompt = (
            f"ORIGINAL PROMPT:\n{prompt}\n\n"
            f"Review these candidate answers from peer models:\n\n{answers_block}\n\n"
            "List:\n"
            "1. Concrete errors, hallucinations, or missing edge cases in each answer.\n"
            "2. The strongest unique insights across all answers.\n"
            "Be concise and specific."
        )
        critics = [m for m in models if m.id in report.answers]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_call_one, m, critique_prompt): m for m in critics}
            done = 0
            for fut in as_completed(futures):
                m, res = fut.result()
                done += 1
                report.total_tokens += res.prompt_tokens + res.completion_tokens
                report.total_cost_usd += res.estimated_cost_usd(m.cost_per_1k_input, m.cost_per_1k_output)
                report.total_latency_s += res.latency_seconds
                if on_progress:
                    on_progress(f"  critique [{done}/{len(critics)}] {m.id} ({res.latency_seconds:.1f}s)")
                if res.ok and res.text.strip():
                    report.critiques[m.id] = res.text.strip()

    # Phase 3: synthesis
    answers_block = "\n\n".join(
        f"=== ANSWER BY {mid} ===\n{txt[:20000]}"
        for mid, txt in report.answers.items()
    )
    critiques_block = "\n\n".join(
        f"=== CRITIQUE BY {mid} ===\n{txt[:6000]}"
        for mid, txt in report.critiques.items()
    )
    synth_prompt_parts = [
        f"ORIGINAL PROMPT:\n{full_prompt}",
        "",
        "CANDIDATE ANSWERS:",
        answers_block,
        "",
    ]
    if critiques_block:
        synth_prompt_parts += ["PEER CRITIQUES:", critiques_block, ""]
    synth_prompt_parts += [
        "YOUR ROLE:",
        "Synthesize ONE definitive, frontier-quality final answer that:",
        "- Combines the strongest insights and details from every candidate.",
        "- Fixes every valid flaw or gap raised in the critiques.",
        "- Directly answers the original prompt cleanly without meta-commentary about the models.",
    ]
    _, synth_res = _call_one(synth, "\n".join(synth_prompt_parts))
    report.total_tokens += synth_res.prompt_tokens + synth_res.completion_tokens
    report.total_cost_usd += synth_res.estimated_cost_usd(synth.cost_per_1k_input, synth.cost_per_1k_output)
    report.total_latency_s += synth_res.latency_seconds
    if on_progress:
        on_progress(f"  synthesize {synth.id} ({synth_res.latency_seconds:.1f}s)")

    if synth_res.ok and synth_res.text.strip():
        report.final_answer = synth_res.text.strip()
    else:
        # Fallback to first answer if synthesizer failed
        report.final_answer = next(iter(report.answers.values()))
        report.error = synth_res.error
    return report


def write_ask_report(project_dir: Path, report: AskReport) -> Path:
    outdir = project_dir / ".council" / "asks" / report.ask_id
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "final.md").write_text(report.final_answer + "\n", encoding="utf-8")
    for mid, text in report.answers.items():
        (outdir / f"answer-{_slug(mid)}.md").write_text(text + "\n", encoding="utf-8")
    for mid, text in report.critiques.items():
        (outdir / f"critique-{_slug(mid)}.md").write_text(text + "\n", encoding="utf-8")
    meta = {
        "ask_id": report.ask_id,
        "synthesizer": report.synthesizer_id,
        "total_tokens": report.total_tokens,
        "total_cost_usd": round(report.total_cost_usd, 6),
        "total_latency_s": round(report.total_latency_s, 2),
        "error": report.error,
    }
    (outdir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return outdir
