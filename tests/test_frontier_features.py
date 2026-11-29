"""Tests for frontier features: multi-file scaffolding, AST cross-file detection,
first-pass cancellation, measured scores, large context budgets, and `council ask`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from unittest import mock

import yaml

from council.cli import main
from council.compare import MAX_TOTAL_CONTEXT_CHARS, context_budget_for, run_compare
from council.config import CouncilConfig, SandboxConfig, VerifyStep
from council.executor import ExecutorResult, build_create_prompt, extract_files
from council.registry import ModelEntry, ModelRegistry, QualityScore
from council.scores import apply_measured_scores, load_scores, record_outcome
from council.synthesize import run_ask
from council.task import build_task


def test_extract_files_multi_file_and_path_traversal_protection():
    raw = (
        "=== FILE: pkg/app.py ===\n"
        "```python\ndef hi():\n    return 'hi'\n```\n"
        "=== FILE: tests/test_app.py ===\n"
        "```python\nfrom pkg.app import hi\nassert hi() == 'hi'\n```\n"
        "=== FILE: ../../etc/passwd ===\n"
        "```\npwned\n```\n"
    )
    files = extract_files(raw, "fallback.py")
    assert set(files.keys()) == {"pkg/app.py", "tests/test_app.py"}
    assert "def hi()" in files["pkg/app.py"]


def test_build_create_prompt_adapts_language_and_scaffold():
    ts_prompt = build_create_prompt("build cli", "index.ts")
    assert "```typescript" in ts_prompt
    assert "Python standard library" not in ts_prompt

    scaffold_prompt = build_create_prompt("build app", "app.py", multi_file=True)
    assert "=== FILE:" in scaffold_prompt


def test_ast_detects_single_file_local_import(tmp_path: Path):
    (tmp_path / "helpers.py").write_text("def f(): return 1\n")
    (tmp_path / "main.py").write_text("from helpers import f\nprint(f())\n")
    (tmp_path / "standalone.py").write_text("import json\nprint(json.dumps({}))\n")

    t_cross = build_task(path="main.py", diff_ref=None, description="fix", verifier_command=None, cwd=tmp_path)
    t_single = build_task(path="standalone.py", diff_ref=None, description="fix", verifier_command=None, cwd=tmp_path)
    assert t_cross.cross_file_dependencies is True
    assert t_single.cross_file_dependencies is False


def test_large_context_budget_scales_above_60k():
    m = ModelEntry(
        id="big", provider="p", endpoint="e", api_key_env="none",
        cost_tier="free", context_window=200000,
    )
    assert context_budget_for(m) == MAX_TOTAL_CONTEXT_CHARS
    assert MAX_TOTAL_CONTEXT_CHARS >= 400000


def test_measured_scores_record_and_apply(tmp_path: Path):
    record_outcome("m1", True, 2.0, cache_dir=tmp_path)
    record_outcome("m1", False, 4.0, cache_dir=tmp_path)
    scores = load_scores(cache_dir=tmp_path)
    assert scores["m1"]["passes"] == 1
    assert scores["m1"]["total"] == 2
    assert scores["m1"]["win_rate"] == 0.5
    assert scores["m1"]["avg_latency_s"] == 3.0

    reg = ModelRegistry([
        ModelEntry(id="m1", provider="p", endpoint="e", api_key_env="none", cost_tier="free"),
        ModelEntry(
            id="m2", provider="p", endpoint="e", api_key_env="none", cost_tier="free",
            quality_score=QualityScore(value=0.95, source="user_override"),
        ),
    ])
    record_outcome("m2", False, 1.0, cache_dir=tmp_path)
    record_outcome("m2", False, 1.0, cache_dir=tmp_path)

    updated = apply_measured_scores(reg, cache_dir=tmp_path, min_samples=2)
    assert updated == 1
    assert reg.get("m1").quality_score.value == 0.5
    assert reg.get("m1").quality_score.source == "measured"
    # Never overwrites explicit user_override
    assert reg.get("m2").quality_score.value == 0.95


def test_first_pass_early_exit(tmp_path: Path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    cfg = CouncilConfig(
        verify=[VerifyStep(name="t", run='python -c "import calc; assert calc.add(2, 3) == 5"')],
        sandbox=SandboxConfig(image="python:3.11-slim"),
    )
    task = build_task(path="calc.py", diff_ref=None, description="fix add", verifier_command="t", cwd=tmp_path)
    models = [
        ModelEntry(id="fast", provider="p", endpoint="e", api_key_env="none", cost_tier="free"),
        ModelEntry(id="slow", provider="p", endpoint="e", api_key_env="none", cost_tier="free"),
    ]
    good_diff = "```diff\n--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n```"

    def fake(model, prompt, timeout_seconds=120, workdir=None):
        if model.id == "slow":
            time.sleep(0.3)
        return ExecutorResult(model.id, good_diff, 5, 5, 0.01)

    with mock.patch("council.compare._executor.safe_call", side_effect=fake):
        report = run_compare(models, task, tmp_path, cfg, "p", max_workers=2, first_pass=True)
    assert any(r.verdict == "PASS" for r in report.rows)


def test_council_ask_synthesizes_and_cli_json(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    (tmp_path / "models.yaml").write_text(yaml.safe_dump([
        {
            "id": "mind-a", "provider": "openrouter",
            "endpoint": "https://openrouter.ai/api/v1/chat/completions",
            "api_key_env": "OPENROUTER_API_KEY", "cost_tier": "free",
            "capabilities": ["code_generation"],
            "quality_score": {"value": 0.9, "source": "user_override"},
        },
        {
            "id": "mind-b", "provider": "openrouter",
            "endpoint": "https://openrouter.ai/api/v1/chat/completions",
            "api_key_env": "OPENROUTER_API_KEY", "cost_tier": "free",
            "capabilities": ["code_generation"],
            "quality_score": {"value": 0.7, "source": "user_override"},
        },
    ]))

    def fake(model, prompt, timeout_seconds=180, workdir=None):
        if "Synthesize ONE definitive" in prompt:
            return ExecutorResult(model.id, "Final synthesized answer.", 10, 10, 0.1)
        if "Review these candidate answers" in prompt:
            return ExecutorResult(model.id, "Critique from " + model.id, 5, 5, 0.1)
        return ExecutorResult(model.id, "Answer from " + model.id, 5, 5, 0.1)

    with mock.patch("council.synthesize._executor.safe_call", side_effect=fake):
        code = main([
            "ask", "How should we design caching?",
            "--project-dir", str(tmp_path), "--json",
        ])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["synthesizer"] == "mind-a"
    assert data["final_answer"] == "Final synthesized answer."
    assert (Path(data["report_dir"]) / "final.md").is_file()
