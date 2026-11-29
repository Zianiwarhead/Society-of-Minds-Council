"""Tests for production-readiness features added in v0.2.0."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest
import yaml

from council import __version__
from council.classifier import Attempt, TaskState, decide_next
from council.cli import main
from council.collab import run_council_fix
from council.compare import _fresh_copy, context_budget_for
from council.config import CouncilConfig, SandboxConfig, VerifyStep, load_config
from council.env import load_dotenv
from council.executor import ExecutorResult, _backoff_delay, call_google
from council.ratelimit import RateLimiter
from council.registry import ModelEntry, ModelRegistry
from council.task import Task, build_task
from council.verifier import _build_docker_cmd, run_verifier


def test_dotenv_loads_without_overwriting_existing_env(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "NEW_KEY=from_file\n"
        'QUOTED_KEY="hello world"\n'
        "export EXPORTED_KEY='single_quoted'\n"
        "EXISTING_KEY=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("NEW_KEY", raising=False)
    monkeypatch.delenv("QUOTED_KEY", raising=False)
    monkeypatch.delenv("EXPORTED_KEY", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "already_set")

    count = load_dotenv(env_file)
    assert count == 3
    assert os.environ["NEW_KEY"] == "from_file"
    assert os.environ["QUOTED_KEY"] == "hello world"
    assert os.environ["EXPORTED_KEY"] == "single_quoted"
    assert os.environ["EXISTING_KEY"] == "already_set"


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert __version__ in out


def test_dry_run_makes_zero_model_calls(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    (tmp_path / ".council.yaml").write_text(
        "verify:\n  - name: check\n    run: 'python -c \"pass\"'\nsandbox:\n  image: 'python:3.11-slim'\n"
    )
    (tmp_path / "models.yaml").write_text(yaml.safe_dump([{
        "id": "free-a",
        "provider": "openrouter",
        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
        "api_key_env": "OPENROUTER_API_KEY",
        "cost_tier": "free",
        "capabilities": ["code_generation"],
    }]))
    (tmp_path / "app.py").write_text("x = 1\n")

    with mock.patch("council.cli._executor.safe_call") as m_call:
        code = main(["run", "app.py", "--task", "fix x", "--project-dir", str(tmp_path), "--dry-run"])
    assert code == 0
    m_call.assert_not_called()
    assert "--dry-run" in capsys.readouterr().out


def test_docker_cmd_assembly_and_missing_docker(tmp_path: Path, monkeypatch):
    sb = SandboxConfig(runtime="docker", image="python:3.11-slim", enabled=True, network=False, memory="1g", cpus=1)
    cmd = _build_docker_cmd(sb, tmp_path, "pytest -q")
    assert cmd[:4] == ["docker", "run", "--rm", "--memory"]
    assert "--network" in cmd and "none" in cmd
    assert "python:3.11-slim" in cmd

    cfg = CouncilConfig(verify=[VerifyStep(name="t", run="pytest")], sandbox=sb)
    monkeypatch.setattr("council.verifier.shutil.which", lambda _: None)
    report = run_verifier(cfg, tmp_path)
    assert report.verify_error is True
    assert "docker not found" in report.steps[0].error


def test_ratelimiter_slot_creates_semaphore(monkeypatch):
    limiter = RateLimiter(default_rpm=600)
    m = type("M", (), {"api_key_env": "K", "rate_limit_rpm": 600, "max_concurrent": 2})()
    with limiter.slot(m):
        assert "K" in limiter._semaphores
        assert limiter._semaphores["K"]._value == 1
    assert limiter._semaphores["K"]._value == 2


def test_context_budget_respects_small_window():
    small = ModelEntry(
        id="small", provider="p", endpoint="e", api_key_env="none",
        cost_tier="free", context_window=4096,
    )
    large = ModelEntry(
        id="large", provider="p", endpoint="e", api_key_env="none",
        cost_tier="free", context_window=128000,
    )
    assert context_budget_for(small) < 20000
    assert context_budget_for(large) == 60000


def test_google_backend_passes_max_output_tokens(monkeypatch):
    monkeypatch.setenv("G_KEY", "secret")
    m = ModelEntry(
        id="gemini-2.0-flash", provider="google",
        endpoint="https://generativelanguage.googleapis.com/v1beta/models",
        api_key_env="G_KEY", cost_tier="free", backend="google",
        max_output_tokens=8192,
    )
    captured = {}

    def fake_post(req, model_id, timeout_seconds, retries):
        captured["body"] = json.loads(req.data.decode())
        return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    monkeypatch.setattr("council.executor._post_json", fake_post)
    from council.executor import call_model
    res = call_model(m, "hi")
    assert res.text == "ok"
    assert captured["body"]["generationConfig"]["maxOutputTokens"] == 8192


def test_backoff_delay_scales_exponentially():
    assert _backoff_delay(1) >= 5.0
    assert _backoff_delay(2) >= 10.0
    assert _backoff_delay(3) >= 20.0


def test_decide_next_respects_max_paid_attempts(monkeypatch):
    monkeypatch.setenv("K", "x")
    reg = ModelRegistry([
        ModelEntry(id="paid-1", provider="p", endpoint="e", api_key_env="K", cost_tier="paid",
                   capabilities=["code_generation"], quality_score=__import__("council.registry", fromlist=["QualityScore"]).QualityScore(value=0.9, source="user_override")),
        ModelEntry(id="paid-2", provider="p", endpoint="e", api_key_env="K", cost_tier="paid",
                   capabilities=["code_generation"], quality_score=__import__("council.registry", fromlist=["QualityScore"]).QualityScore(value=0.8, source="user_override")),
    ])
    task = Task(
        id="t1", description="fix bug", target_paths=["a.py"], diff=None,
        files_touched=1, lines_changed=0, cross_file_dependencies=False,
        is_retry=False, retry_count=0, verifier_command="pytest", created_at="now",
    )
    attempts = [Attempt(model_id="paid-1", passed=False)]
    step_default = decide_next(task, reg, attempts, max_paid_attempts=1)
    assert step_default.state == TaskState.HUMAN_REVIEW

    step_multi = decide_next(task, reg, attempts, max_paid_attempts=2)
    assert step_multi.state == TaskState.ESCALATED
    assert step_multi.model.id == "paid-2"


def test_fresh_copy_skips_venv_and_node_modules(tmp_path: Path):
    (tmp_path / "app.py").write_text("x = 1\n")
    (tmp_path / "venv" / "lib").mkdir(parents=True)
    (tmp_path / "venv" / "lib" / "big.py").write_text("x" * 1000)
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("y" * 1000)

    copy_dir = _fresh_copy(tmp_path)
    try:
        assert (copy_dir / "app.py").exists()
        assert not (copy_dir / "venv").exists()
        assert not (copy_dir / "node_modules").exists()
    finally:
        import shutil
        shutil.rmtree(copy_dir, ignore_errors=True)


def test_collab_fix_mode_cli_and_json_output(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    (tmp_path / ".council.yaml").write_text(
        "verify:\n  - name: check\n    run: 'python -c \"import calc; assert calc.add(2, 3) == 5\"'\n"
        "sandbox:\n  image: 'python:3.11-slim'\n"
    )
    (tmp_path / "models.yaml").write_text(yaml.safe_dump([{
        "id": "free-a",
        "provider": "openrouter",
        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
        "api_key_env": "OPENROUTER_API_KEY",
        "cost_tier": "free",
        "capabilities": ["code_generation"],
    }]))
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n")

    good_diff = (
        "```diff\n--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n-    return a - b\n+    return a + b\n```"
    )

    def fake(model, prompt, timeout_seconds=120, workdir=None):
        return ExecutorResult(model.id, good_diff, 10, 10, 0.2)

    with mock.patch("council.collab._executor.safe_call", side_effect=fake):
        code = main([
            "collab", "calc.py", "--task", "fix add",
            "--project-dir", str(tmp_path), "--json",
        ])
    assert code == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["passed"] is True
    assert parsed["rows"][0]["verdict"] == "PASS"


def test_task_post_init_validation():
    with pytest.raises(ValueError, match="description"):
        Task(
            id="1", description="   ", target_paths=[], diff=None,
            files_touched=0, lines_changed=0, cross_file_dependencies=False,
            is_retry=False, retry_count=0, verifier_command=None, created_at="now",
        )
    with pytest.raises(ValueError, match="files_touched"):
        Task(
            id="1", description="ok", target_paths=[], diff=None,
            files_touched=-1, lines_changed=0, cross_file_dependencies=False,
            is_retry=False, retry_count=0, verifier_command=None, created_at="now",
        )


def test_council_init_scaffolds_and_skips_existing(tmp_path: Path, capsys):
    code = main(["init", "--project-dir", str(tmp_path)])
    assert code == 0
    assert (tmp_path / ".council.yaml").is_file()
    assert (tmp_path / "models.yaml").is_file()
    assert (tmp_path / ".env").is_file()

    # Re-running without --force skips existing files
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=keep-me\n", encoding="utf-8")
    code2 = main(["init", "--project-dir", str(tmp_path)])
    assert code2 == 0
    assert "keep-me" in (tmp_path / ".env").read_text(encoding="utf-8")
    assert "skipped" in capsys.readouterr().out
