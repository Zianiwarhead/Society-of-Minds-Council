"""Task ingestion — turns CLI input into the Task object the rest of the
pipeline consumes. See spec Section 2 (Task Ingestion)."""
from __future__ import annotations

import ast
import re
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class Task:
    id: str
    description: str
    target_paths: list
    diff: Optional[str]
    files_touched: int
    lines_changed: int
    cross_file_dependencies: bool
    is_retry: bool
    retry_count: int
    verifier_command: Optional[str]
    created_at: str

    def __post_init__(self) -> None:
        if not self.description or not self.description.strip():
            raise ValueError("Task description must not be empty")
        if self.files_touched < 0:
            raise ValueError(f"files_touched must be >= 0, got {self.files_touched}")
        if self.lines_changed < 0:
            raise ValueError(f"lines_changed must be >= 0, got {self.lines_changed}")
        if self.retry_count < 0:
            raise ValueError(f"retry_count must be >= 0, got {self.retry_count}")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "description": self.description,
            "target_paths": self.target_paths,
            "diff": self.diff,
            "files_touched": self.files_touched,
            "lines_changed": self.lines_changed,
            "cross_file_dependencies": self.cross_file_dependencies,
            "is_retry": self.is_retry,
            "retry_count": self.retry_count,
            "verifier_command": self.verifier_command,
            "created_at": self.created_at,
        }


class IngestionError(Exception):
    """Raised when a task can't be assembled from the CLI input given."""


def _run_git(args: list, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise IngestionError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


_SKIP_DIRS = frozenset({
    ".git", ".council", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".tox", ".venv", "venv", "node_modules", "dist", "build", ".eggs",
})


def _collect_path_mode(path: Path):
    """Path mode: council reads current file(s) as context; no diff exists
    yet — one gets generated later during the drafting phase."""
    if not path.exists():
        raise IngestionError(f"target path does not exist: {path}")

    if path.is_file():
        target_paths = [str(path)]
    else:
        target_paths = sorted(
            str(p) for p in path.rglob("*")
            if p.is_file()
            and not any(part in _SKIP_DIRS for part in p.relative_to(path).parts)
        )

    if not target_paths:
        raise IngestionError(f"no files found under: {path}")

    files_touched = len(target_paths)
    lines_changed = 0  # nothing changed yet in path mode
    return target_paths, files_touched, lines_changed


def _collect_diff_mode(ref: str, cwd: Path):
    """Diff mode: ingest an existing git diff instead of live files."""
    diff_text = _run_git(["diff", ref], cwd)
    if not diff_text.strip():
        raise IngestionError(f"git diff against '{ref}' produced no changes")

    stat_text = _run_git(["diff", "--stat", ref], cwd)
    target_paths = []
    lines_changed = 0
    for line in stat_text.splitlines():
        if "|" in line:
            file_part, change_part = line.split("|", 1)
            target_paths.append(file_part.strip())
            digits = "".join(c for c in change_part if c.isdigit())
            if digits:
                lines_changed += int(digits)

    return diff_text, target_paths, len(target_paths), lines_changed


_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+.*?\s+from\s+['"](\.[^'"]+)['"]|require\(\s*['"](\.[^'"]+)['"]\s*\))"""
)


def _python_local_imports(path: Path, cwd: Path) -> bool:
    """Return True if a Python file imports any module that exists locally under `cwd`."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return False

    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                return True  # explicit relative import -> cross-file
            if node.module:
                modules.append(node.module)

    for mod in modules:
        top = mod.split(".")[0]
        rel = mod.replace(".", "/")
        if (
            (cwd / f"{rel}.py").is_file()
            or (cwd / rel / "__init__.py").is_file()
            or (cwd / f"{top}.py").is_file()
            or (cwd / top / "__init__.py").is_file()
        ):
            return True
    return False


def _detect_cross_file_dependencies(target_paths: list, cwd: Optional[Path] = None) -> bool:
    """Detect cross-file dependencies via file count and AST/import-graph analysis."""
    if len(target_paths) > 1:
        return True
    if not target_paths or cwd is None:
        return False

    p = Path(target_paths[0])
    if not p.is_absolute():
        p = cwd / p
    if not p.is_file():
        return False

    if p.suffix == ".py":
        return _python_local_imports(p, cwd)
    if p.suffix in (".js", ".jsx", ".ts", ".tsx", ".mjs"):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        return bool(_JS_IMPORT_RE.search(text))
    return False


def build_task(
    *,
    path: Optional[str],
    diff_ref: Optional[str],
    description: str,
    verifier_command: Optional[str],
    cwd: Optional[Path] = None,
    retry_count: int = 0,
) -> Task:
    """Assemble a Task from CLI input.

    Exactly one of path/diff_ref must be given — ingestion requires an
    explicit target and an explicit description. It never infers intent
    from a bare diff (see Task Ingestion, Section 2): the classifier's
    keyword signals need real text to scan, and guessing intent would mean
    burning a model call just to bootstrap the thing meant to save calls.
    """
    cwd = cwd or Path.cwd()

    if not description or not description.strip():
        raise IngestionError(
            "a --task description is required — ingestion doesn't infer "
            "intent from a diff or file alone (see Task Ingestion, Section 2)"
        )

    if bool(path) == bool(diff_ref):
        raise IngestionError("provide exactly one of: a target path, or --diff <ref>")

    if diff_ref:
        diff_text, target_paths, files_touched, lines_changed = _collect_diff_mode(diff_ref, cwd)
    else:
        diff_text = None
        p = Path(path)
        if not p.is_absolute():
            p = cwd / p
        target_paths, files_touched, lines_changed = _collect_path_mode(p)

    return Task(
        id=str(uuid.uuid4()),
        description=description.strip(),
        target_paths=target_paths,
        diff=diff_text,
        files_touched=files_touched,
        lines_changed=lines_changed,
        cross_file_dependencies=_detect_cross_file_dependencies(target_paths, cwd),
        is_retry=retry_count > 0,
        retry_count=retry_count,
        verifier_command=verifier_command,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
