# Society of Minds Council — minds racing, minds talking, verifier refereeing

Free models race (`compare`), then build on each other (`collab`), while
automated checks plus your judgment pick what survives. Bring your own
keys; every run costs $0 until you invite a paid mind.

## 1-minute quickstart
```
pip install -e .
council init                           # creates .council.yaml, models.yaml, .env (auto-loaded)
# fill in OPENROUTER_API_KEY in .env (never commit it)

council models sync --provider openrouter   # live catalog -> cache
council compare calc.py --task "fix add()" --tier free --live
```

Minimal `.council.yaml` in your project root (this is the referee):
```yaml
verify:
  - name: "test"
    run: "pytest tests/ -q"
    required: true
sandbox:
  enabled: false     # set true (or pass --sandbox) to run verify inside Docker
  image: "python:3.11-slim"
# max_paid_attempts: 1   # optional: escalate across multiple paid models
```

## Layout
- `council/task.py`      — task ingestion + AST/import-graph cross-file analysis
- `council/config.py`    — loads `.council.yaml` (verify steps, sandbox settings)
- `council/env.py`       — stdlib-only `.env` auto-loader (never overwrites real env vars)
- `council/registry.py`  — loads `models.yaml` overrides (small: your deltas only)
- `council/discovery.py` — live catalog cache + merge (`models sync`, `--live`)
- `council/scores.py`    — empirical pass/fail + latency tracker (`measured-scores.json`)
- `council/executor.py`  — OpenRouter, OpenAI-compatible, Anthropic, Google & OpenCode backends (up to 16k output tokens, multi-language & multi-file extraction)
- `council/ratelimit.py` — per-key token-bucket + `max_concurrent` semaphore pacing
- `council/compare.py`   — bake-off harness (`.gitignore`-aware temp copies, dynamic context budget up to 400k chars, `--first-pass` early cancel, scoreboard)
- `council/collab.py`    — council harness (create + scaffold + fix modes: write → review → revise, you directing)
- `council/synthesize.py` — general-purpose frontier council (`council ask`: answer → critique → synthesize)
- `council/cli.py`       — `init` / `run` / `ask` / `models` / `compare` / `collab` entry points (`--version`, `--dry-run`, `--sandbox`, `--json`)
- `examples/verify_game.py` — boot-check verifier for GUI bake-offs (parses ≠ runs)
- `tests/`               — pytest suite (`pytest tests/ -q`)

## What this does and doesn't do
`council run` is the full loop now: ingest → classify → as-is verify
(zero-cost: already green means DONE with no model called) → call model
→ apply diff in an isolated copy → verify there → escalate via
`decide_next` until DONE, VERIFY_ERROR, or HUMAN_REVIEW. Exit codes:
`0` DONE, `1` FAIL (e.g. `--apply` couldn't land), `3` VERIFY_ERROR,
`4` HUMAN_REVIEW (both write `.council/reviews/<task-id>/` with
`attempt-*.diff` files preserved, per spec Section 7).

Nothing is auto-applied by default: a passing diff goes to
`.council/runs/<task-id>/final.diff` for your review. Pass `--apply`
to land it directly, `--dry-run` to preview routing/verify without
spending tokens, and `--timeout` to set the per-model call budget.

Every attempt verifies in `.gitignore`-aware temp copies (never your
tree). Enable Docker isolation by setting `sandbox.enabled: true` in
`.council.yaml` or passing `--sandbox` (`--network none`, memory/CPU
caps). The council is only as smart as its verifier: a trivial check
grades formatting, a behavioral check grades the fix. Parses ≠ runs
(see `examples/verify_game.py`).

## Bake-off (`council compare`)
Same prompt to N models: fix mode (diffs applied + verified) or create
mode (whole files, e.g. games):

```
council compare src/login.py --task "fix the off-by-one" --tier free --live
council compare --create game.py --task "write tetris in tkinter" --models "a,b" --live --timeout 300
council compare src/login.py --task "fix bug" --json   # CI-friendly JSON output
```

Prints live progress and a scoreboard (verdict / latency / tokens / est.
cost) and writes `.council/compares/<id>/` with `summary.md`,
`summary.json`, and each model's raw response. Verdicts: `PASS` /
`FAIL` / `NO_DIFF` (chatted instead of diffing) / `CALL_FAIL` /
`VERIFY_ERROR`.

## Council mode (`council collab`)
Minds racing (`compare`) vs. minds talking (`collab`). Works in both
greenfield (`--create`) and fix (`<path>`) modes:

```
council collab --create game.py --task "..." --models "a,b" --live
council collab --create app.py --scaffold --task "build CLI + pytest suite" --models "a,b" --live
council collab src/login.py --task "fix the off-by-one" --models "a,b" --live
```

## General-purpose frontier council (`council ask`)
Not every task is a code diff. `council ask` runs a 3-phase council
(answer → peer critique → synthesize) on **any** prompt—architecture,
research, debugging, planning, or automation—without needing `.council.yaml`:

```
council ask "Design a zero-downtime Postgres migration strategy" --tier free --live
council ask "Summarize risks and action items" --file spec.md --models "a,b,c" --json
```

Round 1: everyone writes. Round 2: everyone reviews every peer's code
as numbered corrections (`review-<critic>-on-<author>.md`). Round 3:
everyone revises their *own* code, answering each correction
(`FIXED: <n>` / `KEPT: <n> because ...`). Best verified wins.
`--max-reviewers N` caps critics per author (pairs scale as N^2).

You direct: `--feedback notes.txt` feeds playtest notes into the revise
round; `--interactive` hands you the mic after every scoreboard (type
notes, they revise, empty line stops).

## License
MIT — see `LICENSE`. BYOK: keys live in env/`.env`, never in the repo.

## OpenCode backend
Any model OpenCode knows can be a council mind — no extra keys, auth
stays in OpenCode:

```yaml
- id: "opencode-sonnet"
  provider: "opencode"
  endpoint: "anthropic/claude-sonnet-4-5"  # opencode model id
  api_key_env: "none"                      # opencode owns its auth
  backend: "opencode"
  cost_tier: "paid"
  capabilities: ["code_generation"]
```

Requires the `opencode` CLI on PATH. The council shells out to
`opencode run -m <provider/model> --format json` with the project dir
as cwd, so opencode minds can read your files like any agent session.
Mix backends freely: `--models "opencode-sonnet,nvidia/nemotron-3.5-lightning:free"`.

## Providers beyond OpenRouter
One generic client covers every OpenAI-compatible API (Groq, Ollama,
OpenAI, Together, ...) — just point `endpoint` at its completions URL.
Anthropic and Google use their native APIs:

```yaml
- id: "llama-3.3-70b-groq"          # Groq: same protocol, own key+URL
  provider: "groq"
  endpoint: "https://api.groq.com/openai/v1/chat/completions"
  api_key_env: "GROQ_API_KEY"
  backend: "openai_compatible"
  cost_tier: "free"
  capabilities: ["code_generation"]

- id: "qwen3-local"                  # Ollama: local, no key at all
  provider: "local"
  endpoint: "http://localhost:11434/v1/chat/completions"
  api_key_env: "none"
  backend: "openai_compatible"
  cost_tier: "free"
  capabilities: ["code_generation"]

- id: "gemini-2.0-flash"             # Google: native API, key in header
  provider: "google_ai_studio"
  endpoint: "https://generativelanguage.googleapis.com/v1beta/models"
  api_key_env: "GOOGLE_AI_STUDIO_API_KEY"
  backend: "google"
  cost_tier: "free"
  capabilities: ["code_generation"]
```

`models.yaml.example` has all of these ready to copy. Same scoreboard,
same verifier, whatever the backend — cost estimates use each entry's
`cost_per_1k_*` (0.0 for free tiers).

## Registry loader (`council/registry.py`)
Loads and validates `models.yaml` (see `models.yaml.example`):
- Required fields, valid `cost_tier` (`free`/`paid`/`hybrid`)
- `quality_score.source` restricted to `user_override`/`measured` — no scraper/judge sources (manual-only, per spec Section 8)
- `escalates_to` must reference a real model id, and escalation chains are checked for cycles
- Duplicate ids rejected

```
python -m council.cli models --registry models.yaml
```

`models.yaml` holds only your overrides — not the full catalog. The live
list comes from the provider handshake and merges underneath at runtime:

```
# refresh ~/.cache/council/openrouter-models.json (24h TTL, offline falls back to cache)
python -m council.cli models sync --provider openrouter

# list merged view / run against merged view
python -m council.cli models --registry models.yaml --live
python -m council.cli run src/login.py --task "..." --live
```

New IDs default to `capabilities=["code_generation"]`, unranked quality
(never wins ties), tier inferred from pricing (`0/0` → `free`).

Query primitives for the classifier to build on:
- `registry.eligible_for(required_caps, cost_tier=None)` — capability + exclusion filter
- `registry.available(models=None)` — filters to models whose API key is actually set (Section 5's fail-fast check)
- `registry.missing_keys(models=None)` — names the missing env vars for a candidate pool

## Classifier (`council/classifier.py`)
Complexity scoring, capability inference, model selection, and the
escalation state machine — all deterministic, no LLM calls:

- `classify_complexity(task)` — cheap scoring (files touched, lines changed,
  cross-file flag, retry flag, security keywords) → `simple`/`moderate`/`complex`
- `required_capabilities(task)` — derives what a model needs to be trusted
  for from the same signals
- `select_initial_model(registry, task)` — the free-first baseline: simple/
  moderate tasks start on the free tier, `complex` tasks skip straight to paid
- `decide_next(task, registry, attempts)` — the escalation state machine:
  `RUNNING → (fail) → RUNNING → (fail again) → ESCALATED → (fail) → HUMAN_REVIEW`,
  with a `VERIFY_ERROR` short-circuit that never counts toward the tally

Verified against 7 scenarios: simple-task free routing, complex/security task
skipping straight to paid, single-free-model retry-to-escalation, forced
paid escalation, paid failure → human review, verify-error short-circuit,
and the pass → done path.

## Verifier runner (`council/verifier.py`)
Executes the `.council.yaml` verify steps in order and produces the
PASS/FAIL/VERIFY_ERROR signal the classifier's escalation state machine
consumes:

- `run_verifier(config, workdir)` → `VerifyReport` with per-step
  `stdout`/`stderr` (needed for the escalation model to debug root cause,
  not just a bare boolean)
- A required step failing stops the run there; a non-required step failing
  is recorded but doesn't block `overall_pass`
- `VerifyReport.verify_error` is set — separately from `overall_pass` — when
  the step itself couldn't run at all: a timeout, or a missing/non-executable
  command. Missing commands are detected portably: Unix shells return
  126/127, but Windows `cmd.exe` returns 1, so the runner also checks the
  executable via `shutil.which` rather than trusting the exit code alone.

Verified against 5 cases: all steps passing, a required step failing (blocks
the rest), a non-required step failing (doesn't block), a missing command,
and a step that times out.
