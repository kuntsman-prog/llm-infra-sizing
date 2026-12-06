# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A roofline-style LLM inference sizing calculator: given a model, quantization, load profile and latency targets, it picks tensor parallelism, batch, replicas and servers for each GPU in the catalog and compares 3-year cost of owned hardware, rented cloud GPUs and a provider API. The repo also holds a reference AI-platform architecture (`AI_PLATFORM_ARCHITECTURE*.md`) and a business-user guide (`GUIDE.ru.md`), which are prose, not code.

The user-facing language is Russian: CLI output, error messages, scenario YAML, code comments and docstrings, and the web page. Keep new user-facing strings and comments in Russian. `README.md` (English) and `README.ru.md` are parallel translations. Commit messages and PR descriptions are in English.

## Правила работы

- Каждая задача делается в отдельной ветке и попадает в `main` через PR. Напрямую в `main` не коммитить.
- Перед изменением кода сначала показать план и дождаться согласия.
- Новые функции добавляются только вместе с тестами. Перед коммитом все тесты (`python -m pytest`) должны проходить.
- `README.md` и `README.ru.md` обновлять вместе, в одном коммите.
- При изменении поведения (расчёт, каталоги, проверка ввода, CLI, страница, тесты, CI) перечитать `README.md`, `README.ru.md` и `GUIDE.ru.md` целиком и исправить устаревшие утверждения в том же PR. Числа, которые меняются от добавления тестов или случаев (сколько тестов проходит, сколько случаев сверяется), в этих документах не фиксировать.
- Во всех текстах репозитория, кроме самого CLAUDE.md, не использовать длинное тире «—». Это проверяет тест. Вместо тире двоеточие, запятая, скобки или отдельное предложение.

## Commands

```bash
pip install -r requirements.txt                      # PyYAML, pytest
python -m pytest                                     # all tests (pytest.ini sets testpaths=tests, pythonpath=.)
python -m pytest tests/test_sort.py                  # one file
python -m pytest "tests/test_sizing.py::test_gqa_matters"   # one test
python -m sizing.cli scenario config/scenarios/assistant.yaml [--gpu h100-sxm] [--sort own|cloud|gpus|ttft]
python -m sizing.cli calc --help                     # every load/cost parameter as a flag
python -m sizing.cli ask                             # interactive questions, can save a scenario YAML
```

There is no build step and no linter configured. `tests/test_web_parity.py` and the page tests in `tests/test_validation.py` need Node.js on PATH and are skipped otherwise; with `REQUIRE_NODE=1` a missing Node.js is a collection error instead (`tests/node_helper.py`). CI (`.github/workflows/tests.yml`) runs `python -m pytest -ra` on every PR and push to `main`, on Python 3.11 and 3.12 with Node 22 and `REQUIRE_NODE=1`.

## Architecture

**Pipeline (Python, `sizing/`):** `catalog` loads `config/models.yaml`, `config/gpus.yaml` (GPUs plus an `economics` block) and scenario YAMLs into dataclasses (`Model`, `GPU`, `Scenario`) and validates them → `memory` (weights and KV-cache bytes) and `perf` (roofline decode/prefill time, MoE expert fraction, TP comm overhead) → `plan.best_plan` tries TP = 1, 2, 4, 8, finds the largest batch meeting the per-token target by binary search, derives replica throughput and TTFT with a queueing term, adds an N+1 spare, and keeps the option with the fewest GPUs → `cost.estimate` turns a `Plan` into owned/cloud/API totals → `cli.report` prints the table and the verdict. `interactive.py` builds a `Scenario` from questions and calls `cli.report`.

Things that span files:
- A plan that cannot meet the targets is returned with `feasible=False` and `reasons`; the table shows the last reason. GPUs with `production: false` (RTX 4090) are shown but excluded from recommendations.
- Efficiency constants (`MEMORY_EFFICIENCY`, `COMPUTE_EFFICIENCY`, `TP_COMM_OVERHEAD`) live in `perf.py`; target utilization lives on `Scenario`; economic assumptions live in `config/gpus.yaml` and can be overridden per run (`calc` passes `econ_override`).
- Table order is defined once in `cli.SORT_KEYS` / `cli.sort_rows`: ascending by key, ties by owned cost, infeasible GPUs last in config order.

**Web version (`docs/index.html`)** is a single self-contained page (served by GitHub Pages from `/docs`) that reimplements the whole engine in JavaScript between the `// ENGINE START` and `// ENGINE END` markers, with its **own hard-coded copies** of `MODELS`, `GPUS`, `ECON` and `ASSUME`. It does not read the YAML. Consequences:
- Any change to formulas, catalog entries, economics defaults or sort rules must be made in both Python and the page.
- Input validation lives in one table per side: `SCENARIO_LIMITS` and `ECONOMICS_LIMITS` in `sizing/catalog.py`, `LIMITS` in the page engine. Validators and error messages (field, value received, allowed range, in Russian) are generated from them; never add a hand-written check. The model and GPU catalogs are checked the same way on load: `MODEL_LIMITS` and `GPU_LIMITS` for numbers, `MODEL_RULES` and `GPU_RULES` for relations between fields (each rule takes the whole entry and returns `(field, message)` or `None`), unknown keys are rejected with a close-match hint (`validate_entry`), and model/GPU names from scenarios and flags go through `check_name`. The GPU price rules also exist in the page's `LIMITS` (the GPU table is editable there) and are compared by `test_validation.py`; `tests/test_catalog_validation.py` covers the rest. `tests/test_validation.py` compares the tables field by field, probes both sides at every boundary, checks the form's `min`/`max`/`step` attributes, and fails if a numeric `Scenario` field or `economics` key has no rule. CLI output must stay encodable in cp1251 (the Windows console), so avoid characters like «≈» in messages.
- Rounding must match too: Python's built-in `round()` rounds halves to even, JavaScript's `Math.round()` rounds them up. Use `memory.round_half_up` in calculation code.
- `tests/web_engine.js` extracts the engine block and runs it in a single Node process on every case at once; it also dumps the page's catalogs and constants. `tests/test_web_parity.py` compares, per case, every GPU's plan and costs (TP, batch, replicas, GPUs, servers, TTFT, ms/token, capex, owned, cloud, API, tokens), the API total, the best owned and cloud option and the row order for every sort key against Python (`best_plan`, `estimate`, `sort_rows`). `test_catalogs_match` compares models, GPUs, economics and calculation constants field by field (run with `-s` to see the count). Code needed by the test has to stay inside the engine markers and be returned from the `new Function(...)` in `web_engine.js`.
- Cases: A, every model and every quantization/KV-dtype pair; B, each parameter alone at non-default and extreme values on every bundled scenario (`VARIATIONS`); C, 400 seeded random cases (`PARITY_SEED=<n> python -m pytest tests/test_web_parity.py` tries another seed). Page-only editable values (engine efficiency, target utilization, GPU prices, economics) are covered through these cases. A new field in `Model`, `GPU` or `economics` must be added to the field maps, or `test_catalog_mapping_covers_every_field` fails.

**Reference numbers:** `tests/test_control.py` is a hand-computed worked example (assistant scenario on H100) that mirrors the «Контрольный пример» section in `GUIDE.ru.md`. The example table in both READMEs is the actual output of `scenario config/scenarios/assistant.yaml`. If a change moves these numbers or the row order, update the tests, the guide and both READMEs together.
