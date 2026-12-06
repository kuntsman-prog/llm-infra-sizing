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

There is no build step and no linter configured. `tests/test_web_parity.py` needs Node.js on PATH and is skipped otherwise.

## Architecture

**Pipeline (Python, `sizing/`):** `catalog` loads `config/models.yaml`, `config/gpus.yaml` (GPUs plus an `economics` block) and scenario YAMLs into dataclasses (`Model`, `GPU`, `Scenario`) and validates them → `memory` (weights and KV-cache bytes) and `perf` (roofline decode/prefill time, MoE expert fraction, TP comm overhead) → `plan.best_plan` tries TP = 1, 2, 4, 8, finds the largest batch meeting the per-token target by binary search, derives replica throughput and TTFT with a queueing term, adds an N+1 spare, and keeps the option with the fewest GPUs → `cost.estimate` turns a `Plan` into owned/cloud/API totals → `cli.report` prints the table and the verdict. `interactive.py` builds a `Scenario` from questions and calls `cli.report`.

Things that span files:
- A plan that cannot meet the targets is returned with `feasible=False` and `reasons`; the table shows the last reason. GPUs with `production: false` (RTX 4090) are shown but excluded from recommendations.
- Efficiency constants (`MEMORY_EFFICIENCY`, `COMPUTE_EFFICIENCY`, `TP_COMM_OVERHEAD`) live in `perf.py`; target utilization lives on `Scenario`; economic assumptions live in `config/gpus.yaml` and can be overridden per run (`calc` passes `econ_override`).
- Table order is defined once in `cli.SORT_KEYS` / `cli.sort_rows`: ascending by key, ties by owned cost, infeasible GPUs last in config order.

**Web version (`docs/index.html`)** is a single self-contained page (served by GitHub Pages from `/docs`) that reimplements the whole engine in JavaScript between the `// ENGINE START` and `// ENGINE END` markers, with its **own hard-coded copies** of `MODELS`, `GPUS`, `ECON` and `ASSUME`. It does not read the YAML. Consequences:
- Any change to formulas, catalog entries, economics defaults or sort rules must be made in both Python and the page.
- Rounding must match too: Python's built-in `round()` rounds halves to even, JavaScript's `Math.round()` rounds them up. Use `memory.round_half_up` in calculation code.
- `tests/web_engine.js` extracts the engine block, runs it in Node on a JSON scenario and returns per-GPU results plus row order for every sort key; `tests/test_web_parity.py` asserts that these match Python (`best_plan`, `estimate`, `sort_rows`) on all bundled scenarios and several variants. Code needed by the test has to stay inside the engine markers and be returned from the `new Function(...)` in `web_engine.js`.
- The page lets the user edit values that Python keeps as module constants or YAML (engine efficiency, target utilization, GPU prices, economics). Parity is checked only at defaults, except for the variants listed in `test_web_parity.py`.

**Reference numbers:** `tests/test_control.py` is a hand-computed worked example (assistant scenario on H100) that mirrors the «Контрольный пример» section in `GUIDE.ru.md`. The example table in both READMEs is the actual output of `scenario config/scenarios/assistant.yaml`. If a change moves these numbers or the row order, update the tests, the guide and both READMEs together.
