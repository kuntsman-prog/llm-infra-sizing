# LLM infrastructure sizing and a reference AI platform architecture

**English** | [Русский](README.ru.md)

[![tests](https://github.com/kuntsman-prog/llm-infra-sizing/actions/workflows/tests.yml/badge.svg)](https://github.com/kuntsman-prog/llm-infra-sizing/actions/workflows/tests.yml)

Two tools for the first stage of any AI platform, when you need to answer how many GPUs are needed, which ones, and what it will cost:

1. **Sizing calculator.** Given a model, quantization, load profile and target latency, it picks a configuration for different GPUs: tensor parallelism, batch size, number of replicas and servers. It compares the three-year cost of owned hardware, rented cloud GPUs and a provider API.
2. **Reference architecture of an AI platform built from scratch:** [AI_PLATFORM_ARCHITECTURE.md](AI_PLATFORM_ARCHITECTURE.md). What to build and what not to build yet, model strategy, LLM platform, knowledge and RAG, agents and their permissions, security and DR, cloud vs on-premise, phases, hiring order, risks.

Console output and scenario descriptions are in Russian.

## Web version

`docs/index.html` is the same calculator as a single page that runs in the browser: pick a preset scenario or enter your own load, and the GPU table, latency and three-year cost recalculate on every change. GPU prices and engineering assumptions (PUE, maintenance, discount rate, engine efficiency, target utilization) are editable on the page; the table can be reduced to business columns and sorted the same way as the CLI `--sort` flag. The page is in Russian and needs no server.

The page is published on GitHub Pages from the `/docs` folder of `main`: https://kuntsman-prog.github.io/llm-infra-sizing/. To publish a fork: Settings → Pages → Build and deployment → Deploy from a branch → `main`, folder `/docs`. A user guide for business stakeholders explaining every field with examples (in Russian): [GUIDE.ru.md](GUIDE.ru.md).

The page reimplements the engine in JavaScript, and `tests/test_web_parity.py` checks that it gives the same results as Python on several hundred cases: every model with every quantization and KV-cache type, each parameter alone at non-default and extreme values on all three bundled scenarios, and 400 random parameter sets. For each case it compares every GPU's plan and costs and the row order for every sort key; the model, GPU and economics catalogs and the calculation constants are compared field by field.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m sizing.cli ask                                         # enter parameters step by step
python -m sizing.cli calc --model qwen2.5-14b --quant fp8 --users 500 --prompt 1500 --gpu l40s --gpu h100-sxm
python -m sizing.cli calc --help                                 # all command-line parameters
python -m sizing.cli scenario config/scenarios/assistant.yaml   # ready-made scenario: enterprise RAG assistant
python -m sizing.cli scenario config/scenarios/assistant.yaml --sort ttft   # same calculation, fastest first
python -m sizing.cli calc --model qwen2.5-32b --quant int4 --users 2000 --discount-rate 0.15   # costs in today's money at 15% a year
python -m sizing.cli scenario config/scenarios/agents.yaml      # agent platform on a 70B model
python -m sizing.cli scenario config/scenarios/documents.yaml   # batch document review on MoE
python -m sizing.cli kv llama-3.1-70b --context 8000 --sequences 32
python -m sizing.cli models
python -m sizing.cli gpus
python -m pytest
```

Tests run in GitHub Actions on every pull request and push to `main`, on Python 3.11 and 3.12 with Node.js, so the web parity tests are never skipped there (`REQUIRE_NODE=1` turns a missing Node.js into an error). Locally, without Node.js, those tests are skipped.

The `ask` mode asks questions one by one: the default is shown in brackets, Enter keeps it, invalid input is asked again. At the end the parameters can be saved as a scenario and recalculated with `scenario`. A scenario can also be written in YAML by hand: model, quantization, number of users, requests per day, model calls per request, share of traffic in the peak hour, prompt and output length, target TTFT and time per output token, whether N+1 redundancy is needed.

The `--sort` flag of `calc` and `scenario` sets the order of table rows: `own` by three-year cost of owned hardware (the default), `cloud` by cloud cost, `gpus` by number of GPUs, `ttft` by time to first token. Rows are sorted in ascending order; ties put the cheaper owned option first. GPUs that cannot meet the targets always come last.

Inputs are checked by the same rules in the CLI, in scenario files, in `economics` of `config/gpus.yaml` and on the web page; an error names the field, the value received and the allowed range, for example: `доля трафика в пиковый час: получено 0,01; допустимо от 1/24 (около 0,0417) до 1`.

The model and GPU catalogs (`config/models.yaml`, `config/gpus.yaml`) are checked on load as well: every number against its range, unknown or missing keys (with a hint for a typo), and relations between fields: active parameters do not exceed the total, KV heads divide attention heads, a MoE model sets both expert fields, and a GPU's FP8 and FP4 throughput is not below the next wider format it supports. A format the GPU does not support is written as 0 or left out. A model or GPU name in a scenario or in `--model`/`--gpu` that is not in the catalog is reported with the list of known names.

## Example: enterprise RAG assistant

2,000 employees, 15 requests a day, 3,000-token prompts (retrieved document chunks), 350-token answers, Qwen2.5-32B in INT4, first token within 2 s, each next token within 60 ms, N+1 redundancy.

```
Memory: weights 17.1 GB; KV cache 256 KB per token, 0.88 GB per 3,350-token request

GPU           TP replicas GPUs batch TTFT,s ms/tok    own 3y   cloud 3y   API 3y   $/1M tok own
rtx-pro-6000   1        5    5    48   1.89     59      $97K      $289K     $48K          1.218
l40s           2        4    8    46   1.34     60     $142K      $252K     $48K          1.790
b200           1        2    2   163   0.46     33     $143K      $310K     $48K          1.792
b300           1        2    2   253   0.47     47     $158K      $352K     $48K          1.987
h100-sxm       1        3    3    60   0.99     33     $161K      $237K     $48K          2.028
rtx-4090       8        3   24   163   1.66     59     $177K      $315K     $48K          2.228  *lab only
h200           1        3    3   123   1.13     41     $181K      $315K     $48K          2.273
l4             8        5   40    35   1.62     59     $252K      $631K     $48K          3.168
a100-80gb      4        3   12   288   1.09     60     $358K      $568K     $48K          4.496
```

What the calculation shows:
- at this volume an API is cheapest, but only if data may be sent to the provider;
- among owned options, 5 × RTX PRO 6000 (a 96 GB Blackwell PCIe server card) is cheapest; 2 × B200 cost more but use two cards instead of five and reach the first token in 0.46 s;
- long RAG prompts make prefill, not generation, the bottleneck; hence the value of prefix caching.

| Scenario | Best owned option | Owned, 3 years | Cloud, 3 years | API, 3 years |
|---|---|---|---|---|
| RAG assistant, 2,000 employees, 32B INT4 | 5 × RTX PRO 6000 | $97K | from $237K | $48K |
| Agent platform, 300 users, 72B FP8 | 3 × B200 | $214K | from $465K | $192K |
| Reviewing 5,000 documents a day, MoE 30B | 2 × RTX PRO 6000 | $39K | from $34K | $114K |

GPU, rental and API prices in `config/gpus.yaml` and the scenarios are **indicative**: replace them with current commercial quotes before any decision.

## Method

**Memory.** Weights: parameters × bytes per parameter (FP16 2, FP8 1, INT4 and FP4 about 0.5 plus group scales). KV cache per token: 2 × layers × KV heads × head size × bytes. Grouped-query attention shrinks the KV cache several times: Llama 3.1 70B needs 320 KB per token instead of 2.5 MB with all heads. For MLA (DeepSeek-V3) and other compressed-attention schemes the KV cache per token is set explicitly, in the model catalog or manually (`--kv-kb`). The inference engine gets 90% of GPU memory, plus a per-GPU reserve.

**Generation (decode)** is memory-bandwidth bound: each step reads the weights and the KV cache of every request in the batch and emits one token per request. Batching therefore raises throughput almost for free until KV reads become comparable to weight reads. For MoE, the model accounts for more experts being touched as the batch grows.

**Prompt processing (prefill)** is compute bound: about 2 × active parameters FLOPs per token, but no faster than one read of all weights. FP8 and FP4 weights use the tensor-core throughput of that format where the GPU supports it (FP4 only on Blackwell); INT4 and INT8 are treated as weight-only quantization computed in FP16. Prefix caching (`--prefix-cache`) shrinks the part of the prompt to process: agent loops repeat 80–90% of it.

**Planning.** For TP = 1, 2, 4, 8: weights and KV cache must fit; the batch is the largest that meets the per-token target; replica throughput accounts for prefill pauses; replicas are derived from peak arrival rate and a 70% target utilization, plus a spare. Inter-GPU communication over PCIe costs more than over NVLink. The option with the fewest GPUs wins.

**Cost.** Owned: GPUs and their share of the server, electricity with PUE, maintenance at 10% a year. Inter-server networking, storage and rack space can be added as a share of hardware cost (`--infra-share`). Cloud: hourly rental around the clock or during working hours, or a reservation for the whole term at a discount (`--cloud-reserved`). API: price per input, output and cached tokens. An annual discount rate (`--discount-rate`, 0 by default) brings future payments to today's money: hardware is paid upfront, while electricity, maintenance, cloud and API are treated as equal monthly payments and discounted, so a higher rate makes the cloud and the API relatively cheaper. Staff costs are not included.

## Limitations

- This is a roofline estimate with ±30–50% accuracy. A load test on vLLM with real prompts is needed before purchasing.
- Efficiency factors (60% of memory bandwidth, 40% of compute) are typical for modern engines but depend on version, model and settings.
- Prefix caching reduces prompt-processing time but not KV-cache memory. Speculative decoding and disaggregated prefill/decode are not modelled: they improve results, so the estimate is conservative.
- Model parameters come from config.json; verify them for your model.
- RTX 4090 is shown for comparison only: the GeForce driver licence does not allow datacenter deployment, so the card is excluded from recommendations.

## Project structure

```
sizing/
  catalog.py   models, GPUs, scenarios; input and catalog validation rules
  memory.py    weight and KV cache memory
  perf.py      roofline estimate of decode and prefill, MoE
  plan.py      choosing TP, batch, replicas
  cost.py      owned hardware, cloud, API
  cli.py       command line: ask, calc, scenario, kv, models, gpus
  interactive.py  step-by-step parameter input
config/models.yaml      model parameters
config/gpus.yaml        GPU specs and economics
config/scenarios/       load scenarios
docs/index.html         web version of the calculator (GitHub Pages)
GUIDE.ru.md             calculator user guide (Russian)
AI_PLATFORM_ARCHITECTURE.md   reference AI platform architecture (English, Russian in .ru.md)
tests/                  automated tests:
  test_control.py              a worked example checked step by step (mirrors GUIDE.ru.md)
  test_web_parity.py           the web version matches Python in every result and in its catalogs
  test_validation.py           the same input rules in Python and on the page
  test_catalog_validation.py   checks of the model and GPU catalogs
  test_sizing.py, test_discount.py, test_sort.py   calculation, discounting, row order
  test_style.py                text rules of the repository
  web_engine.js                runs the page's engine in Node.js for the tests
  page tests need Node.js and are skipped without it; with REQUIRE_NODE=1 they fail instead
.github/workflows/tests.yml   CI: the tests on Python 3.11 and 3.12 with Node.js
```
