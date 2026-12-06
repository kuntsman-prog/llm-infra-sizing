"""Веб-версия (docs/index.html) и Python дают одинаковые результаты.

Тест запускает расчётное ядро страницы через Node.js (tests/web_engine.js) один раз на все случаи;
если Node.js не установлен, тест пропускается (при REQUIRE_NODE=1 падает, см. tests/node_helper.py). Проверяются:
  A. каталоги моделей, GPU, экономики и константы расчёта поле в поле; каждая модель и каждая пара
     квантизации и типа KV-кэша;
  B. каждый параметр по отдельности в значениях, отличных от значений по умолчанию, включая крайние;
  C. случайные наборы параметров с фиксированным seed (другой seed: переменная окружения PARITY_SEED).
Чтобы добавить случай, допишите его в _cases_a, _cases_b или _cases_c.
"""
import dataclasses
import functools
import json
import math
import os
import random
import subprocess
from dataclasses import dataclass, field, replace

import pytest

from sizing import memory, perf, plan
from sizing.catalog import BYTES_PER_PARAM, ECONOMICS_LIMITS, KV_BYTES, QUANT_OVERHEAD, ROOT, SCENARIO_LIMITS, GPU, Model, \
    Scenario, load_gpus, load_models, load_scenario, validate
from sizing.cli import SORT_KEYS, sort_rows
from sizing.cost import HOURS_PER_YEAR, estimate
from sizing.plan import Plan, best_plan
from tests.node_helper import NODE, needs_node

pytestmark = needs_node

MODELS = load_models()
GPUS, ECON = load_gpus()
BASES = {p.stem: load_scenario(p) for p in sorted((ROOT / "config" / "scenarios").glob("*.yaml"))}
SEED = int(os.environ.get("PARITY_SEED", "20261206"))
RANDOM_CASES = 400
MIN_FEASIBLE_SHARE = 0.6   # доля случайных наборов, где подходит хотя бы один GPU: иначе наборы мало что проверяют
PRICE_FIELDS = {"price_usd": "price", "platform_usd_per_gpu": "platform", "cloud_usd_per_hour": "cloud"}


@dataclass
class Case:
    id: str
    base: str = "assistant"
    sc: dict = field(default_factory=dict)       # поля Scenario поверх базового сценария
    econ: dict = field(default_factory=dict)     # ключи economics из config/gpus.yaml
    eff: dict = field(default_factory=dict)      # memory, compute: эффективность движка, долями
    prices: dict = field(default_factory=dict)   # gpu -> {price_usd, platform_usd_per_gpu, cloud_usd_per_hour}

    def describe(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False)


def _scaled_prices(mult: float, names=None) -> dict:
    return {n: {k: getattr(g, k) * mult for k in PRICE_FIELDS} for n, g in GPUS.items() if names is None or n in names}


# ---------- A. Модели, квантизации, типы KV-кэша ----------

def _cases_a():
    cases = [Case(f"model-{m}-{q}", sc={"model": m, "quant": q, "kv_dtype": "fp8"}) for m in MODELS for q in ("fp8", "int4")]
    cases += [Case(f"quant-{q}-kv-{kv}", sc={"quant": q, "kv_dtype": kv}) for q in BYTES_PER_PARAM for kv in KV_BYTES]
    return cases


# ---------- B. По одному параметру ----------

VARIATIONS = {
    "users-50": ({"users": 50}, {}, {}, None),
    "users-20000": ({"users": 20000}, {}, {}, None),
    "calls-20": ({"llm_calls_per_request": 20}, {}, {}, None),
    "peak-0.05": ({"peak_hour_share": 0.05}, {}, {}, None),
    "peak-1": ({"peak_hour_share": 1.0}, {}, {}, None),
    "prompt-200": ({"avg_prompt_tokens": 200}, {}, {}, None),
    "prompt-32000": ({"avg_prompt_tokens": 32000}, {}, {}, None),
    "context-over-limit": ({"avg_prompt_tokens": 140000}, {}, {}, None),
    "output-50": ({"avg_output_tokens": 50}, {}, {}, None),
    "output-4000": ({"avg_output_tokens": 4000}, {}, {}, None),
    "ttft-0.3": ({"target_ttft_s": 0.3}, {}, {}, None),
    "ttft-60": ({"target_ttft_s": 60}, {}, {}, None),
    "tpot-15": ({"target_tpot_ms": 15}, {}, {}, None),
    "tpot-500": ({"target_tpot_ms": 500}, {}, {}, None),
    "ha-flip": ("ha", {}, {}, None),
    "always-flip": ("always_on", {}, {}, None),
    "days-1": ({"working_days_per_month": 1}, {}, {}, None),
    "days-31": ({"working_days_per_month": 31}, {}, {}, None),
    "prefix-0.5": ({"prefix_cache_hit": 0.5}, {}, {}, None),
    "prefix-0.99": ({"prefix_cache_hit": 0.99}, {}, {}, None),
    "kvkb-50": ({"kv_kb_per_token": 50.0}, {}, {}, None),
    "kvkb-500": ({"kv_kb_per_token": 500.0}, {}, {}, None),
    "api-cheap": ({"api_usd_per_m_input": 0.1, "api_usd_per_m_output": 0.1}, {}, {}, None),
    "api-expensive": ({"api_usd_per_m_input": 10.0, "api_usd_per_m_output": 10.0}, {}, {}, None),
    "api-cached-0": ({"prefix_cache_hit": 0.5, "api_usd_per_m_cached": 0.0}, {}, {}, None),
    "reserved-0": ({}, {"cloud_reserved": True, "reserved_discount": 0.0}, {}, None),
    "reserved-0.9": ({}, {"cloud_reserved": True, "reserved_discount": 0.9}, {}, None),
    "infra-0.5": ({}, {"infra_share": 0.5}, {}, None),
    "years-1": ({}, {"years": 1}, {}, None),
    "years-10": ({}, {"years": 10}, {}, None),
    "kwh-0": ({}, {"electricity_usd_per_kwh": 0.0}, {}, None),
    "kwh-0.4": ({}, {"electricity_usd_per_kwh": 0.4}, {}, None),
    "pue-1": ({}, {"pue": 1.0}, {}, None),
    "pue-2": ({}, {"pue": 2.0}, {}, None),
    "overhead-1": ({}, {"server_power_overhead": 1.0}, {}, None),
    "overhead-2.5": ({}, {"server_power_overhead": 2.5}, {}, None),
    "maint-0": ({}, {"maintenance_share_per_year": 0.0}, {}, None),
    "maint-0.3": ({}, {"maintenance_share_per_year": 0.3}, {}, None),
    "discount-0.05": ({}, {"discount_rate": 0.05}, {}, None),
    "discount-0.5": ({}, {"discount_rate": 0.5}, {}, None),
    "mem-eff-0.3": ({}, {}, {"memory": 0.3}, None),
    "mem-eff-1": ({}, {}, {"memory": 1.0}, None),
    "cmp-eff-0.1": ({}, {}, {"compute": 0.1}, None),
    "cmp-eff-1": ({}, {}, {"compute": 1.0}, None),
    "util-0.3": ({"target_utilization": 0.3}, {}, {}, None),
    "util-0.95": ({"target_utilization": 0.95}, {}, {}, None),
    "prices-x0.5": ({}, {}, {}, _scaled_prices(0.5)),
    "prices-x2": ({}, {}, {}, _scaled_prices(2.0)),
    "price-rtx-pro-6000-x4": ({}, {}, {}, _scaled_prices(4.0, {"rtx-pro-6000"})),
    # сочетания, которые проверял прежний тест
    "prefix-reserved-infra": ({"prefix_cache_hit": 0.8, "api_usd_per_m_cached": 0.1},
                              {"cloud_reserved": True, "reserved_discount": 0.4, "infra_share": 0.15}, {}, None),
    "fp4-kv-manual": ({"quant": "fp4", "kv_kb_per_token": 96.0}, {}, {}, None),
}


def _cases_b():
    cases = []
    for base, sc in BASES.items():
        for name, (sc_over, econ, eff, prices) in VARIATIONS.items():
            if isinstance(sc_over, str):   # переключатель: противоположное значению в сценарии
                sc_over = {sc_over: not getattr(sc, sc_over)}
            cases.append(Case(f"{base}-{name}", base, sc_over, econ, eff, prices or {}))
    for name in ("as-is", "prefix-reserved-infra"):
        sc_over, econ, eff, _ = VARIATIONS.get(name, ({}, {}, {}, None))
        cases.append(Case(f"deepseek-{name}", "agents", {"model": "deepseek-v3", "quant": "fp8", "kv_dtype": "fp8", **sc_over}, econ, eff))
    return [Case(f"{b}-as-is", b) for b in BASES] + cases


# ---------- C. Случайные наборы ----------

def _sig(x: float, digits: int = 3) -> float:
    return float(f"{x:.{digits}g}")


def _log_uniform(rnd: random.Random, lo: float, hi: float) -> float:
    return math.exp(rnd.uniform(math.log(lo), math.log(hi)))


def _lo(name: str) -> float:
    """Нижняя граница поля из таблицы проверки ввода, чтобы генератор не выходил за допустимые значения."""
    return (SCENARIO_LIMITS.get(name) or ECONOMICS_LIMITS[name]).min


def _random_case(rnd: random.Random, i: int) -> Case:
    sc = {
        "model": rnd.choice(sorted(MODELS)), "quant": rnd.choice(sorted(BYTES_PER_PARAM)), "kv_dtype": rnd.choice(sorted(KV_BYTES)),
        "users": round(_log_uniform(rnd, 1, 100000)), "requests_per_user_per_day": _sig(_log_uniform(rnd, 0.1, 50)),
        "llm_calls_per_request": _sig(rnd.uniform(1, 20)), "peak_hour_share": _sig(rnd.uniform(_lo("peak_hour_share"), 1)),
        "avg_prompt_tokens": round(_log_uniform(rnd, 50, 200000)), "avg_output_tokens": round(_log_uniform(rnd, 10, 8000)),
        "target_ttft_s": _sig(_log_uniform(rnd, 0.2, 120)), "target_tpot_ms": _sig(_log_uniform(rnd, 10, 1000)),
        "ha": rnd.random() < 0.5, "always_on": rnd.random() < 0.5, "working_days_per_month": rnd.randint(1, 31),
        "prefix_cache_hit": 0.0 if rnd.random() < 0.5 else _sig(rnd.uniform(0, 0.99), 2),
        "kv_kb_per_token": 0.0 if rnd.random() < 0.8 else _sig(_log_uniform(rnd, 10, 800)),
        "target_utilization": _sig(rnd.uniform(_lo("target_utilization"), 1), 2),
        "api_usd_per_m_input": _sig(_log_uniform(rnd, 0.05, 15)), "api_usd_per_m_output": _sig(_log_uniform(rnd, 0.1, 60)),
    }
    sc["api_usd_per_m_cached"] = None if rnd.random() < 0.5 else _sig(sc["api_usd_per_m_input"] * rnd.random())
    econ = {
        "years": rnd.randint(1, 10), "electricity_usd_per_kwh": _sig(rnd.uniform(0, 0.5), 2), "pue": _sig(rnd.uniform(1, 2.5), 2),
        "server_power_overhead": _sig(rnd.uniform(1, 3), 2), "maintenance_share_per_year": _sig(rnd.uniform(0, 0.3), 2),
        "infra_share": _sig(rnd.uniform(0, 0.5), 2), "cloud_reserved": rnd.random() < 0.3,
        "reserved_discount": _sig(rnd.uniform(0, 0.9), 2), "discount_rate": 0.0 if rnd.random() < 0.4 else _sig(rnd.uniform(0, 0.5), 2),
    }
    eff = {"memory": _sig(rnd.uniform(0.1, 1), 2), "compute": _sig(rnd.uniform(0.1, 1), 2)}
    prices = {}
    if rnd.random() < 0.3:
        for n, g in GPUS.items():
            prices[n] = {k: _sig(getattr(g, k) * _log_uniform(rnd, 0.3, 3)) for k in PRICE_FIELDS}
    return Case(f"random-{i:03d}", rnd.choice(sorted(BASES)), sc, econ, eff, prices)


def _cases_c():
    rnd = random.Random(SEED)
    return [_random_case(rnd, i) for i in range(RANDOM_CASES)]


CASES = {c.id: c for c in _cases_a() + _cases_b() + _cases_c()}
assert len(CASES) == len(_cases_a()) + len(_cases_b()) + RANDOM_CASES, "повторяющиеся имена случаев"


# ---------- Python и страница на одном случае ----------

def _materialize(case: Case):
    """Сценарий, экономика, GPU и эффективности для Python."""
    sc = validate(replace(BASES[case.base], **case.sc))
    econ = {**ECON, **case.econ}
    gpus = {n: replace(g, **case.prices.get(n, {})) for n, g in GPUS.items()}
    eff = {"memory": perf.MEMORY_EFFICIENCY, "compute": perf.COMPUTE_EFFICIENCY, **case.eff}
    return sc, econ, gpus, eff


def _web_payload(case: Case) -> dict:
    sc, econ, gpus, eff = _materialize(case)
    s = {
        # поля расчёта
        "model": sc.model, "quant": sc.quant, "kv": sc.kv_dtype, "users": sc.users, "rpd": sc.requests_per_user_per_day,
        "calls": sc.llm_calls_per_request, "peak": sc.peak_hour_share, "prompt": sc.avg_prompt_tokens,
        "output": sc.avg_output_tokens, "ttft": sc.target_ttft_s, "tpot": sc.target_tpot_ms, "ha": sc.ha,
        "always": sc.always_on, "days": sc.working_days_per_month, "prefixHit": sc.prefix_cache_hit, "kvKb": sc.kv_kb_per_token,
        # поля формы, которые проверяет validate() страницы (проценты, как в форме)
        "years": econ["years"], "pue": econ["pue"], "overhead": econ["server_power_overhead"],
        "maint": econ["maintenance_share_per_year"] * 100, "disc": econ["discount_rate"] * 100,
        "memEff": eff["memory"] * 100, "cmpEff": eff["compute"] * 100, "util": sc.target_utilization * 100,
        "prefixPct": sc.prefix_cache_hit * 100, "resDisc": econ["reserved_discount"] * 100, "infraPct": econ["infra_share"] * 100,
        "kwh": econ["electricity_usd_per_kwh"], "apiCached": sc.api_usd_per_m_cached,
    }
    web_econ = {
        "years": econ["years"], "kwh": econ["electricity_usd_per_kwh"], "pue": econ["pue"], "serverOverhead": econ["server_power_overhead"],
        "maintenance": econ["maintenance_share_per_year"], "discount": econ["discount_rate"], "infra": econ["infra_share"],
        "reserved": econ["cloud_reserved"], "reservedDiscount": econ["reserved_discount"],
        "apiIn": sc.api_usd_per_m_input if sc.api_usd_per_m_input is not None else econ["api_usd_per_m_input"],
        "apiOut": sc.api_usd_per_m_output if sc.api_usd_per_m_output is not None else econ["api_usd_per_m_output"],
        "apiCached": sc.api_usd_per_m_cached,
    }
    s["apiIn"], s["apiOut"] = web_econ["apiIn"], web_econ["apiOut"]
    prices = {n: {PRICE_FIELDS[k]: v for k, v in p.items()} for n, p in case.prices.items()}
    return {"id": case.id, "s": s, "econ": web_econ, "assume": {"memEff": eff["memory"], "cmpEff": eff["compute"],
            "util": sc.target_utilization}, "prices": prices}


@functools.cache
def _web() -> dict:
    payload = {"cases": [_web_payload(c) for c in CASES.values()]}
    res = subprocess.run([NODE, str(ROOT / "tests" / "web_engine.js")], input=json.dumps(payload),
                         capture_output=True, text=True, check=True, encoding="utf-8")
    return json.loads(res.stdout)


def _python(case: Case, monkeypatch) -> dict:
    sc, econ, gpus, eff = _materialize(case)
    monkeypatch.setattr(perf, "MEMORY_EFFICIENCY", eff["memory"])
    monkeypatch.setattr(perf, "COMPUTE_EFFICIENCY", eff["compute"])
    m = MODELS[sc.model]
    fits, rejected, rows = [], [], {}
    for name, g in gpus.items():
        p = best_plan(sc, m, g)
        if not p.feasible:
            rejected.append(name)
            rows[name] = None
            continue
        c = estimate(sc, g, p, econ)
        fits.append((name, g, p, c))
        rows[name] = {"tp": p.tp, "batch": p.batch, "replicas": p.replicas, "gpus": p.total_gpus, "nodes": p.nodes,
                      "ttft": p.ttft_s, "tpot_ms": p.tpot_ms, "capex": c.onprem_capex, "own": c.onprem_total,
                      "cloud": c.cloud_total, "api": c.api_total, "tokens_m": c.tokens_total_m}
    prod = [r for r in fits if r[1].production]
    return {
        "rows": rows,
        "order": {k: [r[0] for r in sort_rows(fits, k)] + rejected for k in SORT_KEYS},
        "api_total": estimate(sc, next(iter(gpus.values())), Plan(gpu="", feasible=False), econ).api_total,
        "best_own": min(prod, key=lambda r: r[3].onprem_total)[0] if prod else None,
        "best_cloud": min(prod, key=lambda r: r[3].cloud_total)[0] if prod else None,
    }


INT_FIELDS = ("tp", "batch", "replicas", "gpus", "nodes")
FLOAT_FIELDS = ("ttft", "tpot_ms", "capex", "own", "cloud", "api", "tokens_m")


@pytest.mark.parametrize("case_id", list(CASES))
def test_web_matches_python(case_id, monkeypatch):
    case = CASES[case_id]
    where = f"\nслучай: {case.describe()}"
    w = _web()["results"][case_id]
    assert w["invalid"] is None, f"страница отклонила ввод: {w['invalid']}{where}"
    py = _python(case, monkeypatch)
    assert set(w["rows"]) == set(py["rows"]), "списки GPU в веб-версии и в config/gpus.yaml различаются"
    for name, p in py["rows"].items():
        wr = w["rows"][name]
        assert (wr is None) == (p is None), f"{name}: подходит в {'Python' if p else 'веб-версии'}, но не в другой{where}"
        if p is None:
            continue
        for k in INT_FIELDS:
            assert wr[k] == p[k], f"{name}.{k}: python {p[k]}, web {wr[k]}{where}"
        for k in FLOAT_FIELDS:
            assert wr[k] == pytest.approx(p[k], rel=1e-9), f"{name}.{k}: python {p[k]}, web {wr[k]}{where}"
    assert w["api_total"] == pytest.approx(py["api_total"], rel=1e-9), f"итог API{where}"
    assert (w["best_own"], w["best_cloud"]) == (py["best_own"], py["best_cloud"]), f"лучший вариант{where}"
    assert w["order"] == py["order"], f"порядок строк{where}"


def test_random_cases_are_informative():
    rows = [_web()["results"][c]["rows"] for c in CASES if c.startswith("random-")]
    share = sum(any(r is not None for r in x.values()) for x in rows) / len(rows)
    assert share >= MIN_FEASIBLE_SHARE, f"хотя бы один GPU подходит только в {share:.0%} случайных наборов"


# ---------- A. Каталоги и константы поле в поле ----------

MODEL_FIELDS = {"params": "params_b", "active": "active_params_b", "layers": "layers", "heads": "attention_heads",
                "kvHeads": "kv_heads", "headDim": "head_dim", "maxCtx": "max_context", "experts": "experts",
                "expertsPerToken": "experts_per_token", "kvFp16": "kv_bytes_per_token_fp16"}
GPU_FIELDS = {"vram": "vram_gb", "bw": "bandwidth_tbs", "tflops": "fp16_tflops", "fp8": "fp8_tflops", "fp4": "fp4_tflops",
              "tdp": "tdp_w", "price": "price_usd", "platform": "platform_usd_per_gpu", "cloud": "cloud_usd_per_hour",
              "link": "interconnect", "production": "production"}
GPU_TEXT_ONLY = {"name", "note"}   # имя ключа и пояснение не участвуют в расчёте
ECON_FIELDS = {"years": "years", "kwh": "electricity_usd_per_kwh", "pue": "pue", "serverOverhead": "server_power_overhead",
               "maintenance": "maintenance_share_per_year", "apiIn": "api_usd_per_m_input", "apiOut": "api_usd_per_m_output",
               "infra": "infra_share", "reserved": "cloud_reserved", "reservedDiscount": "reserved_discount",
               "discount": "discount_rate"}


def compare_catalogs(web: dict) -> tuple[int, list[str]]:
    """Сравнивает каталоги и константы страницы с Python; возвращает число полей и список расхождений."""
    checked, diffs = 0, []

    def same(label, py, w):
        nonlocal checked
        checked += 1
        if py != w:
            diffs.append(f"{label}: python {py!r}, web {w!r}")

    for kind, py_names, web_names in (("модели", set(MODELS), set(web["MODELS"])), ("GPU", set(GPUS), set(web["GPUS"]))):
        for n in sorted(py_names ^ web_names):
            diffs.append(f"{kind}: {n} есть только в {'Python' if n in py_names else 'веб-версии'}")
    for n in sorted(set(MODELS) & set(web["MODELS"])):
        for wk, pk in MODEL_FIELDS.items():
            same(f"{n}.{pk}", getattr(MODELS[n], pk), web["MODELS"][n].get(wk, 0))
    for n in sorted(set(GPUS) & set(web["GPUS"])):
        for wk, pk in GPU_FIELDS.items():
            same(f"{n}.{pk}", getattr(GPUS[n], pk), web["GPUS"][n].get(wk))
    for wk, pk in ECON_FIELDS.items():
        same(f"economics.{pk}", ECON.get(pk), web["ECON"].get(wk))
    for label, py, w in (("BYTES_PER_PARAM", BYTES_PER_PARAM, web["BYTES_PER_PARAM"]), ("QUANT_OVERHEAD", QUANT_OVERHEAD, web["QUANT_OVERHEAD"]),
                         ("KV_BYTES", KV_BYTES, web["KV_BYTES"]), ("TP_COMM_OVERHEAD", perf.TP_COMM_OVERHEAD, web["TP_COMM"])):
        for k in sorted(set(py) | set(w)):
            same(f"{label}.{k}", py.get(k), w.get(k))
    same("VRAM_UTILIZATION", memory.VRAM_UTILIZATION, web["VRAM_UTIL"])
    same("RUNTIME_RESERVE_GB", memory.RUNTIME_RESERVE_GB, web["RUNTIME_RESERVE_GB"])
    same("TP_OPTIONS", list(plan.TP_OPTIONS), web["TP_OPTIONS"])
    same("GPUS_PER_NODE", plan.GPUS_PER_NODE, web["GPUS_PER_NODE"])
    same("HOURS_PER_YEAR", HOURS_PER_YEAR, web["HOURS_PER_YEAR"])
    same("MEMORY_EFFICIENCY", perf.MEMORY_EFFICIENCY, web["ASSUME"]["memEff"])
    same("COMPUTE_EFFICIENCY", perf.COMPUTE_EFFICIENCY, web["ASSUME"]["cmpEff"])
    same("target_utilization по умолчанию", Scenario.__dataclass_fields__["target_utilization"].default, web["ASSUME"]["util"])
    same("ключи сортировки", list(SORT_KEYS), web["SORT_KEYS"])
    return checked, diffs


def test_catalogs_match():
    checked, diffs = compare_catalogs(_web()["catalog"])
    print(f"\nКаталоги и константы: сравнено полей {checked}, расхождений {len(diffs)}")
    assert not diffs, f"расхождений {len(diffs)} из {checked} полей:\n" + "\n".join(diffs)


def test_catalog_mapping_covers_every_field():
    """Новое поле в Model, GPU или economics должно попасть в сравнение каталогов."""
    assert set(MODEL_FIELDS.values()) | {"name"} == {f.name for f in dataclasses.fields(Model)}
    assert set(GPU_FIELDS.values()) | GPU_TEXT_ONLY == {f.name for f in dataclasses.fields(GPU)}
    assert set(ECON_FIELDS.values()) == set(ECON)
    web = _web()["catalog"]
    assert all(set(m) <= set(MODEL_FIELDS) for m in web["MODELS"].values())
    assert all(set(g) <= set(GPU_FIELDS) for g in web["GPUS"].values())
    assert set(web["ECON"]) == set(ECON_FIELDS)
