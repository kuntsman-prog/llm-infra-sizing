"""Проверка ввода: одинаковые правила в Python и в веб-версии.

Правила записаны в таблицах SCENARIO_LIMITS и ECONOMICS_LIMITS (sizing/catalog.py) и LIMITS (docs/index.html).
Тесты сверяют таблицы поле в поле, сравнивают поведение обеих сторон на границах каждого правила,
атрибуты полей формы, полноту таблиц и готовые данные (сценарии, economics, пресеты страницы).
Тесты страницы запускают её ядро через Node.js (tests/web_engine.js) и пропускаются без Node.js.
"""
import dataclasses
import functools
import json
import math
import re
import shutil
import subprocess
import typing
from dataclasses import replace

import pytest

from sizing import perf
from sizing.catalog import (ECONOMICS_FLAGS, ECONOMICS_LIMITS, GPU_LIMITS, ROOT, SCENARIO_LIMITS, Limit, Scenario, ValidationError,
                            format_number, limit_violation, load_gpus, load_scenario, validate, validate_economics)
from sizing.cli import CALC_FLAGS, main

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js не установлен")
HTML = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
SCENARIOS = sorted((ROOT / "config" / "scenarios").glob("*.yaml"))
BASE = load_scenario(ROOT / "config" / "scenarios" / "assistant.yaml")
_, ECON = load_gpus()

# Поля страницы без пары в Python: эффективности движка (в Python это константы)
PAGE_ONLY = {"memory_efficiency", "compute_efficiency"}
# Цены GPU: на странице их можно изменить в таблице GPU, в Python правило в GPU_LIMITS (проверка config/gpus.yaml)
GPU_PRICES = {"price_usd", "platform_usd_per_gpu", "cloud_usd_per_hour"}
PAGE_ONLY_BASE = {"memory_efficiency": perf.MEMORY_EFFICIENCY, "compute_efficiency": perf.COMPUTE_EFFICIENCY}
# Цены API по умолчанию в economics: то же правило, что у цен API в сценарии; на странице одно поле на оба
ECON_ALIASES = {"api_usd_per_m_input", "api_usd_per_m_output"}
PY_LIMITS = {**SCENARIO_LIMITS, **{k: v for k, v in ECONOMICS_LIMITS.items() if k not in ECON_ALIASES}}
FIELD_MAP = {"min": "min", "max": "max", "min_inclusive": "minIn", "max_inclusive": "maxIn", "integer": "integer",
             "optional": "optional", "label": "label", "min_text": "minText", "hint": "hint"}


def _from_json(v):
    return {"inf": math.inf, "-inf": -math.inf}.get(v, v) if isinstance(v, str) else v


def _web(probes=(), messages=()) -> dict:
    payload = {"cases": [], "probes": list(probes), "messages": list(messages)}
    res = subprocess.run([NODE, str(ROOT / "tests" / "web_engine.js")], input=json.dumps(payload),
                         capture_output=True, text=True, check=True, encoding="utf-8")
    return json.loads(res.stdout)


@functools.cache
def _web_limits() -> dict:
    raw = _web()["catalog"]["LIMITS"]
    return {n: {k: _from_json(v) for k, v in lim.items()} for n, lim in raw.items()}


# ---------- 1. Таблицы поле в поле ----------

def compare_limit_tables(web: dict) -> tuple[int, list[str]]:
    checked, diffs = 0, []
    py_all = {**PY_LIMITS, **{n: GPU_LIMITS[n] for n in GPU_PRICES}}
    for n in sorted(set(py_all) ^ (set(web) - PAGE_ONLY)):
        diffs.append(f"{n}: правило есть только в {'Python' if n in py_all else 'веб-версии'}")
    for n in sorted(set(py_all) & set(web)):
        for pk, wk in FIELD_MAP.items():
            checked += 1
            py, w = getattr(py_all[n], pk), web[n][wk]
            if py != w:
                diffs.append(f"{n}.{pk}: python {py!r}, web {w!r}")
    for n in sorted(ECON_ALIASES):
        checked += 1
        if ECONOMICS_LIMITS[n] != SCENARIO_LIMITS[n]:
            diffs.append(f"economics.{n}: правило отличается от правила сценария")
    return checked, diffs


@needs_node
def test_limit_tables_match():
    checked, diffs = compare_limit_tables(_web_limits())
    print(f"\nПравила проверки ввода: сравнено полей {checked}, расхождений {len(diffs)}")
    assert not diffs, f"расхождений {len(diffs)} из {checked} полей:\n" + "\n".join(diffs)


# ---------- 2. Поведение на границах ----------

def _page_base() -> dict:
    """Поля формы страницы с допустимыми значениями из сценария ассистента и economics."""
    s = {"model": BASE.model, "quant": BASE.quant, "kv": BASE.kv_dtype, "ha": BASE.ha, "always": BASE.always_on}
    for n, lim in _web_limits().items():
        if "gpu" in lim:
            continue
        v = getattr(BASE, n) if n in SCENARIO_LIMITS else ECON[n] if n in ECONOMICS_LIMITS else PAGE_ONLY_BASE[n]
        s[lim["key"]] = None if v is None else v * lim["scale"]
    return s


def _probe_values(lim: Limit) -> list:
    values = [None]
    for b in (lim.min, lim.max):
        if math.isfinite(b):
            d = 1e-6 * max(1.0, abs(b))
            values += [b - d, b, b + d]
    if math.isfinite(lim.min) and lim.integer:
        values.append(lim.min + 0.5)
    if not math.isfinite(lim.max):
        values.append(1e9)
    return values


def _python_check(name: str, v):
    try:
        if name in SCENARIO_LIMITS:
            validate(replace(BASE, **{name: v}))
        else:
            validate_economics({**ECON, name: v})
    except ValidationError as exc:
        return exc.field, exc.message
    return None


@needs_node
def test_boundaries_agree():
    web_limits = _web_limits()
    base = _page_base()
    assert _python_check("users", BASE.users) is None
    probes, expected = [], {}
    for n, lim in PY_LIMITS.items():
        w = web_limits[n]
        for i, v in enumerate(_probe_values(lim)):
            pid = f"{n}#{i}"
            probes.append({"id": pid, "s": {**base, w["key"]: None if v is None else v * w["scale"]}})
            expected[pid] = (n, v, _python_check(n, v))
    probes.append({"id": "base", "s": base})
    got = _web(probes=probes)["validations"]
    assert got["base"] is None, f"страница отклонила допустимые значения: {got['base']}"
    diffs = []
    for pid, (n, v, py) in expected.items():
        w, scale = got[pid], web_limits[n]["scale"]
        if (py is None) != (w is None):
            diffs.append(f"{n} = {v!r}: python {'принимает' if py is None else 'отклоняет'}, "
                         f"web {'принимает' if w is None else 'отклоняет'}")
        elif py is not None:
            if py[0] != n or w["field"] != web_limits[n]["key"]:
                diffs.append(f"{n} = {v!r}: ошибка указывает на другое поле: python {py[0]}, web {w['field']}")
            elif scale == 1 and py[1] != w["msg"]:
                diffs.append(f"{n} = {v!r}: сообщения различаются:\n  python: {py[1]}\n  web:    {w['msg']}")
            elif scale != 1 and not (w["msg"].startswith(PY_LIMITS[n].label) and "%" in w["msg"]):
                diffs.append(f"{n} = {v!r}: сообщение страницы без названия поля или процентов: {w['msg']}")
    print(f"\nПроверка на границах: проб {len(expected)} по {len(PY_LIMITS)} полям, расхождений {len(diffs)}")
    assert not diffs, "\n".join(diffs)


@needs_node
def test_gpu_price_boundaries_agree():
    """Цены GPU на странице проверяются по отдельности (limitViolation), сообщения совпадают с Python."""
    messages, expected = [], {}
    for n in sorted(GPU_PRICES):
        for i, v in enumerate(_probe_values(GPU_LIMITS[n])):
            if v is None:
                continue
            mid = f"{n}#{i}"
            messages.append({"id": mid, "name": n, "v": v})
            expected[mid] = limit_violation(GPU_LIMITS[n], v)
    got = _web(messages=messages)["messages"]
    diffs = [f"{mid}: python {expected[mid]!r}, web {got[mid]!r}" for mid in expected if got[mid] != expected[mid]]
    assert not diffs, "\n".join(diffs)
    assert any(expected.values()) and not all(expected.values())


NUMBERS = [0.1, 1 / 3, 2 / 3, 0.1 + 0.2, 1e-5, 1e-7, 123456.789, 1234567.891, 999999999999.5, 2.5, 7, 1e9, 1 / 24]


@needs_node
def test_number_format_agrees():
    # KV-кэш на токен: нижняя граница 0, поэтому любое отрицательное число даёт сообщение с ним
    messages = [{"id": str(i), "name": "kv_kb_per_token", "v": -x} for i, x in enumerate(NUMBERS)]
    got = _web(messages=messages)["messages"]
    for i, x in enumerate(NUMBERS):
        assert got[str(i)] == limit_violation(SCENARIO_LIMITS["kv_kb_per_token"], -x), x


@pytest.mark.parametrize("x,text", [(0.1, "0,1"), (1 / 3, "0,333333333333"), (1e-5, "0,00001"), (2.0, "2"),
                                    (123456.789, "123456,789"), (0.1 + 0.2, "0,3"), (-1e-7, "-0,0000001")])
def test_format_number(x, text):
    assert format_number(x) == text


# ---------- 3. Атрибуты полей формы ----------

def _inputs() -> dict:
    form = HTML.split('<form class="panel" id="form"')[1].split("</form>")[0]
    out = {}
    for tag in re.findall(r"<input [^>]*>", form):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', tag))
        if attrs.get("type") == "number":
            out[attrs["id"]] = attrs
    return out


@needs_node
def test_form_attributes_match_limits():
    inputs, diffs = _inputs(), []
    by_input = {lim["input"]: (n, lim) for n, lim in _web_limits().items() if "input" in lim}
    for i in sorted(set(inputs) - set(by_input)):
        diffs.append(f"поле формы {i}: нет правила в LIMITS")
    for i, (n, lim) in sorted(by_input.items()):
        attrs = inputs.get(i)
        if attrs is None:
            diffs.append(f"{n}: в форме нет поля {i}")
            continue
        # Атрибуты задают стрелки поля, а отклоняет значение проверка в validate().
        # max: стрелки не должны выводить за правило. Включительная граница: max равен ей; строгая: max
        # строго меньше её (последнее допустимое значение). min: равен границе правила.
        for attr, bound, inclusive in (("min", lim["min"], lim["minIn"]), ("max", lim["max"], lim["maxIn"])):
            html = float(attrs[attr]) if attr in attrs else None
            want = bound * lim["scale"]
            same = html is not None and math.isclose(html, want, rel_tol=1e-12, abs_tol=1e-12)
            if not math.isfinite(bound):
                if html is not None:
                    diffs.append(f"{i}: {attr}={attrs[attr]}, а в правиле границы нет")
            elif attr == "max" and not inclusive:
                if html is None or not html < want:
                    diffs.append(f"{i}: max={attrs.get(attr)}, а значения от {want:g} правило не допускает")
            elif not same:
                diffs.append(f"{i}: {attr}={attrs.get(attr)}, по правилу {want:g}")
        if lim["integer"] != (attrs.get("step") == "1"):
            diffs.append(f"{i}: step={attrs.get('step')}, а поле {'целое' if lim['integer'] else 'дробное'}")
    assert not diffs, "\n".join(diffs)


# ---------- 4. Полнота таблиц ----------

def _is_number(tp) -> bool:
    args = typing.get_args(tp) or (tp,)
    return any(a in (int, float) for a in args)


def test_every_numeric_field_has_a_rule():
    hints = typing.get_type_hints(Scenario)
    numeric = {f.name for f in dataclasses.fields(Scenario) if _is_number(hints[f.name])}
    assert numeric == set(SCENARIO_LIMITS), f"без правила: {numeric - set(SCENARIO_LIMITS)}; лишние: {set(SCENARIO_LIMITS) - numeric}"
    assert set(ECON) == set(ECONOMICS_LIMITS) | ECONOMICS_FLAGS, "ключ economics без правила или правило без ключа"


def test_calc_flags_cover_scenario_rules():
    # Ошибка в calc называет флаг: у каждого поля, которое calc задаёт флагом, флаг должен быть в CALC_FLAGS
    from_flags = set(SCENARIO_LIMITS) - {"working_days_per_month", "target_utilization"}   # в calc нет таких флагов
    assert from_flags <= set(CALC_FLAGS)


# ---------- 5. Готовые данные ----------

@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_bundled_scenarios_pass(path):
    load_scenario(path)


def test_economics_passes():
    validate_economics(ECON)


@needs_node
def test_page_presets_and_defaults_pass():
    limits = _web_limits()
    by_key = {lim["key"]: (n, lim) for n, lim in limits.items() if "key" in lim}
    js = HTML.split("const PRESETS = ")[1].split("\n};")[0] + "\n}"
    presets = json.loads(subprocess.run([NODE, "-e", f"process.stdout.write(JSON.stringify({js}))"],
                                        capture_output=True, text=True, check=True, encoding="utf-8").stdout)
    errors = []
    for name, preset in presets.items():
        for k, v in preset.items():
            if k in by_key and v != "" and by_key[k][0] in PY_LIMITS:
                n, lim = by_key[k]
                msg = limit_violation(PY_LIMITS[n], v / lim["scale"])
                if msg:
                    errors.append(f"пресет {name}: {msg}")
    by_input = {lim["input"]: (n, lim) for n, lim in limits.items() if "input" in lim}
    for i, attrs in _inputs().items():
        if "value" in attrs and i in by_input and by_input[i][0] in PY_LIMITS:
            n, lim = by_input[i]
            msg = limit_violation(PY_LIMITS[n], float(attrs["value"]) / lim["scale"])
            if msg:
                errors.append(f"значение по умолчанию в поле {i}: {msg}")
    assert not errors, "\n".join(errors)


# ---------- 6. Сообщения в командной строке ----------

@pytest.mark.parametrize("args,flag,parts", [
    (["--peak-share", "0.01"], "--peak-share", ["доля трафика в пиковый час", "получено 0,01", "1/24"]),
    (["--users", "0"], "--users", ["число пользователей", "получено 0", "целое число не меньше 1"]),
    (["--reserved-discount", "1.5"], "--reserved-discount", ["скидка за резерв в облаке", "получено 1,5", "от 0 до 0,9"]),
    (["--api-in", "-5"], "--api-in", ["цена API за 1М входных токенов", "получено -5", "не меньше 0"]),
    (["--discount-rate", "1.5"], "--discount-rate", ["ставка дисконтирования", "получено 1,5", "от 0 до 1"]),
    (["--prefix-cache", "1"], "--prefix-cache", ["доля промпта из кэша префиксов", "получено 1", "от 0 до 0,99",
                                                  "весь промпт из кэша не берётся"]),
])
def test_calc_error_names_flag_value_and_range(capsys, args, flag, parts):
    assert main(["calc"] + args) == 2
    out = capsys.readouterr().out
    assert out.startswith("ошибка в параметрах: ") and f"(флаг {flag})" in out
    for p in parts:
        assert p in out


def test_scenario_error_names_field_and_file(capsys, tmp_path):
    text = (ROOT / "config" / "scenarios" / "assistant.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("peak_hour_share: 0.2", "peak_hour_share: 0.01"), encoding="utf-8")
    assert main(["scenario", str(bad)]) == 2
    out = capsys.readouterr().out
    assert "получено 0,01" in out and f"поле peak_hour_share в {bad}" in out


def test_economics_error_names_key():
    with pytest.raises(ValidationError) as exc:
        validate_economics({**ECON, "pue": 0.9}, where="config/gpus.yaml, economics")
    assert exc.value.field == "pue" and "получено 0,9" in str(exc.value) and "не меньше 1" in str(exc.value)
    with pytest.raises(ValidationError):
        validate_economics({**ECON, "cloud_reserved": "yes"})


def test_ask_accepts_fp4_and_asks_again_on_bad_value(monkeypatch, capsys):
    from sizing import interactive
    answers = iter(["", "fp4", "", "0", "100", "", "", "0.01", "0.3"] + [""] * 20)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(interactive, "report", lambda sc, only: 0)
    captured = {}
    real_validate = interactive.validate
    monkeypatch.setattr(interactive, "validate", lambda sc: captured.setdefault("sc", real_validate(sc)))
    interactive.run()
    out = capsys.readouterr().out
    sc = captured["sc"]
    assert sc.quant == "fp4" and sc.users == 100 and sc.peak_hour_share == 0.3
    assert "число пользователей: получено 0" in out and "доля трафика в пиковый час: получено 0,01" in out
