"""Проверка каталогов моделей и GPU (config/models.yaml, config/gpus.yaml).

Числовые поля проверяются по таблицам MODEL_LIMITS и GPU_LIMITS, связи между полями по MODEL_RULES и GPU_RULES
(sizing/catalog.py). Неверный каталог даёт ValidationError с именем файла, записи и поля, а не TypeError или KeyError.
"""
import dataclasses
import math
import typing

import pytest
import yaml

from sizing.catalog import (GPU, GPU_LIMITS, GPUS_PATH, MODEL_LIMITS, MODELS_PATH, ROOT, Model, ValidationError,
                            load_gpus, load_models)
from sizing.cli import main
from sizing.perf import compute_tflops

RAW_MODELS = yaml.safe_load(MODELS_PATH.read_text(encoding="utf-8"))
RAW_GPUS = yaml.safe_load(GPUS_PATH.read_text(encoding="utf-8"))
DENSE, MOE = "qwen2.5-7b", "qwen3-30b-a3b"


def _write(tmp_path, data: dict, name: str):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def models_with(tmp_path, key: str, **changes):
    """Каталог моделей, в котором у записи key изменены поля (None: поле удалено)."""
    entry = {**RAW_MODELS["models"][key], **changes}
    entry = {k: v for k, v in entry.items() if v is not None}
    return _write(tmp_path, {"models": {key: entry}}, "models.yaml")


def gpus_with(tmp_path, key: str, **changes):
    entry = {**RAW_GPUS["gpus"][key], **changes}
    entry = {k: v for k, v in entry.items() if v is not None}
    return _write(tmp_path, {"gpus": {key: entry}, "economics": RAW_GPUS["economics"]}, "gpus.yaml")


def model_error(tmp_path, key=DENSE, **changes) -> ValidationError:
    with pytest.raises(ValidationError) as exc:
        load_models(models_with(tmp_path, key, **changes))
    return exc.value


def gpu_error(tmp_path, key="h100-sxm", **changes) -> ValidationError:
    with pytest.raises(ValidationError) as exc:
        load_gpus(gpus_with(tmp_path, key, **changes))
    return exc.value


# ---------- Каталоги из репозитория ----------

def test_bundled_catalogs_pass():
    assert len(load_models()) == len(RAW_MODELS["models"])
    assert len(load_gpus()[0]) == len(RAW_GPUS["gpus"])


# ---------- Полнота таблиц ----------

def _numeric(cls) -> set[str]:
    hints = typing.get_type_hints(cls)
    return {f.name for f in dataclasses.fields(cls) if hints[f.name] in (int, float)}


@pytest.mark.parametrize("cls,limits", [(Model, MODEL_LIMITS), (GPU, GPU_LIMITS)], ids=["models", "gpus"])
def test_every_numeric_field_has_a_rule(cls, limits):
    numeric = _numeric(cls)
    assert numeric == set(limits), f"без правила: {numeric - set(limits)}; лишние: {set(limits) - numeric}"


# ---------- Границы каждого числового поля ----------

def _boundary_cases(limits: dict):
    """(поле, значение, принимается ли) у нижней границы каждого правила."""
    for name, lim in limits.items():
        if not math.isfinite(lim.min):
            continue
        step = 1 if lim.integer else 1e-6
        yield name, lim.min - step, False
        yield name, lim.min, lim.min_inclusive
        if lim.integer:
            yield name, lim.min + 0.5, False
        yield name, "много", False


# Основа подобрана так, чтобы значения на границе не нарушали связи между полями: одна голова внимания
# и одна голова KV (делимость), плотная модель (оба поля экспертов 0).
MODEL_BASE = {**RAW_MODELS["models"][DENSE], "attention_heads": 1, "kv_heads": 1}


@pytest.mark.parametrize("name,value,ok", list(_boundary_cases(MODEL_LIMITS)),
                         ids=lambda x: str(x))
def test_model_limits_at_boundaries(tmp_path, name, value, ok):
    path = _write(tmp_path, {"models": {"m": {**MODEL_BASE, name: value}}}, "models.yaml")
    if ok:
        load_models(path)
        return
    with pytest.raises(ValidationError) as exc:
        load_models(path)
    e = exc.value
    assert e.field == name, str(e)
    assert e.message.startswith(MODEL_LIMITS[name].label)
    assert "получено" in e.message and ("допустимо" in e.message or "ожидается число" in e.message)
    assert e.where.endswith("models.yaml, модель m")


@pytest.mark.parametrize("name,value,ok", list(_boundary_cases(GPU_LIMITS)),
                         ids=lambda x: str(x))
def test_gpu_limits_at_boundaries(tmp_path, name, value, ok):
    # У A100 нет FP8 и FP4, поэтому значения FP16 на границе не задевают связь между форматами
    path = gpus_with(tmp_path, "a100-80gb", **{name: value})
    if ok:
        load_gpus(path)
        return
    with pytest.raises(ValidationError) as exc:
        load_gpus(path)
    e = exc.value
    assert e.field == name, str(e)
    assert e.message.startswith(GPU_LIMITS[name].label)
    assert e.where.endswith("gpus.yaml, GPU a100-80gb")


def test_message_names_file_entry_field_value_and_range(tmp_path):
    e = model_error(tmp_path, head_dim=0)
    assert str(e) == ("размер головы внимания: получено 0; допустимо целое число не меньше 1 "
                      "(поле head_dim в " + e.where + ")")
    assert e.where == f"{tmp_path / 'models.yaml'}, модель {DENSE}"


def test_where_is_relative_inside_repo():
    """Ошибка в каталоге репозитория называет путь от корня, как в документации."""
    from sizing.catalog import _display_path
    assert _display_path(MODELS_PATH) == "config/models.yaml"
    assert _display_path(GPUS_PATH) == "config/gpus.yaml"


# ---------- Связи между полями модели ----------

def test_active_params_not_above_total(tmp_path):
    e = model_error(tmp_path, active_params_b=8.0)
    assert e.field == "active_params_b"
    assert "получено 8" in e.message and "не больше всего параметров (7,6)" in e.message


def test_kv_heads_must_divide_attention_heads(tmp_path):
    e = model_error(tmp_path, kv_heads=3)   # 28 голов внимания
    assert e.field == "kv_heads" and "делитель числа голов внимания (28)" in e.message
    e = model_error(tmp_path, kv_heads=56)
    assert e.field == "kv_heads"


def test_dense_model_needs_both_expert_fields_zero(tmp_path):
    e = model_error(tmp_path, experts_per_token=8)
    assert e.field == "experts_per_token" and "при числе экспертов 0" in e.message


def test_moe_model_needs_both_expert_fields(tmp_path):
    e = model_error(tmp_path, MOE, experts_per_token=0)
    assert e.field == "experts_per_token" and "у MoE оба больше 0" in e.message


def test_experts_per_token_not_above_experts(tmp_path):
    e = model_error(tmp_path, MOE, experts_per_token=129)
    assert e.field == "experts_per_token" and "не больше числа экспертов (128)" in e.message


# ---------- Связи между форматами GPU ----------

def test_absent_format_is_zero_or_omitted():
    """Отсутствие аппаратной поддержки формата в каталоге: поле не указано (по умолчанию 0) или 0.
    Тогда расчёт идёт в FP16."""
    raw, gpus = RAW_GPUS["gpus"], load_gpus()[0]
    assert "fp8_tflops" not in raw["a100-80gb"] and "fp4_tflops" not in raw["a100-80gb"]
    assert "fp4_tflops" not in raw["h100-sxm"]
    a100, h100 = gpus["a100-80gb"], gpus["h100-sxm"]
    assert a100.fp8_tflops == 0 and a100.fp4_tflops == 0 and h100.fp4_tflops == 0
    assert compute_tflops(a100, "fp8") == a100.fp16_tflops
    assert compute_tflops(h100, "fp4") == h100.fp16_tflops


@pytest.mark.parametrize("changes,fp8,fp4", [
    ({"fp8_tflops": None, "fp4_tflops": None}, 0, 0),     # нет ни FP8, ни FP4: поля не указаны (как у A100)
    ({"fp8_tflops": 0, "fp4_tflops": 0}, 0, 0),           # то же явными нулями
    ({"fp4_tflops": None}, 1979, 0),                      # FP8 есть, FP4 нет (как у H100)
    ({"fp8_tflops": 0, "fp4_tflops": 3000}, 0, 3000),     # FP4 без FP8: сравнивается с FP16
], ids=["no-fp8-no-fp4", "zeros", "no-fp4", "fp4-without-fp8"])
def test_gpu_without_low_precision_passes(tmp_path, changes, fp8, fp4):
    """Формат без поддержки не участвует в сравнении: карта с меньшим набором форматов проходит проверку."""
    g = load_gpus(gpus_with(tmp_path, "h100-sxm", **changes))[0]["h100-sxm"]
    assert (g.fp8_tflops, g.fp4_tflops) == (fp8, fp4)


def test_bundled_gpus_without_low_precision_pass():
    gpus = load_gpus()[0]
    assert any(g.fp8_tflops == 0 for g in gpus.values()), "в каталоге должна быть карта без FP8"
    assert any(g.fp4_tflops == 0 and g.fp8_tflops for g in gpus.values()), "в каталоге должна быть карта с FP8 без FP4"


def test_fp8_slower_than_fp16_is_rejected(tmp_path):
    e = gpu_error(tmp_path, fp8_tflops=500)    # FP16 989
    assert e.field == "fp8_tflops"
    assert "получено 500" in e.message and "допустимо 0 (формат не поддерживается) или не меньше FP16 (989)" in e.message


def test_fp4_slower_than_fp8_is_rejected(tmp_path):
    e = gpu_error(tmp_path, "b200", fp4_tflops=4000)    # FP8 4500
    assert e.field == "fp4_tflops" and "не меньше FP8 (4500)" in e.message


def test_fp4_without_fp8_compares_with_fp16(tmp_path):
    e = gpu_error(tmp_path, "b200", fp8_tflops=0, fp4_tflops=2000)    # FP16 2250
    assert e.field == "fp4_tflops" and "не меньше FP16 (2250)" in e.message


def test_equal_formats_pass(tmp_path):
    load_gpus(gpus_with(tmp_path, "h100-sxm", fp8_tflops=989))


# ---------- Нечисловые поля GPU ----------

def test_unknown_interconnect(tmp_path):
    e = gpu_error(tmp_path, interconnect="infiniband")
    assert e.field == "interconnect" and "получено «infiniband»" in e.message and "nvlink, pcie" in e.message


def test_production_must_be_bool(tmp_path):
    e = gpu_error(tmp_path, production="yes")
    assert e.field == "production" and "true или false" in e.message


def test_note_must_be_text(tmp_path):
    assert gpu_error(tmp_path, note=5).field == "note"


# ---------- Ключи записи ----------

def test_unknown_key_suggests_closest(tmp_path):
    e = model_error(tmp_path, kv_head=8)
    assert e.field == "kv_head"
    assert "неизвестное поле «kv_head»" in e.message and "возможно, имелось в виду kv_heads" in e.message
    assert "допустимые поля: params_b" in e.message


def test_unknown_key_without_close_match(tmp_path):
    e = gpu_error(tmp_path, colour="green")
    assert "неизвестное поле «colour»" in e.message and "возможно" not in e.message


def test_missing_required_key(tmp_path):
    e = model_error(tmp_path, head_dim=None)
    assert e.field == "head_dim" and "значение не задано" in e.message


def test_missing_optional_key_takes_default(tmp_path):
    m = load_models(models_with(tmp_path, DENSE, experts=None, experts_per_token=None))[DENSE]
    assert m.experts == 0 and m.experts_per_token == 0


def test_entry_must_be_mapping(tmp_path):
    path = _write(tmp_path, {"models": {"m": 5}}, "models.yaml")
    with pytest.raises(ValidationError, match="набором полей"):
        load_models(path)


def test_missing_section(tmp_path):
    path = _write(tmp_path, {"economics": RAW_GPUS["economics"]}, "gpus.yaml")
    with pytest.raises(ValidationError, match="нет раздела gpus"):
        load_gpus(path)


# ---------- Имена моделей и GPU в сценарии и флагах ----------

def _scenario(tmp_path, **changes):
    data = {**yaml.safe_load((ROOT / "config" / "scenarios" / "assistant.yaml").read_text(encoding="utf-8")), **changes}
    return _write(tmp_path, data, "sc.yaml")


def test_unknown_gpu_in_scenario_names_file(tmp_path, capsys):
    path = _scenario(tmp_path, gpus=["h100"])
    assert main(["scenario", str(path)]) == 2
    out = capsys.readouterr().out
    assert "GPU: получено «h100», такого нет в каталоге; возможно, имелось в виду h100-sxm" in out
    assert f"поле gpus в {path}" in out and "Traceback" not in out


def test_unknown_model_in_scenario_names_file(tmp_path, capsys):
    path = _scenario(tmp_path, model="qwen-72b")
    assert main(["scenario", str(path)]) == 2
    out = capsys.readouterr().out
    assert "модель: получено «qwen-72b»" in out and "qwen2.5-72b" in out and f"поле model в {path}" in out


@pytest.mark.parametrize("args,flag", [
    (["scenario", str(ROOT / "config" / "scenarios" / "assistant.yaml"), "--gpu", "h100"], "--gpu"),
    (["calc", "--gpu", "x100"], "--gpu"),
    (["calc", "--model", "nope"], "--model"),
])
def test_unknown_name_in_flag(capsys, args, flag):
    assert main(args) == 2
    out = capsys.readouterr().out
    assert out.startswith("ошибка в параметрах: ") and out.rstrip().endswith(f"(флаг {flag})")
    assert "такого нет в каталоге" in out


def test_unknown_model_in_kv(capsys):
    assert main(["kv", "llama", "--context", "100"]) == 2
    assert "модель: получено «llama»" in capsys.readouterr().out


def test_messages_encode_in_cp1251(tmp_path):
    """Вывод CLI должен печататься в консоли Windows."""
    messages = [
        model_error(tmp_path, kv_head=8), model_error(tmp_path, active_params_b=9), gpu_error(tmp_path, fp8_tflops=1),
        gpu_error(tmp_path, interconnect="x"),
    ]
    for e in messages:
        str(e).encode("cp1251")
