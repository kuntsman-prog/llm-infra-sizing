"""Каталог моделей, GPU и сценариев нагрузки."""
from __future__ import annotations

import dataclasses
import difflib
import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

BYTES_PER_PARAM = {"fp16": 2.0, "bf16": 2.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5, "fp4": 0.5}
QUANT_OVERHEAD = {"int4": 1.05, "fp4": 1.125}  # масштабы групповой квантизации: AWQ/GPTQ; у NVFP4 масштаб FP8 на каждые 16 весов
KV_BYTES = {"fp16": 2, "bf16": 2, "fp8": 1}


@dataclass(frozen=True)
class Model:
    name: str
    params_b: float
    active_params_b: float
    layers: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    max_context: int
    experts: int = 0
    experts_per_token: int = 0
    kv_bytes_per_token_fp16: int = 0   # для MLA и других сжатых схем внимания: KV-кэш на токен в FP16, задаётся явно

    @property
    def is_moe(self) -> bool:
        return self.experts > 0


@dataclass(frozen=True)
class GPU:
    name: str
    vram_gb: float
    bandwidth_tbs: float
    fp16_tflops: float
    tdp_w: float
    price_usd: float
    platform_usd_per_gpu: float
    cloud_usd_per_hour: float
    interconnect: str = "pcie"
    production: bool = True
    fp8_tflops: float = 0              # 0: нет аппаратной поддержки FP8, вычисления идут в FP16
    fp4_tflops: float = 0              # 0: нет аппаратной поддержки FP4 (есть только у Blackwell)
    note: str = ""


@dataclass
class Scenario:
    name: str
    description: str
    model: str
    quant: str = "fp16"
    kv_dtype: str = "fp16"
    users: int = 1000
    requests_per_user_per_day: float = 10
    llm_calls_per_request: float = 1        # агентный сценарий: несколько вызовов модели на задачу
    peak_hour_share: float = 0.2            # доля дневного трафика в пиковый час
    working_days_per_month: int = 22
    avg_prompt_tokens: int = 2000
    avg_output_tokens: int = 300
    target_ttft_s: float = 2.0              # время до первого токена
    target_tpot_ms: float = 60.0            # время на каждый следующий токен
    ha: bool = True                         # резервная реплика (N+1)
    target_utilization: float = 0.7         # запас мощности в пике
    always_on: bool = True                  # для облака: аренда круглосуточно или только в рабочие часы
    gpus: list[str] = field(default_factory=list)
    api_usd_per_m_input: float | None = None   # цена API для класса модели сценария
    api_usd_per_m_output: float | None = None
    api_usd_per_m_cached: float | None = None  # цена кэшированных входных токенов у провайдера; по умолчанию как обычных
    prefix_cache_hit: float = 0.0           # доля промпта, которая берётся из кэша префиксов (повторяющееся начало промпта)
    kv_kb_per_token: float = 0.0            # KV-кэш на токен, КБ, если задан вручную (MLA, сжатое внимание)

    @property
    def peak_rps(self) -> float:
        daily = self.users * self.requests_per_user_per_day * self.llm_calls_per_request
        return daily * self.peak_hour_share / 3600

    @property
    def monthly_calls(self) -> float:
        return self.users * self.requests_per_user_per_day * self.llm_calls_per_request * self.working_days_per_month


MODELS_PATH = ROOT / "config" / "models.yaml"
GPUS_PATH = ROOT / "config" / "gpus.yaml"


def _display_path(path: Path) -> str:
    """Путь для сообщения: относительно корня репозитория, если файл внутри него."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _section(raw, key: str, file: str) -> dict:
    section = raw.get(key) if isinstance(raw, dict) else None
    if not isinstance(section, dict) or not section:
        raise ValidationError(key, f"в файле нет раздела {key} со списком записей", file)
    return section


def load_models(path: Path = MODELS_PATH) -> dict[str, Model]:
    file = _display_path(path)
    raw = _section(yaml.safe_load(path.read_text(encoding="utf-8")), "models", file)
    return {k: Model(name=k, **validate_entry(Model, v, MODEL_LIMITS, MODEL_RULES, f"{file}, модель {k}"))
            for k, v in raw.items()}


def load_gpus(path: Path = GPUS_PATH) -> tuple[dict[str, GPU], dict]:
    file = _display_path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    econ = _section(raw, "economics", file)
    validate_economics(econ, where=f"{file}, economics")
    gpus = {k: GPU(name=k, **validate_entry(GPU, v, GPU_LIMITS, GPU_RULES, f"{file}, GPU {k}"))
            for k, v in _section(raw, "gpus", file).items()}
    return gpus, econ


def load_scenario(path: Path) -> Scenario:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return validate(Scenario(**data), where=str(path))


# ---------- Проверка ввода ----------
# Ограничения записаны один раз в таблицах ниже, в единицах предметной области (доли, а не проценты).
# Та же таблица есть в веб-версии (LIMITS в docs/index.html), тест tests/test_validation.py сверяет их
# поле в поле и по поведению на границах. Новое числовое поле Scenario или economics без правила роняет тест.

INF = float("inf")


@dataclass(frozen=True)
class Limit:
    label: str                      # название поля в сообщении, со строчной буквы
    min: float = -INF
    max: float = INF
    min_inclusive: bool = True
    max_inclusive: bool = True
    integer: bool = False
    optional: bool = False          # None допустимо: значение берётся по умолчанию
    min_text: str = ""              # как показать нижнюю границу, если число неудобно читать
    hint: str = ""                  # почему граница такая, добавляется в сообщение в скобках


SCENARIO_LIMITS = {
    "users": Limit("число пользователей", min=1, integer=True),
    "requests_per_user_per_day": Limit("запросов на пользователя в день", min=0, min_inclusive=False),
    "llm_calls_per_request": Limit("вызовов модели на запрос", min=0, min_inclusive=False,
                                   hint="среднее может быть меньше 1, если часть ответов берётся из кэша"),
    "peak_hour_share": Limit("доля трафика в пиковый час", min=1 / 24, max=1, min_text="1/24 (около 0,0417)",
                             hint="пиковый час не может нести меньше 1/24 дневного трафика"),
    "working_days_per_month": Limit("рабочих дней в месяц", min=1, max=31, integer=True),
    "avg_prompt_tokens": Limit("длина промпта, токенов", min=1, integer=True),
    "avg_output_tokens": Limit("длина ответа, токенов", min=1, integer=True),
    "prefix_cache_hit": Limit("доля промпта из кэша префиксов", min=0, max=0.99,
                              hint="в каждом запросе есть новый текст, весь промпт из кэша не берётся"),
    "kv_kb_per_token": Limit("KV-кэш на токен, КБ", min=0, hint="0: по формуле модели"),
    "target_ttft_s": Limit("время до первого токена, с", min=0, min_inclusive=False),
    "target_tpot_ms": Limit("время на токен, мс", min=0, min_inclusive=False),
    "target_utilization": Limit("целевая загрузка реплик в пик", min=0.1, max=1,
                                hint="ниже 10% в пик простаивает почти вся мощность"),
    "api_usd_per_m_input": Limit("цена API за 1М входных токенов, $", min=0, optional=True),
    "api_usd_per_m_output": Limit("цена API за 1М выходных токенов, $", min=0, optional=True),
    "api_usd_per_m_cached": Limit("цена API за 1М кэшированных токенов, $", min=0, optional=True),
}

ECONOMICS_LIMITS = {
    "years": Limit("горизонт расчёта, лет", min=1, max=10, integer=True,
                   hint="оборудование покупается один раз, его замена не учитывается"),
    "electricity_usd_per_kwh": Limit("цена электроэнергии, $/кВт·ч", min=0),
    "pue": Limit("PUE дата-центра", min=1, hint="вся энергия ЦОД не может быть меньше энергии оборудования"),
    "server_power_overhead": Limit("потребление сервера к TDP GPU", min=1,
                                   hint="сервер не потребляет меньше своих GPU"),
    "maintenance_share_per_year": Limit("обслуживание, доля стоимости оборудования в год", min=0),
    "infra_share": Limit("сеть, СХД и размещение, доля стоимости оборудования", min=0),
    "reserved_discount": Limit("скидка за резерв в облаке", min=0, max=0.9),
    "discount_rate": Limit("ставка дисконтирования", min=0, max=1),
    "api_usd_per_m_input": SCENARIO_LIMITS["api_usd_per_m_input"],
    "api_usd_per_m_output": SCENARIO_LIMITS["api_usd_per_m_output"],
}
ECONOMICS_FLAGS = {"cloud_reserved"}   # логические поля economics: проверяются на тип, без диапазона


class ValidationError(ValueError):
    def __init__(self, field: str, message: str, where: str = ""):
        self.field, self.message, self.where = field, message, where
        place = f"поле {field}" + (f" в {where}" if where else "")
        super().__init__(f"{message} ({place})")


def format_number(x: float) -> str:
    """Число для сообщения: до 12 значащих цифр без экспоненты, целое без дробной части, десятичная запятая.

    Так же форматирует веб-версия (formatNumber), поэтому сообщения совпадают. Встроенные repr() и String()
    переходят на экспоненту при разных порогах, поэтому число записывается с явным числом знаков.
    """
    if x == 0:
        return "0"
    if not math.isfinite(x):
        return str(x)
    x = float(f"{x:.12g}")
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    decimals = max(0, 11 - int(f"{x:.11e}".split("e")[1]))
    text = f"{x:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def describe_range(lim: Limit) -> str:
    lo = lim.min_text or format_number(lim.min)
    hi = format_number(lim.max)
    if lim.max == INF:
        text = f"не меньше {lo}" if lim.min_inclusive else f"больше {lo}"
    elif lim.min_inclusive and lim.max_inclusive:
        text = f"от {lo} до {hi}"
    elif lim.min_inclusive:
        text = f"не меньше {lo} и меньше {hi}"
    elif lim.max_inclusive:
        text = f"больше {lo} и не больше {hi}"
    else:
        text = f"больше {lo} и меньше {hi}"
    return ("целое число " if lim.integer else "") + text


def limit_violation(lim: Limit, value) -> str | None:
    """Сообщение об ошибке или None. Формат одинаков в Python и в веб-версии (limitViolation)."""
    if value is None:
        return None if lim.optional else f"{lim.label}: значение не задано; допустимо {describe_range(lim)}"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{lim.label}: получено «{value}»; ожидается число, {describe_range(lim)}"
    ok = ((value >= lim.min if lim.min_inclusive else value > lim.min)
          and (value <= lim.max if lim.max_inclusive else value < lim.max)
          and (not lim.integer or float(value).is_integer()))
    if ok:
        return None
    hint = f" ({lim.hint})" if lim.hint else ""
    return f"{lim.label}: получено {format_number(value)}; допустимо {describe_range(lim)}{hint}"


def validate(sc: Scenario, where: str = "") -> Scenario:
    for name, lim in SCENARIO_LIMITS.items():
        msg = limit_violation(lim, getattr(sc, name))
        if msg:
            raise ValidationError(name, msg, where)
    if sc.quant not in BYTES_PER_PARAM:
        raise ValidationError("quant", f"квантизация весов: получено «{sc.quant}»; допустимо: {', '.join(BYTES_PER_PARAM)}", where)
    if sc.kv_dtype not in KV_BYTES:
        raise ValidationError("kv_dtype", f"тип KV-кэша: получено «{sc.kv_dtype}»; допустимо: {', '.join(KV_BYTES)}", where)
    return sc


def validate_economics(econ: dict, where: str = "") -> dict:
    for name, lim in ECONOMICS_LIMITS.items():
        msg = limit_violation(lim, econ.get(name))
        if msg:
            raise ValidationError(name, msg, where)
    for name in ECONOMICS_FLAGS:
        if not isinstance(econ.get(name), bool):
            raise ValidationError(name, f"{name}: получено «{econ.get(name)}»; допустимо true или false", where)
    return econ


# ---------- Проверка каталогов моделей и GPU ----------
# Числовые поля проверяются по таблицам MODEL_LIMITS и GPU_LIMITS тем же limit_violation, что и сценарий.
# Связи между полями записаны в MODEL_RULES и GPU_RULES: каждое правило получает запись целиком
# (после подстановки значений по умолчанию) и возвращает (поле, сообщение) или None.

MODEL_LIMITS = {
    "params_b": Limit("всего параметров, млрд", min=0, min_inclusive=False),
    "active_params_b": Limit("активных параметров на токен, млрд", min=0, min_inclusive=False),
    "layers": Limit("число слоёв", min=1, integer=True),
    "attention_heads": Limit("голов внимания", min=1, integer=True),
    "kv_heads": Limit("голов KV", min=1, integer=True),
    "head_dim": Limit("размер головы внимания", min=1, integer=True),
    "max_context": Limit("максимальный контекст, токенов", min=1, integer=True),
    "experts": Limit("число экспертов", min=0, integer=True, hint="0: плотная модель, не MoE"),
    "experts_per_token": Limit("экспертов на токен", min=0, integer=True, hint="0: плотная модель, не MoE"),
    "kv_bytes_per_token_fp16": Limit("KV-кэш на токен в FP16, байт", min=0, integer=True,
                                     hint="0: по формуле из голов KV"),
}

GPU_LIMITS = {
    "vram_gb": Limit("память GPU, ГБ", min=0, min_inclusive=False),
    "bandwidth_tbs": Limit("пропускная способность памяти, ТБ/с", min=0, min_inclusive=False),
    "fp16_tflops": Limit("производительность FP16, TFLOPS", min=0, min_inclusive=False),
    "fp8_tflops": Limit("производительность FP8, TFLOPS", min=0, hint="0: FP8 не поддерживается"),
    "fp4_tflops": Limit("производительность FP4, TFLOPS", min=0, hint="0: FP4 не поддерживается"),
    "tdp_w": Limit("потребление, Вт", min=0, min_inclusive=False),
    # Те же правила есть на странице: цены GPU в ней можно изменить (LIMITS в docs/index.html)
    "price_usd": Limit("цена GPU, $", min=0),
    "platform_usd_per_gpu": Limit("сервер на GPU, $", min=0),
    "cloud_usd_per_hour": Limit("облако, $/ч", min=0),
}

# Форматы вычислений от широкого к узкому. 0 в поле формата означает, что GPU его не поддерживает
# (поле можно не указывать, по умолчанию 0); тогда расчёт идёт в FP16 (perf.compute_tflops).
PRECISION_LADDER = (("fp16_tflops", "FP16"), ("fp8_tflops", "FP8"), ("fp4_tflops", "FP4"))


def _active_not_above_total(m: dict):
    if m["active_params_b"] > m["params_b"]:
        return "active_params_b", (f"активных параметров на токен, млрд: получено {format_number(m['active_params_b'])}; "
                                   f"допустимо не больше всего параметров ({format_number(m['params_b'])})")


def _kv_heads_divide_heads(m: dict):
    if m["attention_heads"] % m["kv_heads"]:
        return "kv_heads", (f"голов KV: получено {format_number(m['kv_heads'])}; допустимо делитель числа голов "
                            f"внимания ({format_number(m['attention_heads'])}), каждая голова KV обслуживает "
                            f"одинаковое число голов внимания")


def _experts_consistent(m: dict):
    e, k = m["experts"], m["experts_per_token"]
    if (e == 0) != (k == 0):
        return "experts_per_token", (f"экспертов на токен: получено {format_number(k)} при числе экспертов "
                                     f"{format_number(e)}; у плотной модели оба поля 0, у MoE оба больше 0")
    if k > e:
        return "experts_per_token", (f"экспертов на токен: получено {format_number(k)}; допустимо не больше "
                                     f"числа экспертов ({format_number(e)})")


def _precision_ladder(g: dict):
    """Каждый поддерживаемый узкий формат не медленнее ближайшего более широкого поддерживаемого.

    Неподдерживаемый формат (0) пропускается: у A100 нет FP8 и FP4, у H100 нет FP4, и это допустимо.
    Ловит перепутанные при переносе из даташита столбцы.
    """
    field_, label = PRECISION_LADDER[0]
    ref_field, ref_label = field_, label
    for field_, label in PRECISION_LADDER[1:]:
        v = g[field_]
        if not v:
            continue
        if v < g[ref_field]:
            return field_, (f"{GPU_LIMITS[field_].label}: получено {format_number(v)}; допустимо 0 (формат не "
                            f"поддерживается) или не меньше {ref_label} ({format_number(g[ref_field])}), "
                            f"более узкий формат не медленнее широкого")
        ref_field, ref_label = field_, label


def _interconnect_known(g: dict):
    from .perf import TP_COMM_OVERHEAD   # perf импортирует catalog, поэтому импорт здесь
    if g["interconnect"] not in TP_COMM_OVERHEAD:
        return "interconnect", (f"связь GPU в сервере: получено «{g['interconnect']}»; "
                                f"допустимо: {', '.join(TP_COMM_OVERHEAD)}")


def _flags_and_text(g: dict):
    if not isinstance(g["production"], bool):
        return "production", f"production: получено «{g['production']}»; допустимо true или false"
    if not isinstance(g["note"], str):
        return "note", f"примечание: получено «{g['note']}»; ожидается текст"


MODEL_RULES = (_active_not_above_total, _kv_heads_divide_heads, _experts_consistent)
GPU_RULES = (_interconnect_known, _flags_and_text, _precision_ladder)


def validate_entry(cls, raw, limits: dict, rules: tuple, where: str) -> dict:
    """Запись каталога: известные ключи, числа по таблице, затем связи между полями. Возвращает поля для cls."""
    if not isinstance(raw, dict):
        raise ValidationError("", "запись должна быть набором полей «имя: значение»", where)
    fields = {f.name: f for f in dataclasses.fields(cls) if f.name != "name"}
    for key in raw:
        if key not in fields:
            close = difflib.get_close_matches(str(key), list(fields), n=1)
            guess = f"; возможно, имелось в виду {close[0]}" if close else ""
            raise ValidationError(str(key), f"неизвестное поле «{key}»{guess}; допустимые поля: {', '.join(fields)}", where)
    entry = {n: f.default for n, f in fields.items() if f.default is not dataclasses.MISSING}
    entry.update(raw)
    for name, f in fields.items():
        if name not in limits and name not in entry:
            raise ValidationError(name, f"{name}: значение не задано", where)
    for name, lim in limits.items():
        msg = limit_violation(lim, entry.get(name))
        if msg:
            raise ValidationError(name, msg, where)
    for rule in rules:
        found = rule(entry)
        if found:
            raise ValidationError(found[0], found[1], where)
    return entry


def check_name(field_: str, label: str, value: str, known, hint: str = "", where: str = "") -> None:
    """Имя модели или GPU должно быть в каталоге; сообщение перечисляет доступные имена."""
    if value not in known:
        # Сначала имя, которое начинается с введённого (h100 -> h100-sxm), затем похожее по написанию
        close = [k for k in known if k.startswith(str(value))][:1] or difflib.get_close_matches(str(value), list(known), n=1)
        guess = f"; возможно, имелось в виду {close[0]}" if close else ""
        raise ValidationError(field_, f"{label}: получено «{value}», такого нет в каталоге{guess}; "
                                      f"допустимо: {', '.join(known)}{hint}", where)
