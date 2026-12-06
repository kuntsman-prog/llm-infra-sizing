"""Каталог моделей, GPU и сценариев нагрузки."""
from __future__ import annotations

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


def load_models() -> dict[str, Model]:
    raw = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))["models"]
    return {k: Model(name=k, **v) for k, v in raw.items()}


def load_gpus() -> tuple[dict[str, GPU], dict]:
    raw = yaml.safe_load((ROOT / "config" / "gpus.yaml").read_text(encoding="utf-8"))
    econ = raw["economics"]
    validate_economics(econ, where="config/gpus.yaml, economics")
    return {k: GPU(name=k, **v) for k, v in raw["gpus"].items()}, econ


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
