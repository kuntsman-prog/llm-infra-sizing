"""Ставка дисконтирования: оборудование оплачивается сразу, остальные платежи приводятся к сегодняшнему дню."""
import pytest

from sizing.catalog import ROOT, load_gpus, load_models, load_scenario
from sizing.cli import main
from sizing.cost import estimate, present_value_factor
from sizing.plan import best_plan

SC = load_scenario(ROOT / "config" / "scenarios" / "assistant.yaml")
GPUS, ECON = load_gpus()
H100 = GPUS["h100-sxm"]
PLAN = best_plan(SC, load_models()[SC.model], H100)
ASSISTANT_CALC = ["calc", "--model", "qwen2.5-32b", "--quant", "int4", "--users", "2000", "--requests-per-day", "15",
                  "--prompt", "3000", "--output", "350", "--ttft", "2", "--tpot", "60"]


def _cost(rate):
    return estimate(SC, H100, PLAN, {**ECON, "discount_rate": rate})


def test_default_rate_is_zero_and_changes_nothing():
    assert ECON["discount_rate"] == 0
    assert present_value_factor(0.0, 36) == 1.0
    base = estimate(SC, H100, PLAN, {k: v for k, v in ECON.items() if k != "discount_rate"})
    assert _cost(0.0) == base


def test_present_value_factor_by_hand():
    # 10% в год на 3 года: месячная ставка 1,1^(1/12) - 1 = 0,0079741; 1,1^-3 = 0,7513148;
    # множитель (1 - 0,7513148) / 0,0079741 / 36 = 0,86629
    assert present_value_factor(0.10, 36) == pytest.approx(0.86629, abs=1e-5)


def test_hardware_is_paid_upfront_and_the_rest_is_discounted():
    base, disc = _cost(0.0), _cost(0.10)
    pv = present_value_factor(0.10, 36)
    assert disc.onprem_capex == base.onprem_capex
    assert disc.onprem_opex_total == pytest.approx(base.onprem_opex_total * pv)
    assert disc.onprem_total == pytest.approx(base.onprem_capex + base.onprem_opex_total * pv)
    assert disc.cloud_total == pytest.approx(base.cloud_total * pv)
    assert disc.api_total == pytest.approx(base.api_total * pv)
    assert disc.tokens_total_m == base.tokens_total_m


def test_higher_rate_lowers_every_total():
    costs = [_cost(r) for r in (0.0, 0.05, 0.15, 0.5)]
    for key in ("onprem_total", "cloud_total", "api_total"):
        values = [getattr(c, key) for c in costs]
        assert values == sorted(values, reverse=True) and len(set(values)) == len(values), key


def test_cli_matches_guide_example(capsys):
    # GUIDE.ru.md, поле «Ставка дисконтирования»: при 15% ассистент стоит $90K своего оборудования,
    # $192K в облаке и $39K через API
    assert main(ASSISTANT_CALC + ["--discount-rate", "0.15"]) == 0
    out = capsys.readouterr().out
    assert "Ставка дисконтирования: 15% в год" in out
    assert "$90K за 3 года" in out
    assert "от $192K" in out and "API провайдера: $39K" in out


def test_cli_without_rate_prints_no_discount_line(capsys):
    assert main(ASSISTANT_CALC) == 0
    out = capsys.readouterr().out
    assert "Ставка дисконтирования" not in out
    assert "$97K за 3 года" in out


def test_cli_accepts_rate_of_100_percent(capsys):
    # 100% в год крайнее, но допустимое значение: множитель приведения при нём не ведёт себя особо
    assert main(ASSISTANT_CALC + ["--discount-rate", "1"]) == 0
    assert "Ставка дисконтирования: 100% в год" in capsys.readouterr().out


@pytest.mark.parametrize("rate", ["1.5", "1.01", "-0.1"])
def test_cli_rejects_bad_rate(capsys, rate):
    assert main(ASSISTANT_CALC + ["--discount-rate", rate]) == 2
    assert "ставка дисконтирования" in capsys.readouterr().out
