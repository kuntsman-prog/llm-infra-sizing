"""Сортировка таблицы GPU флагом --sort."""
from pathlib import Path

import pytest

from sizing.catalog import load_gpus
from sizing.cli import SORT_KEYS, main

ROOT = Path(__file__).resolve().parents[1]
ASSISTANT = str(ROOT / "config" / "scenarios" / "assistant.yaml")


def _money(s: str) -> float:
    return float(s[1:-1]) * (1e6 if s.endswith("M") else 1e3)


def _table(capsys, argv):
    """Строки таблицы: (gpu, словарь колонок) для подходящих и (gpu, None) для неподходящих."""
    assert main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("---")) + 1
    rows = []
    for line in lines[start:]:
        if not line.strip() or line.startswith(("*", "!")):
            break
        parts = line.split()
        if parts[1] == "не":
            rows.append((parts[0], None))
        else:
            rows.append((parts[0], {"gpus": int(parts[3]), "ttft": float(parts[5]),
                                    "own": _money(parts[7]), "cloud": _money(parts[8])}))
    return rows


@pytest.mark.parametrize("key", list(SORT_KEYS))
def test_table_sorted_by_key(capsys, key):
    rows = _table(capsys, ["scenario", ASSISTANT, "--sort", key])
    values = [cols[key] for _, cols in rows]
    assert len(values) == len(load_gpus()[0])
    assert values == sorted(values)


def test_ties_broken_by_own_cost(capsys):
    rows = _table(capsys, ["scenario", ASSISTANT, "--sort", "gpus"])
    pairs = [(cols["gpus"], cols["own"]) for _, cols in rows]
    assert pairs == sorted(pairs)


def test_default_sort_is_own(capsys):
    default = _table(capsys, ["scenario", ASSISTANT])
    assert default == _table(capsys, ["scenario", ASSISTANT, "--sort", "own"])
    assert [name for name, _ in default] == [
        "rtx-pro-6000", "l40s", "b200", "b300", "h100-sxm", "rtx-4090", "h200", "l4", "a100-80gb"]


@pytest.mark.parametrize("key", list(SORT_KEYS))
def test_rejected_gpus_go_last_in_config_order(capsys, key):
    rows = _table(capsys, ["calc", "--model", "llama-3.1-70b", "--quant", "fp16", "--ttft", "0.5", "--sort", key])
    fits = [cols is not None for _, cols in rows]
    assert any(fits) and not all(fits)
    assert fits == sorted(fits, reverse=True)
    rejected = [name for name, cols in rows if cols is None]
    order = list(load_gpus()[0])
    assert rejected == sorted(rejected, key=order.index)


@pytest.mark.parametrize("cmd", [["scenario", ASSISTANT], ["calc"]])
def test_unknown_sort_key_rejected(capsys, cmd):
    with pytest.raises(SystemExit):
        main(cmd + ["--sort", "price"])
    assert "invalid choice" in capsys.readouterr().err
