"""Командная строка.

  python -m sizing.cli ask                                          ввод параметров по вопросам
  python -m sizing.cli calc --model qwen2.5-32b --users 2000 ...    расчёт с параметрами в командной строке
  python -m sizing.cli scenario config/scenarios/assistant.yaml   расчёт по готовому сценарию
  python -m sizing.cli kv qwen2.5-72b --context 8000 --sequences 32 KV-кэш для заданной нагрузки
  python -m sizing.cli models                                       каталог моделей
  python -m sizing.cli gpus                                         каталог GPU
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .catalog import (Scenario, ValidationError, check_name, load_gpus, load_models, load_scenario, validate,
                      validate_economics)
from .cost import estimate
from .memory import kv_bytes_per_token, kv_gb_per_sequence, weights_gb
from .plan import best_plan


def money(x: float) -> str:
    if x >= 1e6:
        return f"${x / 1e6:.2f}M"
    return f"${x / 1e3:.0f}K"


# Ключи сортировки таблицы: (план, стоимость) -> значение; чем меньше значение, тем выше строка.
SORT_KEYS = {
    "own": lambda p, c: c.onprem_total,
    "cloud": lambda p, c: c.cloud_total,
    "gpus": lambda p, c: p.total_gpus,
    "ttft": lambda p, c: p.ttft_s,
}
SORT_HELP = ("порядок строк таблицы: own (стоимость своего оборудования, по умолчанию), cloud (стоимость облака), "
             "gpus (число GPU), ttft (время до первого токена)")


def sort_rows(rows: list, sort: str = "own") -> list:
    """Строки (имя, GPU, план, стоимость) по ключу sort; при равенстве дешевле своё оборудование,
    затем порядок из конфига (сортировка стабильная). Так же сортирует веб-версия (sortRows)."""
    key = SORT_KEYS[sort]
    return sorted(rows, key=lambda r: (key(r[2], r[3]), r[3].onprem_total))


def cmd_scenario(path: Path, only: list[str] | None, sort: str = "own") -> int:
    return report(load_scenario(path), only, sort=sort, where=str(path))


MODELS_HINT = "; список: python -m sizing.cli models"
GPUS_HINT = "; список: python -m sizing.cli gpus"


def report(sc, only: list[str] | None = None, econ_override: dict | None = None, sort: str = "own",
           where: str = "") -> int:
    """where: файл сценария; модель и GPU сценария проверяются по каталогу, ошибка называет файл.
    Неизвестный GPU из only (флаг --gpu) даёт ошибку без where, и main называет флаг."""
    models = load_models()
    gpus, econ = load_gpus()
    econ.update(econ_override or {})
    check_name("model", "модель", sc.model, models, MODELS_HINT, where)
    for name in sc.gpus:
        check_name("gpus", "GPU", name, gpus, GPUS_HINT, where)
    for name in only or []:
        check_name("gpus", "GPU", name, gpus, GPUS_HINT)
    from .plan import effective_model
    m = effective_model(sc, models[sc.model])
    names = only or sc.gpus or list(gpus)

    print(f"Сценарий: {sc.name}")
    print(f"Модель: {m.name} ({m.params_b} млрд параметров, активных {m.active_params_b}), веса {sc.quant}, KV-кэш {sc.kv_dtype}")
    print(f"Пиковый поток: {sc.peak_rps:.2f} вызовов модели в секунду; в месяц {sc.monthly_calls:,.0f} вызовов".replace(",", " "))
    ctx = sc.avg_prompt_tokens + sc.avg_output_tokens
    print(f"Память: веса {weights_gb(m, sc.quant):.1f} ГБ; KV-кэш {kv_bytes_per_token(m, sc.kv_dtype) / 1024:.0f} КБ на токен, "
          f"{kv_gb_per_sequence(m, sc.kv_dtype, ctx):.2f} ГБ на запрос в {ctx} токенов")
    print(f"Цели: время до первого токена до {sc.target_ttft_s} с, на токен до {sc.target_tpot_ms:.0f} мс; "
          f"резерв N+1: {'да' if sc.ha else 'нет'}")
    if econ.get("discount_rate"):
        print(f"Ставка дисконтирования: {econ['discount_rate'] * 100:g}% в год; оборудование оплачивается сразу, "
              f"остальные платежи приведены к сегодняшнему дню")
    print()

    header = f"{'GPU':<13}{'TP':>3}{'реплик':>8}{'GPU':>5}{'батч':>6}{'TTFT, с':>9}{'мс/ток':>8}   {'своё 3 г':>9}{'облако 3 г':>12}{'API 3 г':>9}   {'$/1М ток. своё':>15}"
    print(header)
    print("-" * len(header))
    rows, rejected = [], []
    for name in names:
        g = gpus[name]
        p = best_plan(sc, m, g)
        if p.feasible:
            rows.append((name, g, p, estimate(sc, g, p, econ)))
        else:
            rejected.append((name, p))
    rows = sort_rows(rows, sort)

    feasible = []
    small_batch = False
    for name, g, p, c in rows:
        if g.production:
            feasible.append((p, c))
        mark = "" if g.production else "  *стенд"
        if p.batch < 4:
            mark += "  !малый батч"
            small_batch = True
        print(f"{name:<13}{p.tp:>3}{p.replicas:>8}{p.total_gpus:>5}{p.batch:>6}{p.ttft_s:>9.2f}{p.tpot_ms:>8.0f}   "
              f"{money(c.onprem_total):>9}{money(c.cloud_total):>12}{money(c.api_total):>9}   {c.per_m_tokens(c.onprem_total):>15.3f}{mark}")
    for name, p in rejected:
        print(f"{name:<13}  не подходит: {p.reasons[-1] if p.reasons else ''}")

    if any(not gpus[n].production for n in names):
        print("* только для стендов и пилотов, в рекомендации не участвует")
    if small_batch:
        print("! малый батч: GPU едва укладывается в цель по скорости и используется неэффективно")
    if not feasible:
        print("\nНи один GPU не обеспечивает целевые показатели: смягчите цели, выберите меньшую модель или квантизацию.")
        return 0
    p, c = min(feasible, key=lambda pc: pc[1].onprem_total)
    best_cloud = min(feasible, key=lambda pc: pc[1].cloud_total)
    print(f"\nДешевле всего своё оборудование на {p.gpu}: {p.total_gpus} GPU ({p.replicas} реплик по {p.tp}), "
          f"{p.nodes} сервер(а), {money(c.onprem_total)} за {econ['years']} года.")
    print(f"Аренда в облаке: от {money(best_cloud[1].cloud_total)} ({best_cloud[0].gpu}); API провайдера: {money(c.api_total)}.")
    cheapest = min(("своё оборудование", c.onprem_total), ("облако", best_cloud[1].cloud_total), ("API", c.api_total), key=lambda x: x[1])
    print(f"По цене на горизонте {econ['years']} лет выигрывает: {cheapest[0]}. Учтите требования к данным: "
          f"API подходит, только если данные можно передавать провайдеру.")
    print("Перед закупкой: нагрузочный тест на vLLM с реальными промптами; оценка имеет точность ±30–50%.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sizing", description="Сайзинг LLM-инфраструктуры: GPU, задержка, стоимость.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scenario")
    s.add_argument("path", type=Path)
    s.add_argument("--gpu", action="append")
    s.add_argument("--sort", default="own", choices=list(SORT_KEYS), help=SORT_HELP)
    sub.add_parser("ask", help="ввод параметров по вопросам")
    c = sub.add_parser("calc", help="расчёт с параметрами в командной строке", add_help=False,
                       description="Расчёт конфигурации GPU и стоимости. Не указанные параметры берутся по умолчанию.")
    c.add_argument("-h", "--help", action="help", help="показать эту справку")
    d = Scenario(name="", description="", model="qwen2.5-32b")
    c.add_argument("--model", default=d.model, help=f"модель из config/models.yaml (по умолчанию {d.model}); список: python -m sizing.cli models")
    c.add_argument("--quant", default=d.quant, choices=["fp16", "bf16", "fp8", "int8", "int4", "fp4"], help="квантизация весов: int4 и fp4 в 4 раза меньше памяти, чем fp16; fp8 и fp4 ускоряют вычисления на GPU с их поддержкой")
    c.add_argument("--kv-dtype", default=d.kv_dtype, choices=["fp16", "bf16", "fp8"], help="тип KV-кэша: fp8 вдвое меньше памяти под контекст")
    c.add_argument("--users", type=int, default=d.users, help=f"число пользователей (по умолчанию {d.users})")
    c.add_argument("--requests-per-day", type=float, default=d.requests_per_user_per_day, help="запросов на пользователя в день")
    c.add_argument("--calls-per-request", type=float, default=d.llm_calls_per_request, help="вызовов модели на запрос (агенты: больше 1)")
    c.add_argument("--peak-share", type=float, default=d.peak_hour_share, help="доля дневного трафика в пиковый час")
    c.add_argument("--prompt", type=int, default=d.avg_prompt_tokens, help="средняя длина промпта, токенов")
    c.add_argument("--output", type=int, default=d.avg_output_tokens, help="средняя длина ответа, токенов")
    c.add_argument("--ttft", type=float, default=d.target_ttft_s, help="целевое время до первого токена, с")
    c.add_argument("--tpot", type=float, default=d.target_tpot_ms, help="целевое время на токен, мс")
    c.add_argument("--no-ha", action="store_true", help="без резервной реплики")
    c.add_argument("--working-hours", action="store_true", help="облако арендуется только в рабочие часы")
    c.add_argument("--prefix-cache", type=float, default=0.0, help="доля промпта из кэша префиксов, от 0 до 0.99 (агенты: 0.8–0.9)")
    c.add_argument("--kv-kb", type=float, default=0.0, help="KV-кэш на токен, КБ, вручную (MLA, сжатое внимание); 0: по формуле")
    c.add_argument("--api-in", type=float, help="цена API за 1М входных токенов")
    c.add_argument("--api-out", type=float, help="цена API за 1М выходных токенов")
    c.add_argument("--api-cached", type=float, help="цена API за 1М кэшированных входных токенов")
    c.add_argument("--cloud-reserved", action="store_true", help="облако зарезервировано на весь срок, оплата круглосуточно со скидкой")
    c.add_argument("--reserved-discount", type=float, help="скидка за резерв, доля от 0 до 1 (по умолчанию из config/gpus.yaml)")
    c.add_argument("--infra-share", type=float, help="сеть, СХД и размещение как доля стоимости оборудования, например 0.15")
    c.add_argument("--discount-rate", type=float, help="годовая ставка дисконтирования, доля от 0 до 1, например 0.1; "
                   "оборудование оплачивается сразу, остальные платежи приводятся к сегодняшнему дню (по умолчанию из config/gpus.yaml)")
    c.add_argument("--gpu", action="append", help="ограничить список GPU; можно указать несколько раз")
    c.add_argument("--sort", default="own", choices=list(SORT_KEYS), help=SORT_HELP)
    k = sub.add_parser("kv")
    k.add_argument("model")
    k.add_argument("--context", type=int, required=True)
    k.add_argument("--sequences", type=int, default=1)
    k.add_argument("--kv-dtype", default="fp16")
    sub.add_parser("models")
    sub.add_parser("gpus")
    a = p.parse_args(argv)
    try:
        return run_command(a)
    except ValidationError as exc:
        flag = CALC_FLAGS.get(exc.field) if a.cmd in ("calc", "scenario") and not exc.where else None
        print(f"ошибка в параметрах: {exc.message} (флаг {flag})" if flag else f"ошибка в параметрах: {exc}")
        return 2


# Поля сценария и экономики и флаги calc, которые их задают: сообщение об ошибке называет флаг.
# У scenario из флагов только --gpu: ошибки самого файла сценария приходят с where и называют файл.
CALC_FLAGS = {
    "users": "--users", "requests_per_user_per_day": "--requests-per-day", "llm_calls_per_request": "--calls-per-request",
    "peak_hour_share": "--peak-share", "avg_prompt_tokens": "--prompt", "avg_output_tokens": "--output",
    "target_ttft_s": "--ttft", "target_tpot_ms": "--tpot", "prefix_cache_hit": "--prefix-cache", "kv_kb_per_token": "--kv-kb",
    "api_usd_per_m_input": "--api-in", "api_usd_per_m_output": "--api-out", "api_usd_per_m_cached": "--api-cached",
    "reserved_discount": "--reserved-discount", "infra_share": "--infra-share", "discount_rate": "--discount-rate",
    "model": "--model", "gpus": "--gpu",
}


def run_command(a: argparse.Namespace) -> int:
    if a.cmd == "scenario":
        return cmd_scenario(a.path, a.gpu, a.sort)
    if a.cmd == "ask":
        from .interactive import run
        return run()
    if a.cmd == "calc":
        sc = validate(Scenario(
            name="Расчёт из командной строки", description="", model=a.model, quant=a.quant, kv_dtype=a.kv_dtype,
            users=a.users, requests_per_user_per_day=a.requests_per_day, llm_calls_per_request=a.calls_per_request,
            peak_hour_share=a.peak_share, avg_prompt_tokens=a.prompt, avg_output_tokens=a.output,
            target_ttft_s=a.ttft, target_tpot_ms=a.tpot, ha=not a.no_ha, always_on=not a.working_hours,
            prefix_cache_hit=a.prefix_cache, kv_kb_per_token=a.kv_kb, api_usd_per_m_input=a.api_in,
            api_usd_per_m_output=a.api_out, api_usd_per_m_cached=a.api_cached))
        econ_override = {"cloud_reserved": a.cloud_reserved}
        if a.reserved_discount is not None:
            econ_override["reserved_discount"] = a.reserved_discount
        if a.infra_share is not None:
            econ_override["infra_share"] = a.infra_share
        if a.discount_rate is not None:
            econ_override["discount_rate"] = a.discount_rate
        validate_economics({**load_gpus()[1], **econ_override})
        return report(sc, a.gpu, econ_override, sort=a.sort)
    if a.cmd == "kv":
        models = load_models()
        check_name("model", "модель", a.model, models, MODELS_HINT)
        m = models[a.model]
        per_tok = kv_bytes_per_token(m, a.kv_dtype)
        total = kv_gb_per_sequence(m, a.kv_dtype, a.context) * a.sequences
        print(f"{m.name}: {per_tok / 1024:.0f} КБ на токен; {a.sequences} запрос(ов) по {a.context} токенов: {total:.1f} ГБ KV-кэша")
        for q in ("fp16", "fp8", "int4"):
            print(f"  веса {q}: {weights_gb(m, q):.1f} ГБ")
    elif a.cmd == "models":
        for m in load_models().values():
            moe = f", MoE {m.experts_per_token} из {m.experts} экспертов" if m.is_moe else ""
            attn = (f"MLA, KV-кэш {m.kv_bytes_per_token_fp16 / 1024:.0f} КБ на токен в FP16" if m.kv_bytes_per_token_fp16
                    else f"KV heads {m.kv_heads}")
            print(f"{m.name:<15} {m.params_b:>5} млрд, слоёв {m.layers}, {attn}{moe}")
    elif a.cmd == "gpus":
        gpus, _ = load_gpus()
        for g in gpus.values():
            low = ", ".join(f"{v:.0f} {k}" for k, v in (("FP8", g.fp8_tflops), ("FP4", g.fp4_tflops)) if v)
            print(f"{g.name:<13}{g.vram_gb:>4.0f} ГБ, {g.bandwidth_tbs:.2f} ТБ/с, {g.fp16_tflops:.0f} TFLOPS FP16"
                  f"{', ' + low if low else ''}, {g.tdp_w:.0f} Вт  {g.note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
