// Запускает расчётное ядро веб-версии (docs/index.html) на наборе случаев из stdin и печатает результаты в JSON.
// Используется тестом tests/test_web_parity.py, чтобы веб-версия и Python давали одинаковые цифры.
//
// Вход: { cases: [{ id, s, econ, assume, prices }] }
//   s: поля сценария для расчёта и поля формы для проверки ввода (validate);
//   econ: экономика в формате страницы; assume: { memEff, cmpEff, util } долями;
//   prices: { gpu: { price, platform, cloud } } поверх каталога страницы.
//   probes (необязательно): [{ id, s }] для проверки ввода: validate(s) страницы;
//   messages (необязательно): [{ id, name, v }]: limitViolation(name, v) страницы.
// Выход: { catalog: каталоги, константы и таблица LIMITS страницы, results: { id: результат },
//          validations: { id: ошибка или null }, messages: { id: сообщение или null } }.
const fs = require("fs");
const path = require("path");
const html = fs.readFileSync(path.join(__dirname, "..", "docs", "index.html"), "utf8");
const engine = html.split("// ENGINE START")[1].split("// ENGINE END")[0];
const run = new Function(engine + `
return { MODELS, GPUS, ECON, ASSUME, BYTES_PER_PARAM, QUANT_OVERHEAD, KV_BYTES, VRAM_UTIL, RUNTIME_RESERVE_GB,
         TP_COMM, TP_OPTIONS, GPUS_PER_NODE, HOURS_PER_YEAR, SORT_KEYS, LIMITS, limitOf, compute, sortRows, validate, limitViolation };`)();

const { compute, sortRows, validate, SORT_KEYS, ASSUME } = run;
const DEFAULT_ASSUME = { ...ASSUME };
const catalog = {};
for (const k of ["MODELS", "GPUS", "ECON", "ASSUME", "BYTES_PER_PARAM", "QUANT_OVERHEAD", "KV_BYTES", "VRAM_UTIL",
  "RUNTIME_RESERVE_GB", "TP_COMM", "TP_OPTIONS", "GPUS_PER_NODE", "HOURS_PER_YEAR"]) catalog[k] = JSON.parse(JSON.stringify(run[k]));  // копия до прогона случаев: ASSUME меняется по ходу
catalog.SORT_KEYS = Object.keys(SORT_KEYS);
// Таблица проверки ввода со значениями по умолчанию; бесконечные границы строкой, иначе JSON запишет null
catalog.LIMITS = Object.fromEntries(Object.keys(run.LIMITS).map(n => [n, Object.fromEntries(Object.entries(run.limitOf(n))
  .map(([k, v]) => [k, v === Infinity ? "inf" : v === -Infinity ? "-inf" : v]))]));

const { cases, probes = [], messages = [] } = JSON.parse(fs.readFileSync(0, "utf8"));
const results = {};
for (const c of cases) {
  // ASSUME общий для всего ядра, как на странице: сбрасываем к значениям по умолчанию перед каждым случаем
  Object.assign(ASSUME, DEFAULT_ASSUME, c.assume || {});
  const gpus = JSON.parse(JSON.stringify(run.GPUS));
  for (const [name, p] of Object.entries(c.prices || {})) Object.assign(gpus[name], p);
  const r = compute(c.s, run.MODELS, gpus, c.econ);
  const rows = {};
  for (const { name, p, c: cost } of r.rows) {
    rows[name] = p.feasible
      ? { tp: p.tp, batch: p.batch, replicas: p.replicas, gpus: p.totalGpus, nodes: p.nodes, ttft: p.ttft, tpot_ms: p.tpotMs,
          capex: cost.capex, own: cost.own, cloud: cost.cloud, api: cost.api, tokens_m: cost.tokensM }
      : null;
  }
  const order = {};
  for (const key of Object.keys(SORT_KEYS)) order[key] = sortRows(r.rows, key).map(row => row.name);
  results[c.id] = { invalid: validate(c.s), rows, order, api_total: r.apiTotal,
    best_own: r.bestOwn ? r.bestOwn.name : null, best_cloud: r.bestCloud ? r.bestCloud.name : null };
}
const validations = {};
for (const p of probes) validations[p.id] = run.validate(p.s);
const messageResults = {};
for (const m of messages) messageResults[m.id] = run.limitViolation(m.name, m.v);
// Infinity в JSON не представим: пишем строкой
process.stdout.write(JSON.stringify({ catalog, results, validations, messages: messageResults },
  (k, v) => v === Infinity ? "inf" : v === -Infinity ? "-inf" : v));
