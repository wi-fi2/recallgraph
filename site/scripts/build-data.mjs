// Reads the committed results/ and demo/ files and writes the trimmed JSON the page is built from.
// Every number on the page comes from here: index.html has {{key}} placeholders filled at build time
// (vite.config.ts), and the interactives load public/data/*.json. A missing source fails the build.
import { execSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const site = resolve(here, '..');
const repo = resolve(site, '..');
const out = join(site, 'public', 'data');
mkdirSync(out, { recursive: true });

function need(rel) {
  const p = join(repo, rel);
  if (!existsSync(p)) throw new Error(`build-data: missing source file ${rel}`);
  return p;
}
const json = (rel) => JSON.parse(readFileSync(need(rel), 'utf8'));
function check(cond, msg) {
  if (!cond) throw new Error(`build-data: ${msg}`);
}

const sha = process.env.GITHUB_SHA || execSync('git rev-parse HEAD', { cwd: repo }).toString().trim();
const shortSha = sha.slice(0, 7);
const blob = (rel) => `https://github.com/wi-fi2/recallgraph/blob/${sha}/${rel}`;

// formatting: the same precision as the README
const pct1 = (x) => `${(x * 100).toFixed(1)}%`;
const pct0 = (x) => `${Math.round(x * 100)}%`;
const pp = (x) => `${x < 0 ? '−' : '+'}${Math.abs(x * 100).toFixed(1)}`;
const ci = (d) => `[${pp(d.lo)}, ${pp(d.hi)}]`;
const int = (n) => Math.round(n).toLocaleString('en-US');

// ---------- retrieval (test) ----------
const rt = json('results/retrieval_test.json');
const BUDGETS = rt.meta.budgets.map(String);
const ARMS = ['dense', 'hybrid', 'hybrid+userboost', 'graph', 'graph:no-facts-block', 'graph:no-expansion'];
const MAIN = ['dense', 'hybrid', 'hybrid+userboost', 'graph'];
check(BUDGETS.join() === '512,1024,2048', 'budgets changed');
for (const b of BUDGETS) for (const a of ARMS) check(rt.summary.by_budget[b].recall_all[a], `missing recall ${a}@${b}`);
const recall = (a, b) => rt.summary.by_budget[b].recall_all[a];
const paired = (k, b) => {
  const p = rt.summary.by_budget[b].paired[k];
  check(p, `missing paired ${k}@${b}`);
  return p;
};
// cross-check the summary against the rows
{
  const rows = rt.rows.filter((r) => r.arms.graph['1024'].all !== null);
  check(rows.length === rt.summary.n_scored, 'scored count');
  const m = rows.reduce((a, r) => a + r.arms.graph['1024'].all, 0) / rows.length;
  check(Math.abs(m - recall('graph', '1024').mean) < 1e-9, 'graph@1024 mean');
}

// ---------- QA ----------
const qa = json('results/qa_test.json');
const qaG = qa.summary.groups['knowledge-update + temporal-reasoning'];
const qaFirst = json('results/qa_test_first_run.json').summary.groups['knowledge-update + temporal-reasoning'];
const audit = json('results/audit.json');
const judge = json('results/judge_calibration.json').summary;
const fix = json('results/fix_steps.json');
const ubDev = json('results/userboost_dev.json');

const first = fix.steps[0].test;
const v = {
  sha,
  shortSha,
  nTest: String(rt.summary.n_questions),
  nScored: String(rt.summary.n_scored),
  userShare: pct0(audit.gold_roles['test:150'].user_share),
  goldTurns: String(audit.gold_roles['test:150'].gold_turns),
  userTurns: String(audit.gold_roles['test:150'].user_turns),
  extractTokens: int(audit.extraction_usage.total_tokens),
  extractReq: String(audit.extraction_usage.requests),
  extractModel: audit.extraction_usage.model,
  boost: ubDev.user_boost.toFixed(1),
  boostGrid: String(ubDev.all.length),
  boostDev: ubDev.best.objective.toFixed(3),
  hybridDev: ubDev.all.find((x) => x.user_boost === 1).objective.toFixed(3),
  // QA
  qaN: String(qaG.n),
  qaGraph: pct1(qaG.accuracy.graph.mean),
  qaHybrid: pct1(qaG.accuracy.hybrid.mean),
  qaDense: pct1(qaG.accuracy.dense.mean),
  qaGH: pp(qaG.paired['graph - hybrid'].diff),
  qaGHci: ci(qaG.paired['graph - hybrid']),
  qaGHw: String(qaG.paired['graph - hybrid'].wins),
  qaGHl: String(qaG.paired['graph - hybrid'].losses),
  qaGD: pp(qaG.paired['graph - dense'].diff),
  qaGDci: ci(qaG.paired['graph - dense']),
  qaGDw: String(qaG.paired['graph - dense'].wins),
  qaGDl: String(qaG.paired['graph - dense'].losses),
  qaFirstGH: pp(qaFirst.paired['graph - hybrid'].diff),
  qaFirstGHci: ci(qaFirst.paired['graph - hybrid']),
  qaBudget: int(qa.meta.budget),
  qaPlanned: String(qa.meta.planned_questions),
  answerModel: qa.meta.answer_model.replace('gemini:', ''),
  judgeModel: qa.meta.judge_model.replace('gemini:', ''),
  judgeN: String(judge.n),
  judgeAgree: pct0(judge.agreement),
  auditCases: String(audit.judge_audit_sheet.cases),
  firstCommit: fix.steps[0].commit,
  nFixSteps: String(fix.steps.length - 1),
  factFrac: pct0(rt.meta.params.fact_frac),
};
for (const b of BUDGETS) {
  for (const a of ARMS) {
    const r = recall(a, b);
    const k = a.replace(/[^a-z]/g, '_');
    v[`r_${k}_${b}`] = pct1(r.mean);
    v[`rlo_${k}_${b}`] = pct1(r.lo);
    v[`rhi_${k}_${b}`] = pct1(r.hi);
  }
  for (const [key, label] of [
    ['graph - hybrid', 'gh'],
    ['graph - dense', 'gd'],
    ['graph - hybrid+userboost', 'gu'],
    ['graph:no-expansion - hybrid', 'xh'],
    ['graph:no-facts-block - hybrid', 'fh'],
  ]) {
    const p = paired(key, b);
    v[`${label}_${b}`] = pp(p.diff);
    v[`${label}ci_${b}`] = ci(p);
    v[`${label}w_${b}`] = String(p.wins);
    v[`${label}l_${b}`] = String(p.losses);
  }
  v[`first_gh_${b}`] = pp(first.paired[b]['graph - hybrid'].diff);
}
const ku = rt.summary.by_budget['1024'].by_category['knowledge-update'];
v.kuN = String(ku.n);
v.kuGH = pp(ku['graph - hybrid'].diff);
v.kuGHci = ci(ku['graph - hybrid']);
v.ssaU = pct1(rt.summary.by_budget['1024'].by_category['single-session-assistant']['hybrid+userboost']);
v.ssaH = pct1(rt.summary.by_budget['1024'].by_category['single-session-assistant'].hybrid);
// how many points the control leads by, as a positive magnitude, for prose
for (const b of BUDGETS) v[`ghAbs_${b}`] = Math.abs(paired('graph - hybrid', b).diff * 100).toFixed(1);
for (const b of BUDGETS) v[`gu_abs_${b}`] = Math.abs(paired('graph - hybrid+userboost', b).diff * 100).toFixed(1);

const src = {
  retrieval: blob('results/retrieval_test.json'),
  qa: blob('results/qa_test.json'),
  qa_first: blob('results/qa_test_first_run.json'),
  audit: blob('results/audit.json'),
  judge: blob('results/judge_calibration.json'),
  judge_sheet: blob('results/judge_audit_sheet.csv'),
  fix: blob('results/fix_steps.json'),
  userboost: blob('results/userboost_dev.json'),
  method: blob('docs/method.md'),
  readme: blob('README.md'),
  history: blob('demo/history.json'),
  memory: blob('demo/memory.db'),
  answers: blob('site/export/demo_answers.json'),
  store: blob('src/recallgraph/store.py'),
  retrieve: blob('src/recallgraph/retrieve.py'),
  results_tree: `https://github.com/wi-fi2/recallgraph/tree/${sha}/results`,
};
for (const [k, u] of Object.entries(src)) v[`src_${k}`] = u;

// ---------- comparator rows ----------
const qText = new Map(qa.rows.map((r) => [r.qid, r.question]));
const comp = rt.rows.map((r) => ({
  id: r.qid,
  cat: r.category,
  gold: r.n_gold,
  q: qText.get(r.qid) ?? null,
  a: Object.fromEntries(
    ARMS.map((a) => [a, Object.fromEntries(BUDGETS.map((b) => {
      const x = r.arms[a][b];
      return [b, [x.all, x.frac === null ? null : Math.round(x.frac * 1000) / 1000, x.tokens, x.chunks, x.facts]];
    }))]),
  ),
}));
writeFileSync(join(out, 'retrieval.json'), JSON.stringify({ arms: ARMS, budgets: BUDGETS, rows: comp }));

// ---------- the demo: history, facts, supersedes, recorded answers ----------
const history = json('demo/history.json');
const answers = json('site/export/demo_answers.json');
const db = new DatabaseSync(need('demo/memory.db'), { readOnly: true });
const facts = db
  .prepare(
    `select f.id, es.name s, f.relation rel, eo.name o, f.valid_from vf, f.valid_to vt, f.recorded_at rec,
            f.source_turn turn, f.exclusive ex from facts f
     join entities es on es.id = f.subject join entities eo on eo.id = f.object order by f.valid_from, f.id`,
  )
  .all()
  .map((r) => ({ ...r }));
const edges = db.prepare('select new_id n, old_id o, at, recorded_at rec from supersedes').all().map((r) => ({ ...r }));
const chunks = db.prepare('select turn_id, session, role, date, text, part from chunks order by rowid').all();
const turns = [];
for (const c of chunks) {
  const last = turns[turns.length - 1];
  if (last && last.id === c.turn_id) last.text += ' ' + c.text;
  else turns.push({ id: c.turn_id, session: c.session, role: c.role, date: c.date.slice(0, 10), text: c.text });
}
db.close();
check(facts.length === answers.stats.facts && edges.length === answers.stats.supersedes, 'demo export does not match demo/memory.db');
writeFileSync(
  join(out, 'demo.json'),
  JSON.stringify({
    start: history.sessions[0].date,
    today: history.today,
    sessions: history.sessions.map((s) => s.date),
    facts,
    edges,
    turns,
    presets: answers.presets,
    answers: answers.answers,
    model: answers.model,
  }),
);
const firstUser = (i) => history.sessions[i].turns.find((t) => t.role === 'user').content;
const moveIdx = history.sessions.findIndex((s) => /moved to/i.test(s.turns[0].content));
check(moveIdx > 0, 'demo history has no move');
v.q1date = history.sessions[0].date.slice(0, 10);
v.q1text = firstUser(0).split(/(?<=\.) /).find((x) => /live in/i.test(x));
check(v.q1text, 'demo history: no sentence about where the user lives');
v.q2date = history.sessions[moveIdx].date.slice(0, 10);
v.q2text = firstUser(moveIdx).split('. ')[0] + '.';
v.demoFacts = String(facts.length);
v.demoEdges = String(edges.length);
v.demoSessions = String(history.sessions.length);
v.demoBudget = String(answers.presets.find((p) => !p.tight).budget);
v.tightBudget = String(history.tight_budget);

// ---------- build-time SVG ----------
const COL = { dense: 'var(--grey-ink)', hybrid: 'var(--ink)', 'hybrid+userboost': 'var(--sage)', graph: 'var(--indigo)' };
const SHAPE = { dense: 'circle', hybrid: 'square', 'hybrid+userboost': 'triangle', graph: 'diamond' };
function mark(shape, x, y, r, cls) {
  if (shape === 'circle') return `<circle cx="${x}" cy="${y}" r="${r}" class="${cls}"/>`;
  if (shape === 'square') return `<rect x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" class="${cls}"/>`;
  if (shape === 'triangle') return `<path d="M${x} ${y - r * 1.2} L${x + r * 1.15} ${y + r * 0.8} L${x - r * 1.15} ${y + r * 0.8}Z" class="${cls}"/>`;
  return `<path d="M${x} ${y - r * 1.3} L${x + r * 1.3} ${y} L${x} ${y + r * 1.3} L${x - r * 1.3} ${y}Z" class="${cls}"/>`;
}
const SHORT = { dense: 'dense', hybrid: 'hybrid', 'hybrid+userboost': 'user boost', graph: 'graph' };
const LABEL = { dense: 'dense RAG', hybrid: 'hybrid RAG', 'hybrid+userboost': 'user-turn boost, no LLM', graph: 'the graph' };

function heroLine() {
  // the four arms on one 0-100% line at 1,024 tokens; labels on three tiers so none collide
  const W = 360, L = 14, R = 14, y = 104;
  const x = (f) => L + f * (W - L - R);
  let s = `<svg viewBox="0 0 ${W} 176" class="hero-line" role="img" aria-labelledby="hl-t hl-d"><title id="hl-t">All-gold evidence recall at 1,024 tokens</title><desc id="hl-d">${MAIN.map((a) => `${LABEL[a]}: ${pct1(recall(a, '1024').mean)}`).join('; ')}</desc>`;
  s += `<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" class="axis"/>`;
  for (const t of [0, 0.5, 1]) s += `<line x1="${x(t)}" x2="${x(t)}" y1="${y - 4}" y2="${y + 4}" class="axis"/><text x="${x(t)}" y="${y + 18}" class="tk" text-anchor="${t === 0 ? 'start' : t === 1 ? 'end' : 'middle'}">${t * 100}%</text>`;
  // tier: negative = above the line, positive = below; anchor per label
  const place = { dense: [46, 'middle'], graph: [46, 'middle'], hybrid: [-30, 'middle'], 'hybrid+userboost': [-72, 'end'] };
  for (const a of ['dense', 'hybrid', 'graph', 'hybrid+userboost']) {
    const m = recall(a, '1024').mean;
    const [tier, anchor] = place[a];
    const ly = y + tier;
    const up = tier < 0;
    s += `<line x1="${x(m)}" x2="${x(m)}" y1="${y}" y2="${up ? ly + 4 : ly - 14}" class="lead"/>`;
    s += mark(SHAPE[a], x(m), y, 6, `m-${a.replace('+', '-')}`);
    const tx = anchor === 'end' ? x(m) + 8 : x(m);
    s += `<text x="${tx}" y="${up ? ly - 12 : ly}" text-anchor="${anchor}" class="lv">${pct1(m)}</text><text x="${tx}" y="${up ? ly + 1 : ly + 14}" text-anchor="${anchor}" class="ll">${LABEL[a]}</text>`;
  }
  return s + '</svg>';
}

function recallChart() {
  // slope chart: recall by budget, one line per arm, with 95% intervals as whiskers
  const W = 460, H = 330, L = 44, R = 168, T = 16, B = 40;
  const xs = (i) => L + (i * (W - L - R)) / (BUDGETS.length - 1);
  const ys = (f) => T + (1 - f) * (H - T - B);
  let s = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-labelledby="rc-t rc-d"><title id="rc-t">All-gold evidence recall by context budget, four arms</title><desc id="rc-d">${MAIN.map((a) => `${LABEL[a]}: ${BUDGETS.map((b) => `${b} tokens ${pct1(recall(a, b).mean)}`).join(', ')}`).join('; ')}</desc>`;
  for (const t of [0.2, 0.4, 0.6, 0.8, 1]) s += `<line x1="${L}" x2="${W - R + 8}" y1="${ys(t)}" y2="${ys(t)}" class="grid"/><text x="${L - 8}" y="${ys(t) + 4}" text-anchor="end" class="tk">${t * 100}%</text>`;
  BUDGETS.forEach((b, i) => (s += `<text x="${xs(i)}" y="${H - 14}" text-anchor="middle" class="tk">${int(Number(b))} tokens</text>`));
  for (const a of MAIN) {
    const c = a.replace('+', '-');
    s += `<polyline class="ln l-${c}" points="${BUDGETS.map((b, i) => `${xs(i)},${ys(recall(a, b).mean)}`).join(' ')}"/>`;
    BUDGETS.forEach((b, i) => {
      const r = recall(a, b);
      s += `<line class="wh l-${c}" x1="${xs(i)}" x2="${xs(i)}" y1="${ys(r.lo)}" y2="${ys(r.hi)}"/>`;
      s += mark(SHAPE[a], xs(i), ys(r.mean), 5, `m-${c}`);
    });
    const last = recall(a, '2048').mean;
    const nudge = { dense: 0, hybrid: 9, 'hybrid+userboost': 0, graph: -2 }[a];
    s += `<text x="${xs(2) + 14}" y="${ys(last) + 4 + nudge}" class="ll t-${c}">${SHORT[a]} ${pct1(last)}</text>`;
  }
  return s + '</svg>';
}

function recallTable() {
  return ARMS.map(
    (a) =>
      `<tr${MAIN.includes(a) ? '' : ' class="abl"'}><th scope="row"><code>${a}</code></th>${BUDGETS.map((b) => {
        const r = recall(a, b);
        return `<td>${pct1(r.mean)} <span class="ci-t">[${pct1(r.lo)}, ${pct1(r.hi)}]</span></td>`;
      }).join('')}</tr>`,
  ).join('');
}

function pairedTable() {
  return [
    ['graph - dense', 'graph − dense'],
    ['graph - hybrid', 'graph − hybrid'],
    ['graph - hybrid+userboost', 'graph − user-turn boost'],
    ['graph:no-expansion - hybrid', 'no expansion − hybrid'],
    ['graph:no-facts-block - hybrid', 'no facts block − hybrid'],
  ]
    .map(
      ([k, label]) =>
        `<tr><th scope="row">${label}</th>${BUDGETS.map((b) => {
          const p = paired(k, b);
          return `<td class="${p.lo > 0 ? 'pos' : p.hi < 0 ? 'neg' : ''}">${pp(p.diff)} pp <span class="ci-t">${ci(p)}</span><br><span class="wl">${p.wins} won, ${p.losses} lost</span></td>`;
        }).join('')}</tr>`,
    )
    .join('');
}

function categoryTable() {
  const cats = rt.summary.by_budget['1024'].by_category;
  return Object.entries(cats)
    .map(
      ([c, x]) =>
        `<tr><th scope="row">${c}</th><td>${x.n}</td><td>${pct1(x.dense)}</td><td>${pct1(x.hybrid)}</td><td>${pct1(x['hybrid+userboost'])}</td><td>${pct1(x.graph)}</td><td>${pp(x['graph - hybrid'].diff)} <span class="ci-t">${ci(x['graph - hybrid'])}</span></td></tr>`,
    )
    .join('');
}

function qaTable() {
  return Object.entries(qa.summary.groups)
    .map(
      ([g, x]) =>
        `<tr><th scope="row">${g}</th><td>${x.n}</td><td>${pct1(x.accuracy.dense.mean)}</td><td>${pct1(x.accuracy.hybrid.mean)}</td><td>${pct1(x.accuracy.graph.mean)}</td><td>${pp(x.paired['graph - hybrid'].diff)} pp <span class="ci-t">${ci(x.paired['graph - hybrid'])}</span></td></tr>`,
    )
    .join('');
}

function firstRunTable() {
  const row = (label, get) => `<tr><th scope="row">${label}</th>${BUDGETS.map((b) => `<td>${get(b)}</td>`).join('')}</tr>`;
  return (
    row('first run', (b) => `${pp(first.paired[b]['graph - hybrid'].diff)} <span class="ci-t">${ci(first.paired[b]['graph - hybrid'])}</span>`) +
    row('corrected', (b) => `${pp(paired('graph - hybrid', b).diff)} <span class="ci-t">${ci(paired('graph - hybrid', b))}</span>`)
  );
}

const fragments = {
  heroLine: heroLine(),
  recallChart: recallChart(),
  recallTable: recallTable(),
  pairedTable: pairedTable(),
  categoryTable: categoryTable(),
  qaTable: qaTable(),
  firstRunTable: firstRunTable(),
};
void COL;

writeFileSync(join(out, 'summary.json'), JSON.stringify({ values: v }, null, 1));
mkdirSync(join(site, '.generated'), { recursive: true });
writeFileSync(join(site, '.generated', 'fragments.json'), JSON.stringify(fragments));
console.log(`build-data: ${comp.length} test questions, ${facts.length} demo facts, ${answers.answers.length} recorded answers, results @ ${shortSha}`);
