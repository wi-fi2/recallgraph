// Two-clock timeline over the demo user's history (demo/memory.db exported at build time), plus the
// recorded answers of each arm for the preset questions (site/export/demo_answers.json).
// The supersession rule mirrors Store.latest(): follow supersedes edges the agent knew of by the
// scrub date whose successor had started by then.

interface Fact { id: number; s: string; rel: string; o: string; vf: string; vt: string | null; rec: string; turn: string; ex: number }
interface Edge { n: number; o: number; at: string; rec: string }
interface Turn { id: string; session: string; role: string; date: string; text: string }
interface Answer { question: string; arm: string; budget: number; tight: boolean; answer: string; citations: string[]; turns: { turn_id: string; cited: boolean }[]; facts_in_context: boolean; abstained: boolean }
interface Demo { start: string; today: string; sessions: string[]; facts: Fact[]; edges: Edge[]; turns: Turn[]; presets: { question: string; budget: number; tight: boolean }[]; answers: Answer[]; model: string }

const LABELS: Record<string, string> = {
  'user|in_live': 'lives in',
  'user|at_work': 'works at',
  'user|job_title': 'job title',
  'user|10k_best_personal': '10K personal best',
  'user|own': 'guitar owned',
  'user|hobby': 'hobby',
  'user|teacher': 'guitar teacher',
  'user|goal': 'goal',
  'user|attended': 'races run',
  'user|plan_to': 'plans',
  'Mango|pet': 'Mango is a',
  'Mango|family_member': 'Mango, family of',
};
const DAY = 86400000;
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
const fmt = (iso: string) => new Date(iso.slice(0, 10) + 'T00:00:00Z').toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const ms = (iso: string) => Date.parse(iso.slice(0, 10) + 'T00:00:00Z');

export async function mount(root: HTMLElement) {
  const res = await fetch(`${import.meta.env.BASE_URL}data/demo.json`);
  if (!res.ok) throw new Error(`demo.json: HTTP ${res.status}`);
  const d = (await res.json()) as Demo;
  const t0 = ms(d.start);
  const t1 = ms(d.today);
  const days = Math.round((t1 - t0) / DAY);
  const pos = (iso: string) => Math.max(0, Math.min(100, ((ms(iso) - t0) / (t1 - t0)) * 100));
  const isoOf = (day: number) => new Date(t0 + day * DAY).toISOString().slice(0, 10);
  const byId = new Map(d.facts.map((f) => [f.id, f]));
  const turnText = new Map(d.turns.map((t) => [t.id, t]));

  function latest(fid: number, known: string, valid: string): number {
    const seen = new Set([fid]);
    let cur = fid;
    for (;;) {
      const nxt = d.edges.filter((e) => e.o === cur && e.rec <= known && e.at <= valid && !seen.has(e.n)).sort((a, b) => (a.at < b.at ? -1 : 1));
      if (!nxt.length) return cur;
      cur = nxt[nxt.length - 1].n;
      seen.add(cur);
    }
  }
  const knownEnd = (fid: number, known: string) => {
    const ends = d.edges.filter((e) => e.o === fid && e.rec <= known).map((e) => e.at).sort();
    return ends[0] ?? null;
  };

  // rows: one per (subject, relation), exclusive chains first
  const groups = new Map<string, Fact[]>();
  for (const f of d.facts) {
    const k = `${f.s}|${f.rel}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k)!.push(f);
  }
  const rows = [...groups.entries()].sort((a, b) => b[1][0].ex - a[1][0].ex || b[1].length - a[1].length || (a[1][0].vf < b[1][0].vf ? -1 : 1));

  const sessDays = d.sessions.map((s) => Math.round((ms(s) - t0) / DAY));
  root.innerHTML = `
    <div class="clock-head">
      <p class="clock-date" aria-hidden="true"></p>
      <div class="clock-keys" aria-hidden="true">
        <span class="key"><i class="k-cur"></i>true now, as far as the agent knows</span>
        <span class="key"><i class="k-sup"></i>superseded</span>
        <span class="key"><i class="k-plan"></i>known, starts later</span>
        <span class="key"><i class="k-learn"></i>when the agent learned it</span>
      </div>
    </div>
    <div class="scrub">
      <button type="button" data-step="-1" aria-label="Previous session">‹</button>
      <input type="range" min="0" max="${days}" step="1" aria-label="Date" />
      <button type="button" data-step="1" aria-label="Next session">›</button>
    </div>
    <div class="lanes" style="--label-w: 150px">
      <div class="ruler" aria-hidden="true">
        ${sessDays.map((s) => `<i class="sess" style="left:${(s / days) * 100}%"></i>`).join('')}
        ${[d.start, '2024-07-01', '2025-01-01', d.today].map((x, i, all) => `<span style="left:${pos(x)}%;transform:translateX(${i === 0 ? '0' : i === all.length - 1 ? '-100%' : '-50%'})">${fmt(x).replace(/^\d+ /, '')}</span>`).join('')}
      </div>
      <div class="rows" role="list" aria-label="Facts by relation"></div>
    </div>
    <dl class="beliefs" aria-label="What the agent believes on this date"></dl>
    <p class="readout" aria-live="polite"></p>
    <div class="presets">
      <h4>Ask the memory, as of ${esc(fmt(d.today))}</h4>
      <div class="chips" role="group" aria-label="Preset questions"></div>
      <div class="answers"></div>
      <p class="fine">Recorded answers from ${esc(d.model.replace('gemini:', ''))}, replayed: retrieval ran for real on the stored vectors. The two questions marked with a budget use a tight context, picked to show the arms disagreeing on a changed fact. They are an illustration, not evidence.</p>
    </div>`;

  const input = root.querySelector<HTMLInputElement>('input[type=range]')!;
  const dateEl = root.querySelector<HTMLElement>('.clock-date')!;
  const rowsEl = root.querySelector<HTMLElement>('.rows')!;
  const beliefs = root.querySelector<HTMLElement>('.beliefs')!;
  const live = root.querySelector<HTMLElement>('.readout')!;

  rowsEl.innerHTML = rows
    .map(([k, fs]) => {
      const label = LABELS[k] ?? k.replace('|', ' ');
      return `<div class="row" role="listitem"><div class="row-label">${esc(label)}</div><div class="track">${fs
        .map((f) => {
          const point = !f.ex && f.vt && f.vt.slice(0, 10) === f.vf.slice(0, 10);
          return `<div class="seg${point ? ' point' : ''}" data-id="${f.id}" style="left:${pos(f.vf)}%" title="${esc(`${f.o}: true from ${fmt(f.vf)}, learned ${fmt(f.rec)} (${f.turn})`)}"><span>${point ? '' : esc(f.o)}</span></div><i class="learn" data-id="${f.id}" style="left:${pos(f.rec)}%" aria-hidden="true"></i>`;
        })
        .join('')}<i class="now" aria-hidden="true"></i></div></div>`;
    })
    .join('');

  function render(day: number) {
    const T = `${isoOf(day)}T23:59`;
    dateEl.textContent = fmt(T);
    input.setAttribute('aria-valuetext', fmt(T));
    rowsEl.querySelectorAll<HTMLElement>('.now').forEach((n) => (n.style.left = `${(day / days) * 100}%`));
    for (const f of d.facts) {
      const seg = rowsEl.querySelector<HTMLElement>(`.seg[data-id="${f.id}"]`)!;
      const tick = rowsEl.querySelector<HTMLElement>(`.learn[data-id="${f.id}"]`)!;
      const known = f.rec <= T;
      seg.classList.toggle('hidden', !known);
      tick.classList.toggle('hidden', !known);
      seg.setAttribute('aria-hidden', String(!known));
      seg.classList.remove('sup', 'plan');
      if (!known || seg.classList.contains('point')) continue;
      let end: string;
      if (f.vf > T) {
        seg.classList.add('plan');
        end = new Date(ms(f.vf) + 30 * DAY).toISOString();
      } else if (latest(f.id, T, T) !== f.id) {
        seg.classList.add('sup');
        end = knownEnd(f.id, T) ?? T;
      } else end = T;
      seg.style.width = `${Math.max(0.8, pos(end) - pos(f.vf))}%`;
    }
    // what the agent believes now
    const out: string[] = [];
    const said: string[] = [];
    for (const [k, fs] of rows) {
      const known = fs.filter((f) => f.rec <= T);
      if (!known.length) continue;
      const cur = known.filter((f) => f.vf <= T && latest(f.id, T, T) === f.id);
      const was = known.filter((f) => f.vf <= T && latest(f.id, T, T) !== f.id);
      const pend = known.filter((f) => f.vf > T);
      const label = LABELS[k] ?? k.replace('|', ' ');
      const curText = cur.map((f) => esc(f.o)).join(', ') || '<span class="was">nothing current</span>';
      out.push(
        `<div><dt>${esc(label)}</dt><dd>${curText}${was.length ? ` <span class="was">${was.map((f) => esc(f.o)).join(', ')}</span>` : ''}${pend.map((f) => `<br><span class="pend">${esc(f.o)} from ${fmt(f.vf)}, known since ${fmt(f.rec)}</span>`).join('')}</dd></div>`,
      );
      if (fs[0].ex && cur.length) said.push(`${label} ${cur.map((f) => f.o).join(', ')}`);
    }
    beliefs.innerHTML = out.join('');
    live.textContent = `On ${fmt(T)} the agent believes: ${said.join('; ') || 'nothing yet'}.`;
  }

  input.value = String(days);
  render(days);
  input.addEventListener('input', () => render(Number(input.value)));
  root.querySelectorAll<HTMLButtonElement>('[data-step]').forEach((b) =>
    b.addEventListener('click', () => {
      const cur = Number(input.value);
      const dir = Number(b.dataset.step);
      const target = dir > 0 ? sessDays.find((s) => s > cur) ?? days : [...sessDays].reverse().find((s) => s < cur) ?? 0;
      input.value = String(target);
      render(target);
    }),
  );

  // presets: each arm's recorded answer
  const chips = root.querySelector<HTMLElement>('.chips')!;
  const answersEl = root.querySelector<HTMLElement>('.answers')!;
  chips.innerHTML = d.presets
    .map((p, i) => `<button type="button" data-i="${i}" aria-pressed="false">${esc(p.question)}${p.tight ? ` <span class="mono">(${p.budget} tokens)</span>` : ''}</button>`)
    .join('');
  function showPreset(i: number) {
    const p = d.presets[i];
    chips.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(Number((b as HTMLElement).dataset.i) === i)));
    const arms = d.answers.filter((a) => a.question === p.question && a.budget === p.budget);
    answersEl.innerHTML = arms
      .map((a) => {
        const turns = a.turns
          .map((t) => {
            const tt = turnText.get(t.turn_id);
            const snippet = tt ? tt.text.slice(0, 110) + (tt.text.length > 110 ? '…' : '') : '';
            return `<li class="${t.cited ? 'cited' : ''}"><b>${esc(t.turn_id)}</b>${t.cited ? '<span class="sr-only">cited: </span>' : ''}${esc(snippet)}</li>`;
          })
          .join('');
        return `<div class="ans a-${a.arm}"><h5>${esc(a.arm)}</h5><p class="reply">${esc(a.answer)}</p><ul aria-label="Turns in its context">${turns}</ul><p class="meta">${a.turns.length} turns in context at ${a.budget} tokens; facts block ${a.facts_in_context ? 'included' : 'not included'}. Cited turns in colour.</p></div>`;
      })
      .join('');
  }
  chips.addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-i]');
    if (b) showPreset(Number(b.dataset.i));
  });
  const firstTight = d.presets.findIndex((p) => p.tight);
  showPreset(firstTight >= 0 ? firstTight : 0);
  void byId;
}
