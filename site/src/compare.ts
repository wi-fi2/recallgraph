// Arm/budget comparator over results/retrieval_test.json: for one test question and budget, did
// each arm's packed context hold all the gold evidence, and what filled it.

type Cell = [number | null, number | null, number, number, number]; // all, frac, tokens, chunks, facts
interface Row { id: string; cat: string; gold: number; q: string | null; a: Record<string, Record<string, Cell>> }
interface Data { arms: string[]; budgets: string[]; rows: Row[] }

const NAMES: Record<string, string> = {
  dense: 'dense RAG',
  hybrid: 'hybrid RAG',
  'hybrid+userboost': 'user-turn boost (control)',
  graph: 'graph',
  'graph:no-facts-block': 'graph, no facts block',
  'graph:no-expansion': 'graph, no expansion',
};
const MAIN = ['dense', 'hybrid', 'hybrid+userboost', 'graph'];
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');

export async function mount(root: HTMLElement) {
  const res = await fetch(`${import.meta.env.BASE_URL}data/retrieval.json`);
  if (!res.ok) throw new Error(`retrieval.json: HTTP ${res.status}`);
  const d = (await res.json()) as Data;
  const cats = [...new Set(d.rows.map((r) => r.cat))].sort();
  const state = { i: 0, b: '1024' };
  const disagree = (r: Row, b: string) => {
    const v = MAIN.map((a) => r.a[a][b][0]);
    return v[0] !== null && new Set(v).size > 1;
  };
  state.i = Math.max(0, d.rows.findIndex((r) => r.q && disagree(r, state.b) && r.a.graph[state.b][0] !== r.a['hybrid+userboost'][state.b][0]));

  root.innerHTML = `
    <div class="controls">
      <label>Test question<select id="cq">${cats
        .map(
          (c) =>
            `<optgroup label="${esc(c)}">${d.rows
              .map((r, i) => [r, i] as const)
              .filter(([r]) => r.cat === c)
              .map(([r, i]) => `<option value="${i}">${esc(r.id)}${r.q ? `: ${esc(r.q.length > 70 ? r.q.slice(0, 70) + '…' : r.q)}` : ''}</option>`)
              .join('')}</optgroup>`,
        )
        .join('')}</select></label>
      <div role="group" aria-label="Context budget" class="budgets">${d.budgets.map((b) => `<button type="button" data-b="${b}" aria-pressed="${b === state.b}">${Number(b).toLocaleString('en-US')} tokens</button>`).join(' ')}</div>
      <button type="button" id="cnext">Next question where the arms disagree</button>
    </div>
    <p class="q-text"></p>
    <p class="q-meta"></p>
    <div class="table-wrap"><table class="cmp-table">
      <caption>Packed context per arm at the chosen budget. Source: results/retrieval_test.json</caption>
      <thead><tr><th scope="col">arm</th><th scope="col">all gold in context</th><th scope="col">share of gold found</th><th scope="col">tokens packed</th><th scope="col">chunks</th><th scope="col">facts</th></tr></thead>
      <tbody></tbody>
    </table></div>
    <p class="readout" aria-live="polite"></p>`;
  const sel = root.querySelector<HTMLSelectElement>('#cq')!;
  const tbody = root.querySelector('tbody')!;
  const live = root.querySelector<HTMLElement>('.readout')!;

  function render() {
    const r = d.rows[state.i];
    sel.value = String(state.i);
    root.querySelectorAll('[data-b]').forEach((b) => b.setAttribute('aria-pressed', String((b as HTMLElement).dataset.b === state.b)));
    root.querySelector('.q-text')!.textContent = r.q ?? 'The question text is not in the committed results for this id; LongMemEval has it.';
    root.querySelector('.q-meta')!.textContent = `${r.id}, ${r.cat}, ${r.gold} gold evidence turn${r.gold === 1 ? '' : 's'}`;
    const budget = Number(state.b);
    tbody.innerHTML = d.arms
      .map((a) => {
        const [all, frac, tok, ch, fa] = r.a[a][state.b];
        const hit = all === null ? '<span>not scored</span>' : all === 1 ? '<span class="yes">✓ yes</span>' : '<span class="no">✗ no</span>';
        return `<tr><th scope="row">${esc(NAMES[a] ?? a)}</th><td>${hit}</td><td>${frac === null ? '–' : `${Math.round(frac * 100)}%`}</td><td>${tok.toLocaleString('en-US')} <span class="fill" aria-hidden="true"><i style="width:${Math.min(100, (tok / budget) * 100)}%"></i></span></td><td>${ch}</td><td>${fa}</td></tr>`;
      })
      .join('');
    const found = MAIN.filter((a) => r.a[a][state.b][0] === 1).map((a) => NAMES[a]);
    live.textContent =
      r.a.graph[state.b][0] === null
        ? `${r.id} is not scored: it has no gold evidence.`
        : `At ${budget.toLocaleString('en-US')} tokens, all gold evidence was in context for: ${found.join(', ') || 'none of the four main arms'}.`;
  }

  sel.addEventListener('change', () => {
    state.i = Number(sel.value);
    render();
  });
  root.querySelectorAll<HTMLButtonElement>('[data-b]').forEach((b) =>
    b.addEventListener('click', () => {
      state.b = b.dataset.b!;
      render();
    }),
  );
  root.querySelector('#cnext')!.addEventListener('click', () => {
    for (let k = 1; k <= d.rows.length; k++) {
      const j = (state.i + k) % d.rows.length;
      if (disagree(d.rows[j], state.b)) {
        state.i = j;
        break;
      }
    }
    render();
  });
  render();
}
