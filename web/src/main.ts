import "./style.css";
import { drawGraph, type GEdge, type GNode } from "./graph";

interface Turn {
  turn_id: string;
  date: string;
  role: string;
  text: string;
  cited?: boolean;
  label?: string;
}

interface Preset {
  question: string;
  budget: number;
  tight: boolean;
}

interface Info {
  mode: "replay" | "live";
  today: string;
  questions: string[];
  presets: Preset[];
  arms: string[];
  budget: number;
  model: string;
  stats: { chunks: number; entities: number; facts: number; supersedes: number };
  turns: Turn[];
}

interface Answer {
  thread_id: string;
  question: string;
  arm: string;
  answer: string;
  abstained: boolean;
  citations: string[];
  invalid_citations: string[];
  turns: Turn[];
  graph: { nodes: GNode[]; edges: GEdge[] };
  facts_in_context: boolean;
}

const ARM_HELP: Record<string, string> = {
  dense: "embedding similarity only",
  hybrid: "BM25 + embeddings, fused by rank",
  graph: "hybrid seeds + facts, 1-hop expansion, latest valid fact first",
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
let info: Info;
let arm = "graph";
let budget = 0; // the budget of the question being asked
let thread: string | undefined;

function h<K extends keyof HTMLElementTagNameMap>(tag: K, cls = "", text = ""): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
}

async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((data as { detail?: string }).detail ?? `HTTP ${r.status}`);
  return data as T;
}

function renderArms(): void {
  const box = $("arms");
  box.replaceChildren();
  for (const a of info.arms) {
    const b = h("button", a === arm ? "arm active" : "arm", a);
    b.type = "button";
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(a === arm));
    b.title = ARM_HELP[a] ?? "";
    b.onclick = () => {
      arm = a;
      renderArms();
    };
    box.append(b);
  }
}

function renderTimeline(highlight: Set<string> = new Set(), cited: Set<string> = new Set()): void {
  const box = $("timeline");
  box.replaceChildren();
  let current = "";
  let list: HTMLElement | null = null;
  for (const t of info.turns) {
    const session = t.turn_id.split(".")[0];
    if (session !== current) {
      current = session;
      const s = h("div", "session");
      s.append(h("div", "session-head", `${session} · ${t.date}`));
      list = h("div", "turns");
      s.append(list);
      box.append(s);
    }
    const cls = ["turn", t.role, highlight.has(t.turn_id) ? "retrieved" : "", cited.has(t.turn_id) ? "cited" : ""].join(" ");
    const row = h("div", cls);
    row.append(h("span", "tid", t.turn_id), h("span", "text", t.text));
    list!.append(row);
  }
}

function answerCard(a: Answer, compact = false): HTMLElement {
  const card = h("article", "card");
  const head = h("div", "card-head");
  head.append(h("span", `pill ${a.arm}`, a.arm), h("span", "muted", ARM_HELP[a.arm] ?? ""));
  card.append(head);
  const ans = h("p", a.abstained ? "answer abstained" : "answer");
  ans.textContent = a.answer;
  card.append(ans);
  if (a.invalid_citations.length) card.append(h("p", "warn", `Cited turns not in its context: ${a.invalid_citations.join(", ")}`));
  const cited = new Set(a.citations);
  const turns = h("div", "ctx");
  turns.append(h("h3", "", `Context: ${a.turns.length} turn${a.turns.length === 1 ? "" : "s"}${a.facts_in_context ? " + facts" : ""}`));
  for (const t of a.turns) {
    const row = h("div", `turn ${t.role}${t.cited ? " cited" : ""}`);
    row.append(h("span", "tid", `${t.turn_id} · ${t.date}`), h("span", "text", t.text));
    turns.append(row);
  }
  card.append(turns);
  if (!compact) {
    const g = h("div", "graph");
    g.append(h("h3", "", a.facts_in_context ? "Facts in the context" : "Facts the graph holds about these turns (not in this arm's context)"));
    const canvas = h("div", "canvas");
    g.append(canvas);
    card.append(g);
    requestAnimationFrame(() => drawGraph(canvas, a.graph.nodes, a.graph.edges, cited));
  }
  return card;
}

async function ask(compare: boolean): Promise<void> {
  const q = $<HTMLInputElement>("question").value.trim();
  if (!q) return;
  const results = $("results");
  results.replaceChildren(h("p", "muted", "Thinking…"));
  $("go").setAttribute("disabled", "");
  try {
    const arms = compare ? info.arms : [arm];
    const answers: Answer[] = [];
    for (const a of arms) {
      const res = await api<Answer>("/api/ask", { question: q, arm: a, budget, thread_id: thread });
      thread = res.thread_id;
      answers.push(res);
    }
    results.replaceChildren();
    const title = h("h2", "", `${q} · ${budget}-token budget`);
    results.append(title);
    const grid = h("div", compare ? "grid compare" : "grid");
    for (const a of answers) grid.append(answerCard(a, compare && a.arm !== "graph"));
    results.append(grid);
    const retrieved = new Set(answers.flatMap((a) => a.turns.map((t) => t.turn_id)));
    const cited = new Set(answers.flatMap((a) => a.citations));
    renderTimeline(retrieved, cited);
  } catch (e) {
    results.replaceChildren(h("p", "warn", (e as Error).message));
  } finally {
    $("go").removeAttribute("disabled");
  }
}

async function main(): Promise<void> {
  info = await api<Info>("/api/demo");
  budget = info.budget;
  const mode = $("mode");
  mode.textContent = info.mode === "replay" ? "replay · recorded answers, no API key" : `live · ${info.model}`;
  mode.classList.add(info.mode);
  $("stats").textContent = `· ${info.stats.chunks} turns, ${info.stats.facts} facts, ${info.stats.supersedes} supersessions · today is ${info.today.slice(0, 10)}`;
  $("hint").textContent =
    info.mode === "replay"
      ? `Replay mode: pick a question. Each arm gets the same context budget: ${info.budget} tokens, or less for the "tight" presets, picked to show the arms disagreeing.`
      : `Live mode: ask anything. Each arm gets the same ${info.budget}-token context budget.`;
  const input = $<HTMLInputElement>("question");
  if (info.mode === "replay") input.readOnly = true;
  const presets = $("presets");
  for (const p of info.presets) {
    const b = h("button", p.tight ? "preset tight" : "preset", p.tight ? `${p.question} (${p.budget} tokens)` : p.question);
    b.type = "button";
    b.onclick = () => {
      input.value = p.question;
      budget = p.budget;
      void ask(p.tight);
    };
    presets.append(b);
  }
  input.addEventListener("input", () => {
    budget = info.budget;
  });
  renderArms();
  renderTimeline();
  $("form").addEventListener("submit", (e) => {
    e.preventDefault();
    void ask(false);
  });
  $("compare").onclick = () => void ask(true);
}

main().catch((e) => {
  $("results").replaceChildren(h("p", "warn", `Could not reach the API: ${(e as Error).message}`));
});
