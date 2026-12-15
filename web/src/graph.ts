// A small force layout drawn as SVG: entities are nodes, facts are labelled edges.
// Current facts are solid; superseded facts are dashed and faded.

export interface GNode {
  id: string;
  label: string;
}

export interface GEdge {
  id: number;
  source: string;
  target: string;
  relation: string;
  valid_from: string;
  valid_to: string | null;
  current: boolean;
  source_turn: string;
  superseded_by: number[];
}

interface P {
  x: number;
  y: number;
  vx: number;
  vy: number;
}

const SVG = "http://www.w3.org/2000/svg";

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

// Deterministic layout: seeded positions on a circle, then a fixed number of steps.
export function layout(nodes: GNode[], edges: GEdge[], w: number, h: number): Map<string, P> {
  const pos = new Map<string, P>();
  nodes.forEach((n, i) => {
    const a = (2 * Math.PI * i) / Math.max(1, nodes.length);
    pos.set(n.id, { x: w / 2 + (w / 3) * Math.cos(a), y: h / 2 + (h / 3) * Math.sin(a), vx: 0, vy: 0 });
  });
  const ideal = Math.min(160, Math.max(70, Math.sqrt((w * h) / Math.max(1, nodes.length)) * 0.7));
  for (let step = 0; step < 300; step++) {
    const cool = 1 - step / 300;
    for (const a of nodes) {
      const pa = pos.get(a.id)!;
      for (const b of nodes) {
        if (a.id >= b.id) continue;
        const pb = pos.get(b.id)!;
        let dx = pa.x - pb.x;
        let dy = pa.y - pb.y;
        const d2 = Math.max(dx * dx + dy * dy, 25);
        const f = (ideal * ideal) / d2;
        const d = Math.sqrt(d2);
        dx /= d;
        dy /= d;
        pa.vx += dx * f;
        pa.vy += dy * f;
        pb.vx -= dx * f;
        pb.vy -= dy * f;
      }
    }
    for (const e of edges) {
      const ps = pos.get(e.source);
      const pt = pos.get(e.target);
      if (!ps || !pt || ps === pt) continue;
      const dx = pt.x - ps.x;
      const dy = pt.y - ps.y;
      const d = Math.max(Math.sqrt(dx * dx + dy * dy), 1);
      const f = (d - ideal) * 0.05;
      ps.vx += (dx / d) * f;
      ps.vy += (dy / d) * f;
      pt.vx -= (dx / d) * f;
      pt.vy -= (dy / d) * f;
    }
    for (const p of pos.values()) {
      p.vx += (w / 2 - p.x) * 0.01;
      p.vy += (h / 2 - p.y) * 0.01;
      const sp = Math.sqrt(p.vx * p.vx + p.vy * p.vy);
      const lim = 12 * cool + 0.5;
      if (sp > lim) {
        p.vx = (p.vx / sp) * lim;
        p.vy = (p.vy / sp) * lim;
      }
      p.x = Math.min(w - 50, Math.max(50, p.x + p.vx));
      p.y = Math.min(h - 24, Math.max(24, p.y + p.vy));
      p.vx *= 0.6;
      p.vy *= 0.6;
    }
  }
  return pos;
}

export function drawGraph(container: HTMLElement, nodes: GNode[], edges: GEdge[], cited: Set<string>): void {
  container.replaceChildren();
  if (!nodes.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No facts were extracted from these turns.";
    container.append(p);
    return;
  }
  const w = Math.max(container.clientWidth || 560, 320);
  const h = Math.min(420, Math.max(240, 60 + nodes.length * 26));
  const pos = layout(nodes, edges, w, h);
  const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", height: h, role: "img", "aria-label": "Retrieved subgraph" });
  const defs = el("defs", {});
  const marker = el("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 22, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
  marker.append(el("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "arrowhead" }));
  defs.append(marker);
  svg.append(defs);

  // Parallel edges between the same pair are fanned out so their labels do not overlap.
  const pairCount = new Map<string, number>();
  for (const e of edges) {
    const key = [e.source, e.target].sort().join("|");
    const k = pairCount.get(key) ?? 0;
    pairCount.set(key, k + 1);
    const a = pos.get(e.source)!;
    const b = pos.get(e.target)!;
    const g = el("g", { class: `edge ${e.current ? "current" : "superseded"}${cited.has(e.source_turn) ? " cited" : ""}` });
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2;
    const nx = -(b.y - a.y);
    const ny = b.x - a.x;
    const nl = Math.max(Math.sqrt(nx * nx + ny * ny), 1);
    const bend = k === 0 ? 0 : (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 26;
    const cx = mx + (nx / nl) * bend;
    const cy = my + (ny / nl) * bend;
    const path = el("path", { d: `M ${a.x} ${a.y} Q ${cx} ${cy} ${b.x} ${b.y}`, "marker-end": "url(#arrow)" });
    const title = el("title", {});
    title.textContent = `${e.relation.replace(/_/g, " ")}: valid ${e.valid_from} to ${e.valid_to ?? "now"} (from ${e.source_turn})`;
    path.append(title);
    const label = el("text", { x: (mx + cx) / 2, y: (my + cy) / 2 - 4, "text-anchor": "middle", class: "edge-label" });
    label.textContent = `${e.relation.replace(/_/g, " ")}${e.current ? "" : ` (until ${e.valid_to})`}`;
    g.append(path, label);
    svg.append(g);
  }
  for (const n of nodes) {
    const p = pos.get(n.id)!;
    const g = el("g", { class: `node${n.id === "user" ? " user" : ""}` });
    g.append(el("circle", { cx: p.x, cy: p.y, r: n.id === "user" ? 14 : 10 }));
    const t = el("text", { x: p.x, y: p.y + (n.id === "user" ? 30 : 24), "text-anchor": "middle" });
    t.textContent = n.label.length > 28 ? `${n.label.slice(0, 27)}…` : n.label;
    g.append(t);
    svg.append(g);
  }
  container.append(svg);
}
