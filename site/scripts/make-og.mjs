// Writes .generated/og.html from public/data/summary.json. Render it to public/og.png with any
// headless Chrome at 1200x630 (run locally; the PNG is committed so CI needs no browser).
import { readFileSync, writeFileSync } from 'node:fs';
const { values: v } = JSON.parse(readFileSync('public/data/summary.json', 'utf8'));
const font = (p) => new URL(`../node_modules/${p}`, import.meta.url).href;
const bar = (label, val, cls) => `<div class="r ${cls}"><span class="l">${label}</span><span class="b" style="width:${parseFloat(val) * 5.2}px"></span><span class="v">${val}</span></div>`;
writeFileSync(
  '.generated/og.html',
  `<!doctype html><meta charset="utf-8"><style>
@font-face{font-family:F;src:url(${font('@fontsource-variable/fraunces/files/fraunces-latin-wght-normal.woff2')});font-weight:100 900}
@font-face{font-family:W;src:url(${font('@fontsource-variable/work-sans/files/work-sans-latin-wght-normal.woff2')});font-weight:100 900}
html,body{margin:0;width:1200px;height:630px;background:#FBF8F3;color:#2B2622;font-family:W}
.w{padding:60px 72px;box-sizing:border-box;height:630px;display:flex;flex-direction:column}
.k{font-family:F;font-weight:600;font-size:30px}
h1{font-family:F;font-weight:500;font-size:62px;line-height:1.05;margin:26px 0 0;letter-spacing:-0.02em}
h1 span{display:block;color:#3F6A0C;font-weight:400;margin-top:10px}
.chart{margin-top:auto;display:grid;gap:10px}
.r{display:flex;align-items:center;gap:14px;font-size:22px}
.l{width:300px;color:#5E5853}.b{height:20px;background:#2B2622}.v{font-weight:600}
.d .b{background:#A39E96}.g .b{background:#3D4FA1}.u .b{background:#4D7C0F}</style>
<div class="w"><div class="k">recallgraph</div>
<h1>The graph beat hybrid RAG by ${v.ghAbs_1024} points.<span>Then a one-line rule with no LLM beat the graph.</span></h1>
<div class="chart">${bar('dense RAG', v.r_dense_1024, 'd')}${bar('hybrid RAG', v.r_hybrid_1024, 'h')}${bar('the graph', v.r_graph_1024, 'g')}${bar('user-turn boost, no LLM', v.r_hybrid_userboost_1024, 'u')}</div></div>`,
);
console.log('wrote .generated/og.html');
