import { readFileSync } from 'node:fs';
import { defineConfig, type Plugin } from 'vite';

// Fills {{key}} and {{frag:name}} in index.html from the JSON that scripts/build-data.mjs wrote
// from results/. An unknown key fails the build, so no number can be typed by hand.
function fromResults(): Plugin {
  return {
    name: 'from-results',
    transformIndexHtml(html) {
      const { values } = JSON.parse(readFileSync('public/data/summary.json', 'utf8'));
      const frags = JSON.parse(readFileSync('.generated/fragments.json', 'utf8'));
      return html.replace(/\{\{(frag:)?([A-Za-z0-9_]+)\}\}/g, (_m, frag, key) => {
        const v = frag ? frags[key] : values[key];
        if (v === undefined) throw new Error(`index.html: no value for {{${frag ?? ''}${key}}}`);
        return String(v);
      });
    },
  };
}

export default defineConfig({
  base: '/recallgraph/',
  plugins: [fromResults()],
  build: { target: 'es2020', cssCodeSplit: true, modulePreload: { polyfill: false } },
});
