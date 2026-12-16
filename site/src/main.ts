import '@fontsource-variable/fraunces/wght.css';
import '@fontsource-variable/work-sans/wght.css';
import '@fontsource/ibm-plex-mono/latin-400.css';
import '@fontsource/ibm-plex-mono/latin-500.css';
import './styles.css';

// Interactives load only when their section comes into view.
const loaders: Record<string, () => Promise<{ mount: (el: HTMLElement) => Promise<void> }>> = {
  clock: () => import('./clock'),
  compare: () => import('./compare'),
};

function start(el: HTMLElement) {
  const key = el.dataset.lazy;
  if (!key || !loaders[key] || el.dataset.started) return;
  el.dataset.started = '1';
  loaders[key]()
    .then((m) => m.mount(el))
    .catch((err) => {
      el.innerHTML = `<p class="loading">This tool could not load (${String(err).slice(0, 120)}). The tables under Results carry the same numbers.</p>`;
    });
}

const lazy = Array.from(document.querySelectorAll<HTMLElement>('[data-lazy]'));
if ('IntersectionObserver' in window) {
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          io.unobserve(e.target);
          start(e.target as HTMLElement);
        }
      }
    },
    { rootMargin: '300px 0px' },
  );
  lazy.forEach((el) => io.observe(el));
} else {
  lazy.forEach(start);
}
