// Modified from vieneu-tts-web 0.5.0 (see NOTICE).
// `npm run demo`: the demo page. `npm run demo:build`: the same as static files in demo/dist, for
// any host and path. Both take the model from ../models (scripts/build-model-pack.py).
import { defineConfig } from 'vite';

const root = decodeURIComponent(new URL('.', import.meta.url).pathname);

export default defineConfig({
  root,
  base: './',
  worker: { format: 'es' },
  build: { outDir: 'dist', emptyOutDir: true },
});
