// Copies the MediaPipe WASM runtime into public/ so the app works offline at runtime.
import { cpSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const src = resolve(here, '..', 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const dest = resolve(here, '..', 'public', 'mediapipe', 'wasm');

if (!existsSync(src)) {
  console.warn('[copy-wasm] @mediapipe/tasks-vision/wasm not found yet; skipping.');
  process.exit(0);
}
mkdirSync(dest, { recursive: true });
cpSync(src, dest, { recursive: true, force: true });
console.log(`[copy-wasm] copied ${readdirSync(dest).length} files to public/mediapipe/wasm`);
