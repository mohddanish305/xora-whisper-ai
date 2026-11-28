import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react()],
  // onnxruntime-web needs cross-origin isolation for multi-threaded WASM.
  // Single-threaded WASM (the default here) works without these headers,
  // but keep them for best performance.
  server: {
    headers: {
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Opener-Policy': 'same-origin',
    },
  },
});
