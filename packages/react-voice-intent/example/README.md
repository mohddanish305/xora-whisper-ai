# Example — Vite React demo

Mic button, type box, document OCR ("Document padho"), image describe
("Yeh kya hai?"), male/female voice toggle, history with intent tags.

## Run

```bash
# 1. Copy the ONNX model into the PARENT package first:
#    cp <Drive>/intent_model_int8.onnx ../public/models/
#    (see ../public/models/README.md)
# 2. Then:
npm install
npm run dev
```

The demo serves `../public/models/` — Vite serves the parent package's
`public/` folder only if you copy the example into the package root or
symlink it. Simplest: copy `example/` next to `public/` in a real app,
or copy the `public/models/` files into the example's own `public/`.

## Bundle size note

`npm run build` succeeds, but the bundle includes the ONNX Runtime Web
WASM file (~29.5 MB) and a ~1.4 MB JS chunk (375 KB gzip). That is
expected: the Tiny Intent model runs fully in the browser. For
production, code-split the voice feature with dynamic `import()` so the
WASM only loads when the user opens the voice screen.
