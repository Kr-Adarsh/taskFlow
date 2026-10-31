# Browser speech detection assets

Self-hosted third-party assets, loaded only when dictation starts:

- `@ricky0123/vad-web` **0.0.31**: `dist/bundle.min.js` (renamed
  `vad.bundle.min.js`), `vad.worklet.bundle.min.js`, `silero_vad_v5.onnx` and
  the bundle's license notice.
- `onnxruntime-web` **1.22.0**: `dist/ort.wasm.min.js`,
  `ort-wasm-simd-threaded.mjs` and `ort-wasm-simd-threaded.wasm`.

The matching published packages are:

- https://registry.npmjs.org/@ricky0123/vad-web/-/vad-web-0.0.31.tgz
- https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.22.0.tgz

Copy only the files above from the packages' `package/dist/` directories when
reproducing this asset set. Upstream license texts are included for vad-web
(ISC), ONNX Runtime (MIT), and Silero VAD (MIT). `sha256.json` records the vendored
files' checksums. Do not edit minified files or mix runtime/wasm versions.

Assets total approximately 13 MiB. They are served under `/static/vendor/vad/`;
runtime capture uses no CDN, Node service, or frontend build step. ONNX Runtime
is configured for a single WebAssembly thread, so additional cross-origin
isolation headers are not required. The server-side VAD in Faster-Whisper remains
separate and unchanged.

Upstream integration documentation:
https://docs.vad.ricky0123.com/user-guide/browser/
