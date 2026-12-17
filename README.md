# GlassCortex

A browser-based 3D inspector for comparing two transformer runs. **GC.0** is the native reference and capture test kit. The interactive web app starts in GC.1.

See [the roadmap](docs/GlassCortex-plan.md) and [the first Codex task](CODEX_START.md) in Polish.

## Native checks

Use a C/C++20 toolchain, CMake 3.20+ and Python 3.10+. In a Windows Developer PowerShell, from this directory, run the following. Substitute python3 for py -3 on Linux.

~~~powershell
py -3 tools/model.py --fetch
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
~~~

Expect three tests. If only inspection appears, check CMake's Python detection. The fetch step downloads two pinned files once, verifies hashes and validates the legacy binary formats. A mismatched local file is left untouched. Without --fetch the script checks existing files offline. Keep the two binary files out of Git.

The reference executable processes two fixed English prompts and prints JSON. Run it from the project root after model validation. It uses the original C inference code, separate from the C++ inspection helper. The golden data represent the last prompt position and all eight final-layer attention heads. No sampling. The CLI is for these trusted fixtures only.

## GC.1 web app (Windows)

From the repository root, once per machine:

~~~powershell
py -3 tools/model.py --fetch
.\tools\build_wasm.ps1
cd web
npm install
~~~

`build_wasm.ps1` needs Emscripten (see script output if `emcc` is missing). It writes `public/wasm/glass-cortex.{js,wasm}`.

Development:

~~~powershell
cd web
npm run dev
~~~

Open http://localhost:5173/ — compare prompts A/B, inspect tokens, top-5 next tokens, and layer-4 attention heads H0–H7 (H2 highlighted). Use **Run comparison**, **Swap**, and **Reset**.

Golden check (dev server must be running):

~~~powershell
cd web
npm run test:golden
~~~

## GC.2 3D panels and fibers

After `npm run dev`, use **Fibers** for finite-difference sensitivity ribbons between layer panels (L0–L4, 64 dims each), **Attention** for per-layer softmax rows, and **Δ** to compare A vs B. Orbit, zoom, pan; double-click a point to inspect incoming/outgoing links. Analysis runs in the Web Worker (~10–30 s per comparison on a laptop CPU).

Production static build (relative paths, suitable for a subdirectory):

~~~powershell
cd web
npm run build
npm run preview
~~~

## Working locally

Clone the empty GitHub repository named `glass-cortex` first. Extract the ZIP directly into that checkout. This README, CMakeLists.txt and CODEX_START.md belong at the repository root. Open the root in Codex and ask it to complete the task in CODEX_START.md. The task leaves commits local for review.

Use **GlassCortex** for the UI and CMake project, `glasscortex` for the C++ namespace, `glass-cortex` for the npm package and `glass-cortex.wasm` for the browser module.

## Attribution

- Upstream [karpathy/llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb), run.c, win.c and win.h copied with the original [MIT license](third_party/llama2.c/LICENSE). SHA-256 of the downloaded run.c is 9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd.
- [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K), Stories260K and tok512, pinned to 0bd21da7698eaf29a0d7de3992de8a46ef624add in tools/model.py. Downloaded separately.
- The upstream license covers the vendored code. Choose a license for the original project before any public release.
