# GlassCortex

GlassCortex is a browser-based 3D inspector for comparing transformer runs using Stories260K. See [architecture](docs/architecture.md) for the model, runtime and interpretation limits.

## Run locally

Requirements: Python 3.10+, Node.js 24, CMake 3.20+, Ninja and Emscripten (the CI build uses 4.0.10). From the repository root on Windows PowerShell, with Emscripten installed:

```powershell
py -3 tools/model.py --fetch
.\tools\build_wasm.ps1
cd web
npm ci
npm run dev
```

Open <http://127.0.0.1:5173/>. The model and tokenizer are downloaded separately and validated against pinned hashes. The WASM build script writes the runtime to `public/wasm/`.

For a production build, run `npm run build` in `web/`; `npm run preview` serves it locally. On Linux, build WASM with the commands in [the Pages workflow](.github/workflows/pages.yml), then run `python3 tools/model.py --fetch` and the npm commands above.

## Tests

Run `npm run test:unit` in `web/`. For native checks, use a C/C++20 toolchain:

```sh
python3 tools/model.py --fetch
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Attribution

- [karpathy/llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb): vendored code and its original [MIT license](third_party/llama2.c/LICENSE).
- [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K): Stories260K and tok512, pinned to a revision in `tools/model.py` and downloaded separately.
- Original GlassCortex code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for other components and browser distribution licenses.
