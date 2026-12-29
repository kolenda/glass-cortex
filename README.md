# GlassCortex

An interactive 3D explorer for understanding how a
transformer language model works from the inside.

Run a real language model directly in your browser,
compare prompts and explore the computations behind
each prediction.

[**▶ Try the live demo**](https://kolenda.github.io/glass-cortex/)

No installation or API key required.

![Fibers view showing activations and sensitivity connections](docs/images/fibers.png)

## Key features

- Explore transformer components and activations in an interactive 3D scene, from layers down to individual computations.
- Compare two prompts using side A, side B and Δ (B − A), or inspect positions along a generation timeline.
- Inspect attention by layer, head and token, and examine model weights, activations and contributions.
- Explore text, vocabulary, embeddings and output distribution in 3D, with spatial previews integrated into Explorer navigation. Trace text through UTF-8 bytes and token IDs, and follow an embedding row to layer L0.
- Inspect final RMSNorm and vocabulary projection, and generate tokens while exploring the generation timeline.
- Compute sensitivity on demand and display selected connections between layers in Fibers.
- Run inference locally in the browser with WebAssembly; no inference backend is required.

![Explorer view of the Wo weight matrix](docs/images/explorer.png)

The Explorer shows the attention output projection **Wo** as a 64 × 64 weight matrix. Select a cell to inspect its weight and the corresponding input, output and contribution values.

## Getting started

Open the live demo or follow the local setup below. The initial Compare uses `The dog runs` as A and `The cat runs` as B. Select a token and switch between A, B and Δ. Open Explorer and navigate into a layer or a spatial Text, Embedding or Output preview; use the navigation controls to return. Try Generate to extend a prompt and inspect its timeline. In Fibers, choose **Compute sensitivity** to show sensitivity connections for the selected positions.

## How it works

A Web Worker loads the model and the WebAssembly inference engine, runs the prompts and returns inspection data to the interface. The 3D views and Inspector display values from those computations. Token positions are selected independently for A and B; different prompts can tokenize differently.

Weights are learned model parameters. Attention values are normalized weights over tokens for a particular layer and head. Sensitivity measures how changes to one activation affect another; it is computed separately on demand. Attention and sensitivity are useful views of a computation, not complete explanations or proof of causation.

## Model and architecture

GlassCortex uses the FP32 Stories260K model and its 512-token tokenizer. It has five transformer layers, a 64-dimensional residual stream, eight query heads and four key/value heads per layer, and a 512-position context. See [architecture](docs/architecture.md) for the runtime and interpretation details.

## Technology stack

The interface uses React, TypeScript, Three.js and React Three Fiber, built with Vite. The C/C++ inference engine adapts llama2.c and is compiled with Emscripten to WebAssembly.

## Building and running locally

Requirements: Python 3.10+, Node.js 24, CMake 3.20+, Ninja and Emscripten (CI uses 4.0.10). From the repository root on Windows PowerShell, with Emscripten installed:

```powershell
py -3 tools/model.py --fetch
.\tools\build_wasm.ps1
cd web
npm ci
npm run dev
```

Open the local development URL printed by Vite. The model and tokenizer are downloaded separately and validated against pinned hashes. The build script puts the runtime in `public/wasm/`. On Linux, use the WASM build commands in the [Pages workflow](.github/workflows/pages.yml), then fetch the model and run the npm commands above.

For a production build, run `npm run build` in `web/`, followed by `npm run preview` to serve it locally. For the GitHub Pages base path, use `npm run build -- --base=/glass-cortex/`, then `npm run preview -- --base=/glass-cortex/` and open the printed URL.

## Testing

Run `npm run test:unit` and `npm run typecheck` in `web/`. For native checks with a C/C++20 toolchain:

```sh
python3 tools/model.py --fetch
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Limitations

Stories260K is a small model trained on English stories, not a general-purpose language model. Results depend on tokenization and selected positions, and numeric values are subject to floating-point precision. Computing sensitivity can take time. A modern browser with WebGL and WebAssembly enabled is required. Performance depends on the device and graphics driver; software rendering can be slow.

## Credits and License

The inference engine incorporates [karpathy/llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb); the model and tokenizer come from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K). GlassCortex is released under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for component and distribution licenses.
