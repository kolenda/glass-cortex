# GlassCortex

**An interactive 3D explorer for understanding how a real transformer language model works from the inside.**

Run inference directly in your browser, compare prompts, follow the flow of information through transformer layers, and inspect the computations behind a prediction. GlassCortex connects actual model weights, activations, attention values and logits to interactive 3D scenes. You can move from a model overview to an individual matrix cell and inspect the numerical values that drive the visualization.

[**▶ Try the live demo**](https://kolenda.github.io/glass-cortex/) · No installation or API key required

![Fibers view with five transformer layers, residual activations and sensitivity connections](docs/images/fibers.png)

*Fibers connects selected residual components across layers using sensitivity computed on demand.*

## Key Features

- **Text and vocabulary:** trace Unicode, UTF-8 bytes, token IDs and embedding lookup, and explore the entire vocabulary in 3D.
- **Transformer internals:** inspect layers, attention heads, feed-forward operations, activations, weights and individual contributions.
- **Output computation:** follow final RMS normalization, vocabulary projection, logits, softmax and candidate ranking.
- **Compare and Generate:** examine A, B and Δ (B − A), or generate continuations and explore the generation timeline.
- **Semantic zoom:** navigate between model overview, layers, operations, matrices and detailed values, including spatial input and output previews.
- **Local inference:** execute a real FP32 transformer using WebAssembly, with no inference backend required.

## From Text to Prediction

### Text 3D

Follow the submitted text through graphemes, Unicode code points, UTF-8 bytes, token pieces, token IDs and embedding references. Click a character or byte to highlight its path through the input representations, including multi-byte characters. The session supplies the actual token IDs, while the text-to-token mapping is a verified reconstruction. Internal tokenizer merge events are not captured.

![Text 3D mapping a prompt through Unicode, UTF-8 and token IDs](docs/images/text-3d.png)

*The final `s` in `The dog runs` maps to Unicode U+0073, byte 73 (hex) and token ID 419.*

### Vocabulary 3D

Explore all 512 vocabulary entries on a consistent grid. Search by ID, text or hexadecimal value, distinguish special tokens, byte fallback entries and normal pieces, and see which tokens belong to prompt A, B or both. Select an entry to inspect its representation or navigate to its embedding.

![Vocabulary 3D showing the 512-token grid and prompt membership](docs/images/vocabulary-3d.png)

### Embedding Lookup 3D

Follow a token ID to its learned 64-dimensional embedding. Lookup selects one row of the shared weight matrix. Inspect individual dimensions and compare the selected row to the captured input of layer L0 when that position is available.

![Embedding lookup tracing a selected token through shared weights into the L0 input](docs/images/embedding-lookup.png)

*Token 419 selects row 419 of the 512 × 64 embedding matrix, which supplies the 64-component input vector.*

### Transformer Explorer and Semantic Zoom

Start with the model overview, zoom into a transformer block and explore its operations, including RMSNorm, query/key/value projections, rotary position encoding, attention, the output projection, residual connections and feed-forward operations. Move into matrices and individual values using semantic zoom or explicit navigation controls. The tree and Inspector provide direct access to the selected computation, and navigation history restores previous views.

![Transformer Explorer showing a selected weight in the Wo matrix](docs/images/explorer.png)

*The attention output projection **Wo** is a 64 × 64 matrix. Select a cell to inspect its learned weight, corresponding input, output and contribution values.*

### Attention, Fibers and Sensitivity

Choose a layer, attention head and query token to inspect the normalized attention weights over previous tokens and the current token. The Attention panel lets you compare the distributions for A and B at their selected positions. In Fibers, explore residual activations across the five transformer layers and compute sensitivity on demand to examine how changes to one activation affect another.

![Attention panel comparing probabilities from prompts A and B](docs/images/attention.png)

*The attention panel shows per-token probabilities and their differences in percentage points for a selected head.*

### Final RMSNorm

Inspect the final residual stream, the shared inverse RMS factor and learned scale vector. Explore how the normalized components are reconstructed mathematically and compared with captured model values.

![Final RMSNorm showing the residual vector, inverse RMS factor and learned scale](docs/images/final-rmsnorm.png)

### Vocabulary Projection

Trace the projection from the normalized 64-dimensional vector to a vocabulary logit. Stories260K uses shared embedding and classifier weights. Select a token row to inspect the 64 signed products that contribute to its logit and their running sums.

![Vocabulary projection showing shared weights, component products and a selected logit](docs/images/vocabulary-projection.png)

*Candidate ID 269 (` and`) receives a logit of approximately 13.10 for the illustrated position in prompt A.*

### Logits, Softmax, Prediction and Token Ranking

Explore all 512 logits in a 3D distribution. Switch to Softmax to examine the corresponding model probabilities, or Prediction to highlight the highest-scoring candidate and ranked alternatives. The ranking panel shows candidate IDs, scores and probabilities, while distribution controls support comparisons and visual scaling without changing the underlying values.

![Logits distribution and ranked candidates](docs/images/logits.png)

## Compare & Generate

**Compare** runs two prompts through the same model. Select positions independently and switch between A, B and Δ (B − A) to explore how activations, attention and output distributions differ. Different prompts may tokenize differently, so token positions should be compared deliberately. Text 3D compares reconstructed representations and token membership instead of performing arithmetic on token IDs.

**Generate** extends one or both prompts using the model. Adjust sampling parameters, play, pause or step through generation, and seek to positions along the timeline to inspect earlier model states. The Prediction view highlights the argmax candidate and identifies a generated token when its committed successor is available in the generation history.

![Generation timeline with Prediction 3D and top-five token ranking](docs/images/prediction-generate.png)

*Inspect the model's next-token ranking at a timeline position, alongside the actual generated token.*

## Getting Started

1. Open the [live demo](https://kolenda.github.io/glass-cortex/) or run the app locally. Compare starts with `The dog runs` as A and `The cat runs` as B. Press **Run** after changing the prompts.
2. Select token positions and switch between **A**, **B** and **Δ**.
3. Open **Explorer**, then **Text 3D** or **Embedding**. Inspect the input or navigate into a transformer layer, operation and matrix.
4. Open **Output 3D** to follow final normalization, projection and the output distribution. Use the navigation controls to return to the previous view.
5. In **Fibers**, choose **Compute sensitivity** to examine connections for the selected positions. Try **Generate** to extend the prompts and explore the timeline.

## Understanding the Data

| Data source | What GlassCortex displays |
| --- | --- |
| Model parameters and execution | Learned weights from the model, token IDs produced by the tokenizer, activations, attention and logits from inference and inspection captures. Some positions require a capture or replay. |
| Mathematical reconstructions | Unicode and UTF-8 representations derived from submitted text, token boundaries verified against session IDs, embedding row lookup, and reconstruction of normalization and projection intermediates from model data. |
| Auxiliary calculations | Softmax probabilities, token ranking, differences, sensitivity computed on demand and descriptive summaries. |

Weights are learned model parameters. Attention values are normalized weights for a particular layer, head and query position. Sensitivity measures the local response of activations to changes in other activations. These views describe specific computations or measurements; they do not establish a complete explanation or proof of causation. Reconstructed intermediates may be compared with captured values, and missing values are indicated as unavailable. Numerical results are subject to floating-point precision.

## Model Architecture

GlassCortex uses the FP32 Stories260K model and its tokenizer.

| Property | Value |
| --- | --- |
| Transformer layers | 5 |
| Residual dimension | 64 |
| Query heads per layer | 8 |
| Key/value heads per layer | 4 |
| Vocabulary size | 512 |
| Context length | 512 positions |
| Numeric format | FP32 |

A Web Worker loads the model, tokenizer and WebAssembly inference engine, executes the prompts and provides inspection data to the interface. See [architecture](docs/architecture.md) for runtime and interpretation details.

## Technology Stack

- **Frontend:** React, TypeScript, Three.js and React Three Fiber.
- **Inference:** C/C++ engine adapted from llama2.c, compiled to WebAssembly using Emscripten.
- **Runtime:** Web Worker for inference and inspection, WebGL for 3D rendering.
- **Build and delivery:** Vite and GitHub Pages.

## Local Development & Testing

Requirements: Python 3.10+, Node.js 24, CMake 3.20+, Ninja and Emscripten (CI uses 4.0.10). On Windows PowerShell, from the repository root with Emscripten installed:

```powershell
py -3 tools/model.py --fetch
.\tools\build_wasm.ps1
cd web
npm ci
npm run dev
```

Open the local URL printed by Vite in your browser. The model and tokenizer are downloaded separately and validated against pinned hashes; the build script places the runtime in `public/wasm/`. On Linux, use the WASM build commands in the [Pages workflow](.github/workflows/pages.yml), then fetch the model and run the npm commands above.

For a production build, run `npm run build` in `web/`, followed by `npm run preview`. To reproduce the GitHub Pages base path, use `npm run build -- --base=/glass-cortex/`, then `npm run preview -- --base=/glass-cortex/`.

### Testing

Run `npm run typecheck` and `npm run test:unit` in `web/` for the web checks. For native checks with a C/C++20 toolchain:

```sh
python3 tools/model.py --fetch
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Requirements & Limitations

A modern browser with **WebGL** and **WebAssembly** enabled is required. Graphics support and performance depend on the browser, device and driver. Software rendering can be slow: the recorded SwiftShader Text 3D p95 exceeded the 33.3 ms target. Physical pinch gestures and the full combinatorial interaction matrix have not been verified.

Stories260K is a small model trained on English stories, not a general-purpose language model. Sensitivity computation can take time. Token mapping can be unavailable when its reconstruction cannot be verified; internal tokenizer merge steps are not displayed.

## Credits & License

The inference engine incorporates [karpathy/llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb); the model and tokenizer come from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K). GlassCortex is released under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for component and distribution licenses.
