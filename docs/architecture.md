# Architecture

GlassCortex is a browser-based inspector for comparing transformer runs. The React and TypeScript interface presents token-level results and a Three.js scene (via React Three Fiber). The scene supports navigation and selection of model components; inspectors show attention, activations, operations and differences. A generation timeline supports inspecting generated positions as well as input positions.

## Model and inference

The application uses the FP32 Stories260K model and its 512-token tokenizer, downloaded separately and checked against pinned SHA-256 hashes by `tools/model.py`. The model has five transformer layers, a 64-dimensional residual stream, eight query heads and four key/value heads per layer, and a 512-position context. It is a small model trained on English stories, not a general-purpose language model.

The inference engine in `engine/` adapts llama2.c and exposes computation and inspection interfaces through C and C++ bindings. Emscripten compiles it to a WebAssembly module and JavaScript loader. The original upstream reference and license are retained under `third_party/llama2.c/`; native reference and capture tests live in `tools/` and `tests/`.

A Web Worker loads the model and WebAssembly module and performs inference and inspection away from the UI thread. The UI communicates with the worker through typed messages. Inspection results are addressed by run and selection, with coordination and caching in the client. The application loads its model and runtime assets in the browser; it has no application backend for inference.

## Interpretation

Attention values are normalized weights for a particular query, head and layer. They are not confidence scores or complete explanations of a prediction. Differences between runs depend on the selected positions and tokenization; different inputs need not have matching token positions. Activation and sensitivity views describe specific computations or measurements and should not be treated as proof of causation without a separate intervention. Numeric results are subject to floating-point precision.
