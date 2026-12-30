# GlassCortex v0.2.0

This release expands the browser-based transformer explorer with spatial input and output views.

- Trace submitted text through UTF-8 bytes and token IDs into embeddings in 3D.
- Explore the vocabulary, embedding lookup and output distribution, including final RMSNorm and vocabulary projection.
- Navigate between spatial Text, Embedding and Output previews and the Explorer, with integrated camera navigation.
- Compare prompts and inspect model computations, or generate tokens and explore the timeline.
- Updated 3D panel outlines and a new illustrated README with ten Full HD screenshots.

A browser with WebGL and WebAssembly enabled is required. Inference runs locally in the browser. See the [README](README.md) for setup and a first exploration.

## Known limitations

The full combinatorial interaction matrix, physical pinch gestures and GTX 960M performance have not been verified. Text p95 exceeded the 33.3 ms target on SwiftShader in the recorded run; software rendering performance remains an open issue.
