# GlassCortex v0.2.1

This maintenance release improves inspection and presentation consistency.

- Keep displayed inspection data and the 3D scene synchronized during navigation and generation.
- Improve Differences filtering, relative ranking, pagination and navigation to contributing operators.
- Refine component and output inspection and preserve analysis state when navigating back.

Inference runs locally in the browser. See the [README](README.md) for setup.

## Known limitations

The Generate workflow still requires manual acceptance. Relative ranking has been compared with the worker's complete ranking, rather than an independent numerical oracle. The performance and interaction limitations documented for v0.2.0 remain unverified for this release.
