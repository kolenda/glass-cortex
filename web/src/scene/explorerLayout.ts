/** LOD anchor positions along +X (parallel YZ panels baseline). */
export type ExplorerLod = 0 | 1 | 2;

export type ExplorerAnchor = {
  id: string;
  label: string;
  x: number;
  layer?: number;
  minLod: ExplorerLod;
};

const SPACING = 3.2;

export function explorerAnchors(spacingX = SPACING): ExplorerAnchor[] {
  const anchors: ExplorerAnchor[] = [
    { id: "input", label: "Input", x: -2.2 * spacingX, minLod: 0 },
    { id: "embed", label: "Embedding", x: -1.4 * spacingX, minLod: 1 },
  ];
  for (let L = 0; L < 5; L++) {
    anchors.push({
      id: `block/${L}`,
      label: `L${L}`,
      x: (L - 2) * spacingX,
      layer: L,
      minLod: 0,
    });
  }
  anchors.push({ id: "output", label: "Output", x: 2.2 * spacingX, minLod: 0 });
  return anchors;
}

export function anchorsForLod(lod: ExplorerLod, expandedLayer: number | null, spacingX?: number) {
  const all = explorerAnchors(spacingX);
  const base = all.filter((a) => {
    if (lod === 0) return a.minLod === 0;
    if (lod === 1) return a.minLod <= 1 && (a.layer === undefined || expandedLayer === null || a.layer === expandedLayer);
    if (a.layer === undefined) return lod >= 1;
    return expandedLayer !== null && a.layer === expandedLayer;
  });
  if (lod !== 2 || expandedLayer === null) return base;
  const bx = (expandedLayer - 2) * (spacingX ?? SPACING);
  const innerSpacing = (spacingX ?? SPACING) * 0.22;
  const stages = [
    "in",
    "attn",
    "QKV",
    "scores",
    "heads",
    "Wo",
    "res1",
    "FFN",
    "gate/up",
    "SwiGLU",
    "down",
    "out",
  ];
  const inner: ExplorerAnchor[] = stages.map((label, i) => ({
    id: `block/${expandedLayer}/${label}`,
    label,
    x: bx + (i - stages.length / 2) * innerSpacing,
    layer: expandedLayer,
    minLod: 2,
  }));
  return [...base, ...inner];
}