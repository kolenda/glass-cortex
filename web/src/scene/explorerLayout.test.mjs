import test from "node:test";
import assert from "node:assert/strict";
import {
  buildExplorerLayout,
  shiftedPanelX,
  LOD0_CHAIN,
  SOLID_HALF,
} from "./explorerLayout3d.ts";
import { nextLodFromZoom, ZOOM_IN, ZOOM_OUT } from "./explorerZoom.ts";
import { weightFacts, termPathFacts } from "../inspection/selectionAddress.ts";
import { buildModelGraph } from "../inspection/modelGraph.ts";
import { panelOrigin } from "./layoutRuntime.ts";
import { getRenderSettings } from "../render/renderSettingsStore.ts";
import { presentationGrid } from "../inspection/tensorPresentation.ts";

test("LOD0 chain has ascending X and seven edges", () => {
  const graph = buildModelGraph();
  for (const spacing of [2.03, 1.7]) {
    getRenderSettings().panels.spacingX = spacing;
    const layout = buildExplorerLayout(graph, { lod: 0, expandedLayer: null });
    const xs = LOD0_CHAIN.map((id) => {
      const pick = layout.picks.find((p) => p.id === id);
      assert.ok(pick, id);
      return pick.world[0];
    });
    for (let i = 1; i < xs.length; i++) {
      assert.ok(xs[i] - xs[i - 1] > 1.2, `gap at spacing ${spacing}: ${xs[i - 1]} -> ${xs[i]}`);
    }
    assert.equal(layout.routes.length, LOD0_CHAIN.length - 1);
    assert.equal(layout.picks.length, LOD0_CHAIN.length);
  }
});

test("panel shift opens gap at expanded layer", () => {
  const sx = 2.03;
  const nav = { lod: 2, expandedLayer: 2 };
  const x1 = shiftedPanelX(1, sx, nav);
  const x2 = shiftedPanelX(2, sx, nav);
  const x3 = shiftedPanelX(3, sx, nav);
  assert.ok(x1 < panelOrigin(1).x);
  assert.ok(x3 > panelOrigin(3).x);
  assert.ok(x3 - x1 > panelOrigin(3).x - panelOrigin(1).x);
  assert.equal(x2, panelOrigin(2).x);
});

test("LOD2 layout exposes 18 stages for block L0", () => {
  const graph = buildModelGraph();
  getRenderSettings().panels.spacingX = 2.03;
  const layout = buildExplorerLayout(graph, { lod: 2, expandedLayer: 0 });
  const stages = layout.picks.filter((p) => /^block\/0\/\d+$/.test(p.id));
  assert.equal(stages.length, 18);
  const ys = stages.map((p) => p.world[1]);
  const uniqY = new Set(ys.map((y) => Math.round(y * 1000)));
  assert.ok(uniqY.size > 1, "stages spread in Y");
});

test("collapse restores base panel anchors (no X drift)", () => {
  const sx = 2.03;
  const collapsed = { lod: 1, expandedLayer: null };
  const baseline = shiftedPanelX(2, sx, collapsed);
  for (let i = 0; i < 20; i++) {
    const expanded = { lod: 2, expandedLayer: i % 5 };
    shiftedPanelX(0, sx, expanded);
    shiftedPanelX(4, sx, expanded);
    assert.ok(Math.abs(shiftedPanelX(2, sx, collapsed) - baseline) < 1e-5);
    if (expanded.expandedLayer === 2) {
      assert.ok(Math.abs(shiftedPanelX(2, sx, expanded) - baseline) < 1e-5);
    }
  }
});

test("LOD2 frames the expanded block, with Q/K/V above and FFN below", () => {
  const graph = buildModelGraph();
  getRenderSettings().panels.spacingX = 2.03;
  const nav = { lod: 2, expandedLayer: 0 };
  const layout = buildExplorerLayout(graph, nav);
  const y = (stage) => {
    const pick = layout.picks.find((p) => p.id === `block/0/${stage}`);
    assert.ok(pick, `stage ${stage}`);
    return pick.world[1];
  };
  const x = (stage) => layout.picks.find((p) => p.id === `block/0/${stage}`).world[0];
  assert.ok(y(2) > y(0) + 0.5, "Q above residual");
  assert.ok(y(3) > y(0) + 0.4, "K above residual");
  assert.ok(y(4) > y(2), "V above Q");
  assert.ok(y(13) < y(0) - 0.4, "gate below residual");
  assert.ok(y(14) < y(13), "up below gate");
  assert.ok(x(17) - x(0) > 5, "stages span the block");
  const spanX = layout.sceneBounds.max.x - layout.sceneBounds.min.x;
  const spanY = layout.sceneBounds.max.y - layout.sceneBounds.min.y;
  assert.ok(spanX > 5 && spanX < 14, `focus width ${spanX}`);
  assert.ok(spanY > 1.5, `focus height ${spanY}`);
  const cx = (layout.sceneBounds.min.x + layout.sceneBounds.max.x) / 2;
  assert.ok(Math.abs(cx - shiftedPanelX(0, 2.03, nav)) < 0.35);
  const l4 = buildExplorerLayout(graph, { lod: 2, expandedLayer: 4 });
  const cx4 = (l4.sceneBounds.min.x + l4.sceneBounds.max.x) / 2;
  assert.ok(Math.abs(cx4 - shiftedPanelX(4, 2.03, { lod: 2, expandedLayer: 4 })) < 0.35);
  assert.ok(SOLID_HALF.lod0[1] > 0.4);
  assert.ok(SOLID_HALF.lod2[1] > 0.12);
  assert.ok(layout.routes.some((r) => r.role === "branch"));
  assert.ok(layout.routes.some((r) => r.role === "residual"));
  assert.ok(layout.routes.some((r) => r.from.endsWith("/0")));
});

test("LOD3 camera bounds hug the matrix instead of the block", () => {
  const graph = buildModelGraph();
  getRenderSettings().panels.spacingX = 2.03;
  const block = buildExplorerLayout(graph, { lod: 2, expandedLayer: 2 });
  const matrix = buildExplorerLayout(graph, {
    lod: 2,
    expandedLayer: 2,
    detail: {
      mode: "matrix",
      ownerId: "block/2/10",
      rows: 64,
      cols: 64,
      matrixSource: "weight",
      tensor: { layer: 2, stage: 10 },
    },
  });
  const blockSpan = block.sceneBounds.max.x - block.sceneBounds.min.x;
  const detailSpan = matrix.sceneBounds.max.x - matrix.sceneBounds.min.x;
  const detailH = matrix.sceneBounds.max.y - matrix.sceneBounds.min.y;
  assert.ok(detailSpan < blockSpan * 0.55, `detail span ${detailSpan} vs block ${blockSpan}`);
  assert.ok(detailH > 4, `matrix height ${detailH}`);
  const gate = buildExplorerLayout(graph, {
    lod: 2,
    expandedLayer: 2,
    detail: {
      mode: "matrix",
      ownerId: "block/2/13",
      rows: 172,
      cols: 64,
      matrixSource: "weight",
      tensor: { layer: 2, stage: 13 },
    },
  });
  assert.ok(gate.sceneBounds.max.y - gate.sceneBounds.min.y > 4);
});

test("detail volume pushes context picks and edges outside the matrix", () => {
  const graph = buildModelGraph();
  getRenderSettings().panels.spacingX = 2.03;
  const layout = buildExplorerLayout(graph, {
    lod: 2,
    expandedLayer: 2,
    detail: {
      mode: "matrix",
      ownerId: "block/2/10",
      rows: 64,
      cols: 64,
      matrixSource: "weight",
      tensor: { layer: 2, stage: 10 },
    },
  });
  const box = layout.sceneBounds;
  const inside = (p) =>
    p[0] > box.min.x && p[0] < box.max.x && p[1] > box.min.y && p[1] < box.max.y && p[2] > box.min.z && p[2] < box.max.z;
  for (const pick of layout.picks) {
    assert.equal(inside(pick.world), false, pick.id);
  }
  for (const route of layout.routes) {
    for (let i = 0; i < route.points.length - 1; i++) {
      const a = route.points[i];
      const b = route.points[i + 1];
      for (let s = 0; s <= 6; s++) {
        const t = s / 6;
        const p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
        assert.equal(inside(p), false, `${route.from}->${route.to}`);
      }
    }
  }
});

test("weight pick keeps matrix flat distinct from the activation index", () => {
  const facts = weightFacts({
    rows: 64,
    cols: 64,
    flat: 28 * 64 + 3,
    weight: 0.25,
    xA: 2,
    xB: -1,
    yA: 0.5,
    yB: -0.25,
  });
  assert.equal(facts.error, undefined);
  assert.equal(facts.row, 28);
  assert.equal(facts.col, 3);
  assert.equal(facts.inputIndex, 3);
  assert.equal(facts.outputIndex, 28);
  assert.equal(facts.contributionIndex, 3);
  assert.equal(facts.contribA, 0.5);
  assert.equal(facts.contribB, -0.25);
  assert.equal(facts.contribDelta, -0.75);
  const missing = weightFacts({ rows: 64, cols: 64, flat: 1795, weight: 1, xA: 1, xB: null, yA: 1, yB: 1 });
  assert.equal(missing.error, "xB missing");
  const path = termPathFacts({
    inputIndex: 3,
    outputIndex: 28,
    xA: 2,
    xB: -1,
    weight: 0.25,
    product: 0.5,
    runningSum: 1.25,
    outputA: 0.4,
    outputB: -0.2,
  });
  assert.equal(path.outputIndex, 28);
  assert.equal(path.productDelta, -0.75);
});

test("semantic zoom ignores a fitted view and uses hysteresis", () => {
  assert.equal(nextLodFromZoom(0, 1, null), 0);
  assert.equal(nextLodFromZoom(1, 1, null), 1);
  assert.equal(nextLodFromZoom(2, 1, 0), 2);
  assert.equal(nextLodFromZoom(0, ZOOM_IN - 0.04, null), 0);
  assert.equal(nextLodFromZoom(0, ZOOM_IN, null), 1);
  assert.equal(nextLodFromZoom(1, ZOOM_OUT, null), 0);
  assert.equal(nextLodFromZoom(1, ZOOM_OUT, 2), 1);
  assert.equal(nextLodFromZoom(1, ZOOM_IN, 2), 2);
  assert.equal(nextLodFromZoom(2, ZOOM_OUT, 2), 1);
  assert.equal(nextLodFromZoom(1, ZOOM_IN, null), 1);
});

test("presentation grids for capture vectors", () => {
  assert.deepEqual(presentationGrid(1, 64, 64), { rows: 8, cols: 8 });
  assert.deepEqual(presentationGrid(1, 172, 172), { rows: 11, cols: 16 });
  assert.deepEqual(presentationGrid(1, 512, 512), { rows: 32, cols: 16 });
});

test("detail matrix frames the matrix and hides the owner pick", () => {
  const graph = buildModelGraph();
  const base = buildExplorerLayout(graph, { lod: 2, expandedLayer: 2 });
  const withDetail = buildExplorerLayout(graph, {
    lod: 2,
    expandedLayer: 2,
    detail: { mode: "matrix", ownerId: "block/2/10", rows: 64, cols: 64 },
  });
  assert.ok(withDetail.detailAnchor);
  const baseSpan = base.sceneBounds.max.x - base.sceneBounds.min.x;
  const detailSpan = withDetail.sceneBounds.max.x - withDetail.sceneBounds.min.x;
  assert.ok(detailSpan < baseSpan * 0.55);
  assert.ok(!withDetail.picks.some((p) => p.id === "block/2/10"));
});
test("LOD3/4 keep each side of the expanded operation rigid and inside adjacent panels", () => {
  const graph = buildModelGraph();
  const nav = { lod: 2, expandedLayer: 2 };
  const base = buildExplorerLayout(graph, nav);
  const original = new Map(base.picks.map(p => [p.id, p.world]));
  for (const [ownerId, [cx]] of original) {
    for (const mode of ["matrix", "operation"]) {
      const layout = buildExplorerLayout(graph, { ...nav, detail: { ownerId, mode, rows: 8, cols: 7 } });
      const panel = i => panelOrigin(i).x + layout.panelOffsets[i];
      assert.ok(Math.abs(layout.panelOffsets[0] - layout.panelOffsets[1]) < 1e-8);
      assert.ok(Math.abs(layout.panelOffsets[4] - layout.panelOffsets[3]) < 1e-8);
      const shifts = new Map();
      for (const { id, world: [x, y, z] } of layout.picks) {
        const [x0, y0, z0] = original.get(id);
        const left = x0 <= cx;
        assert.equal(x < cx, left);
        assert.deepEqual([y, z], [y0, z0]);
        assert.ok(panel(1) < x - SOLID_HALF.lod2[0] && x + SOLID_HALF.lod2[0] < panel(3), id);
        if (!shifts.has(left)) shifts.set(left, x - x0);
        assert.ok(Math.abs(x - x0 - shifts.get(left)) < 1e-8);
      }
      if (mode === "matrix") {
        const { min, max } = layout.sceneBounds;
        assert.ok(Math.abs((max.x - min.x) / (max.y - min.y) - 7 / 8) < 1e-8);
      }
    }
  }
});
