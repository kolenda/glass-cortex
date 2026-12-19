import type { AttentionRowModel } from "./AttentionPresentation.tsx";
import {
  EMPTY_SIDE_FRAME,
  IDLE_STORE_STATE,
  type InspectionFrame,
  type InspectionStoreState,
  type Target,
} from "./inspectionTypes.ts";

const baseTarget: Target = {
  sourceEpoch: 1,
  cursorVersion: 1,
  inspectVersion: 1,
  mode: "generate",
  sides: "AB",
  k: 5,
  comparePositions: null,
  A: { source: null, status: "ready", reason: null, pinned: false, actualP: 4, endStep: null },
  B: { source: null, status: "ready", reason: null, pinned: false, actualP: 4, endStep: null },
  detailVersion: 0,
  detail: null,
};

function frame(overrides: Partial<InspectionFrame>): InspectionFrame {
  const base: InspectionFrame = {
    frameId: 1,
    target: baseTarget,
    A: { ...EMPTY_SIDE_FRAME, status: "ready" },
    B: { ...EMPTY_SIDE_FRAME, status: "ready" },
    deltaAvailable: true,
    detail: { status: "ready", reason: null, address: null, detailVersion: 0, traceA: null, traceB: null },
    lag: { delayed: false, displayedK: 5, requestedK: 5, label: null },
  };
  return { ...base, ...overrides };
}

export type PresentationFixtureId =
  | "ready-ab"
  | "held-lag"
  | "missing-bos"
  | "a-no-b"
  | "error"
  | "attention-unequal"
  | "focus-layout";

export type PresentationFixture = {
  id: PresentationFixtureId;
  label: string;
  store: InspectionStoreState;
  encoding: "structure" | "activations" | "weights";
  dataSide: "A" | "B" | "diff";
  overlay: "none" | "temporal";
  attentionRows: AttentionRowModel[] | null;
  focusMode?: boolean;
};

export const PRESENTATION_FIXTURES: PresentationFixture[] = [
  {
    id: "ready-ab",
    label: "A+B ready",
    store: {
      requested: baseTarget,
      displayed: frame({}),
      pending: false,
      error: null,
      computeBlocked: false,
    },
    encoding: "activations",
    dataSide: "diff",
    overlay: "none",
    attentionRows: sampleRows(),
  },
  {
    id: "held-lag",
    label: "Held + lag",
    store: {
      requested: { ...baseTarget, k: 8 },
      displayed: frame({
        lag: { delayed: true, displayedK: 5, requestedK: 8, label: "Widok k=5 · oczekiwanie na k=8" },
        A: { ...EMPTY_SIDE_FRAME, status: "held" },
        B: { ...EMPTY_SIDE_FRAME, status: "held" },
        detail: {
          status: "held",
          reason: null,
          address: null,
          detailVersion: 0,
          traceA: null,
          traceB: null,
        },
      }),
      pending: true,
      error: null,
      computeBlocked: true,
    },
    encoding: "activations",
    dataSide: "A",
    overlay: "none",
    attentionRows: null,
  },
  {
    id: "missing-bos",
    label: "Before BOS",
    store: {
      requested: {
        ...baseTarget,
        k: 0,
        A: { ...baseTarget.A, status: "missing", reason: "before BOS" },
      },
      displayed: frame({
        A: { ...EMPTY_SIDE_FRAME, status: "missing", reason: "before BOS" },
        deltaAvailable: false,
      }),
      pending: false,
      error: null,
      computeBlocked: true,
    },
    encoding: "structure",
    dataSide: "A",
    overlay: "none",
    attentionRows: null,
  },
  {
    id: "a-no-b",
    label: "A without B",
    store: {
      requested: { ...baseTarget, sides: "A", B: { ...baseTarget.B, status: "absent" } },
      displayed: frame({
        target: { ...baseTarget, sides: "A", B: { ...baseTarget.B, status: "absent" } },
        B: { ...EMPTY_SIDE_FRAME, status: "absent" },
        deltaAvailable: false,
      }),
      pending: false,
      error: null,
      computeBlocked: false,
    },
    encoding: "activations",
    dataSide: "A",
    overlay: "none",
    attentionRows: sampleRows({ bMissing: true }),
  },
  {
    id: "error",
    label: "Resolve error",
    store: {
      requested: baseTarget,
      displayed: frame({
        A: { ...EMPTY_SIDE_FRAME, status: "unavailable", reason: "resolve failed" },
        B: { ...EMPTY_SIDE_FRAME, status: "unavailable", reason: "resolve failed" },
        deltaAvailable: false,
      }),
      pending: false,
      error: "resolve failed",
      computeBlocked: true,
    },
    encoding: "structure",
    dataSide: "A",
    overlay: "none",
    attentionRows: null,
  },
  {
    id: "attention-unequal",
    label: "Unequal prefix",
    store: IDLE_STORE_STATE,
    encoding: "activations",
    dataSide: "diff",
    overlay: "none",
    attentionRows: [
      { t: 0, probA: 0.41, probB: 0.39, deltaPp: -2 },
      { t: 1, probA: 0.22, probB: 0.24, deltaPp: 2 },
      { t: 2, probA: 0.11, probB: null, deltaPp: null },
      { t: 3, probA: 0.08, probB: 0.07, deltaPp: -1 },
    ],
  },
  {
    id: "focus-layout",
    label: "Focus shell",
    store: {
      requested: baseTarget,
      displayed: frame({}),
      pending: false,
      error: null,
      computeBlocked: false,
    },
    encoding: "weights",
    dataSide: "B",
    overlay: "none",
    attentionRows: sampleRows(),
    focusMode: true,
  },
];

export function fixtureById(id: PresentationFixtureId): PresentationFixture {
  const f = PRESENTATION_FIXTURES.find((x) => x.id === id);
  if (!f) throw new Error(`unknown fixture ${id}`);
  return f;
}

function sampleRows(opts?: { bMissing?: boolean }): AttentionRowModel[] {
  return [
    { t: 0, probA: 0.512, probB: opts?.bMissing ? null : 0.498, deltaPp: opts?.bMissing ? null : -1.4 },
    { t: 1, probA: 0.184, probB: opts?.bMissing ? null : 0.201, deltaPp: opts?.bMissing ? null : 1.7 },
    { t: 2, probA: 0.092, probB: opts?.bMissing ? null : 0.088, deltaPp: opts?.bMissing ? null : -0.4 },
  ];
}