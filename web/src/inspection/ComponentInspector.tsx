import { useMemo, useState } from "react";
import { buildModelGraph, graphNeighbors, nodeById } from "./modelGraph";
import { STAGE_LABELS } from "./stages";
import { stats1d } from "./tensorStats";
import type { PositionSnapshot } from "./types";
import { TensorHeatmap } from "./TensorHeatmap";
import { presentationGrid } from "./tensorPresentation";
import { AttentionRows } from "./AttentionRows";
import { OperationInspector } from "./OperationInspector";
import type { OperationTrace } from "./operationTrace";
import { activationSlice } from "./tensorResolver";
import { LINEAR_INPUT_STAGE, termPathFacts, weightFacts } from "./selectionAddress";

type Props = {
  nodeId: string | null;
  nodeLabel: string;
  layer?: number;
  stage?: number;
  head?: number;
  side: "A" | "B";
  dataSide: "A" | "B" | "diff";
  position: number;
  positionOther: number;
  snap: PositionSnapshot | null;
  snapOther: PositionSnapshot | null;
  onNavigateNode?: (nodeId: string) => void;
  onPickToken?: (side: "A" | "B", index: number) => void;
  onHeadChange?: (h: number) => void;
  onExplainIndex?: (outputIndex: number, inputIndex?: number) => void;
  onOpenMatrix?: () => void;
  matrixPickedFlat?: number | null;
  matrixShape?: { rows: number; cols: number } | null;
  matrixValues?: Float32Array | null;
  operationTrace?: OperationTrace | null;
  operationLoading?: boolean;
  operationError?: string | null;
  onTraceTermIndex?: (i: number) => void;
  traceTermIndex?: number;
};

function viewForStage(
  snap: PositionSnapshot,
  layer: number,
  stage: number,
  head: number,
  w: number,
): { values: Float32Array; rows: number; cols: number } | null {
  const d = snap.descriptors.find((x) => x.stage === stage && x.layer === layer);
  if (!d) return null;
  if (stage === 8 || stage === 7) {
    const cols = w;
    const rows = head >= 0 ? 1 : d.rows;
    const n = head >= 0 ? w : d.rows * w;
    const values =
      head >= 0
        ? snap.values.subarray(d.offsetFloats + head * w, d.offsetFloats + head * w + w)
        : snap.values.subarray(d.offsetFloats, d.offsetFloats + n);
    return { values, rows, cols };
  }
  const n = d.rows * d.cols;
  return { values: snap.values.subarray(d.offsetFloats, d.offsetFloats + n), rows: d.rows, cols: d.cols };
}

export function ComponentInspector({
  nodeId,
  nodeLabel,
  layer,
  stage,
  head = -1,
  side,
  dataSide,
  position,
  positionOther,
  snap,
  snapOther,
  onNavigateNode,
  onPickToken,
  onHeadChange,
  onExplainIndex,
  onOpenMatrix,
  matrixPickedFlat,
  matrixShape,
  matrixValues,
  operationTrace,
  operationLoading,
  operationError,
  onTraceTermIndex,
  traceTermIndex,
}: Props) {
  const [pickedIndex, setPickedIndex] = useState<number | null>(null);
  const vectorPick = pickedIndex;
  const graph = useMemo(() => buildModelGraph(), []);
  const neighbors = nodeId ? graphNeighbors(graph, nodeId) : { inputs: [], outputs: [] };
  const w = position + 1;

  const viewA =
    snap && stage !== undefined && layer !== undefined
      ? viewForStage(snap, layer, stage, head, w)
      : snap && stage === 19
        ? (() => {
            const d = snap.descriptors.find((x) => x.stage === 19);
            return d
              ? { values: snap.values.subarray(d.offsetFloats, d.offsetFloats + d.rows), rows: d.rows, cols: 1 }
              : null;
          })()
        : null;

  const viewB =
    snapOther && stage !== undefined && layer !== undefined
      ? viewForStage(snapOther, layer, stage, head, positionOther + 1)
      : snapOther && stage === 19
        ? (() => {
            const d = snapOther.descriptors.find((x) => x.stage === 19);
            return d
              ? {
                  values: snapOther.values.subarray(d.offsetFloats, d.offsetFloats + d.rows),
                  rows: d.rows,
                  cols: 1,
                }
              : null;
          })()
        : null;

  const displayView =
    dataSide === "B" && viewB
      ? viewB
      : dataSide === "diff" && viewA && viewB && viewB.values.length === viewA.values.length
        ? {
            values: (() => {
              const d = new Float32Array(viewA.values.length);
              for (let i = 0; i < d.length; i++) d[i] = viewB.values[i] - viewA.values[i];
              return d;
            })(),
            rows: viewA.rows,
            cols: viewA.cols,
          }
        : viewA;

  const heatPres = viewA ? presentationGrid(viewA.rows, viewA.cols, viewA.values.length) : null;
  const st = displayView ? stats1d(displayView.values) : null;
  const stageName = stage !== undefined ? STAGE_LABELS[stage] : undefined;
  const showAttn = stage === 8 && layer !== undefined && onPickToken;

  return (
    <div className="gc-component-inspector">
      <h3 className="gc-subhead">{nodeLabel}</h3>
      <p className="gc-inspector-meta">
        Side {side} · position {position}
        {layer !== undefined ? ` · L${layer}` : ""}
        {stageName ? ` · ${stageName}` : ""}
        {head >= 0 ? ` · H${head}` : ""}
        {viewA ? ` · shape ${viewA.rows}×${viewA.cols}` : ""}
      </p>
      {!snap ? <p className="gc-inspector-meta">Run comparison to load capture.</p> : null}

      {neighbors.inputs.length > 0 ? (
        <div className="gc-io-links">
          <span className="gc-io-label">Inputs</span>
          {neighbors.inputs.map((e) => {
            const from = nodeById(graph, e.from);
            return (
              <button key={e.id} type="button" onClick={() => onNavigateNode?.(e.from)}>
                {from?.label ?? e.from}
              </button>
            );
          })}
        </div>
      ) : null}
      {neighbors.outputs.length > 0 ? (
        <div className="gc-io-links">
          <span className="gc-io-label">Outputs</span>
          {neighbors.outputs.map((e) => {
            const to = nodeById(graph, e.to);
            return (
              <button key={e.id} type="button" onClick={() => onNavigateNode?.(e.to)}>
                {to?.label ?? e.to}
              </button>
            );
          })}
        </div>
      ) : null}

      {showAttn && onPickToken ? (
        <div className="gc-head-pick">
          <label>
            Head
            <select value={head} onChange={(e) => onHeadChange?.(Number(e.target.value))}>
              {Array.from({ length: 8 }, (_, h) => (
                <option key={h} value={h}>
                  H{h}
                </option>
              ))}
            </select>
          </label>
          <AttentionRows
            snapA={snap}
            snapB={snapOther}
            positionA={position}
            positionB={positionOther}
            layer={layer!}
            head={head >= 0 ? head : 0}
            onPickToken={onPickToken}
          />
        </div>
      ) : null}

      {st ? (
        <ul className="gc-inspector-stats">
          <li>min {st.min.toFixed(4)}</li>
          <li>max {st.max.toFixed(4)}</li>
          <li>mean {st.mean.toFixed(4)}</li>
          <li>RMS {st.rms.toFixed(4)}</li>
        </ul>
      ) : null}

      {viewA && heatPres && viewA.values.length > 1 ? (
        <>
          {onOpenMatrix ? (
            <button type="button" className="linkish" data-testid="open-matrix-lod3" onClick={onOpenMatrix}>
              Open matrix (LOD3)
            </button>
          ) : null}
          <TensorHeatmap
            values={viewA.values}
            valuesB={viewB?.values ?? null}
            mode={dataSide === "B" ? "B" : dataSide === "diff" ? "diff" : "A"}
            rows={heatPres.rows}
            cols={heatPres.cols}
            pickedIndex={vectorPick}
            onPickIndex={setPickedIndex}
          />
        </>
      ) : null}

      {vectorPick != null && viewA && matrixPickedFlat == null ? (
        <p className="gc-inspector-meta">
          [{vectorPick}] A={formatNum(viewA.values[vectorPick])}
          {viewB ? ` · B=${formatNum(viewB.values[vectorPick])} · Δ=${formatNum(viewB.values[vectorPick] - viewA.values[vectorPick])}` : ""}
          {layer !== undefined && stage !== undefined && onExplainIndex ? (
            <>
              {" "}
              <button type="button" className="linkish" data-testid="explain-value" onClick={() => onExplainIndex(vectorPick)}>
                Explain value
              </button>
            </>
          ) : null}
        </p>
      ) : null}
      {matrixPickedFlat != null && matrixShape && layer !== undefined && stage !== undefined ? (
        <MatrixPickReadout
          flat={matrixPickedFlat}
          rows={matrixShape.rows}
          cols={matrixShape.cols}
          weight={matrixValues?.[matrixPickedFlat]}
          snap={snap}
          snapOther={snapOther}
          layer={layer}
          stage={stage}
          onExplainIndex={onExplainIndex}
        />
      ) : null}

      {operationTrace && traceTermIndex != null && layer !== undefined && stage !== undefined ? (
        <TermPathReadout
          trace={operationTrace}
          termIndex={traceTermIndex}
          snap={snap}
          snapOther={snapOther}
          layer={layer}
          stage={stage}
        />
      ) : null}
      {(operationTrace || operationLoading || operationError) && (
        <OperationInspector
          trace={operationTrace ?? null}
          loading={operationLoading}
          error={operationError}
          queryPosition={position}
          termIndex={traceTermIndex}
          onTermSelect={onTraceTermIndex}
          onProducer={(ref) => {
            if (ref.layer < 0) onNavigateNode?.(ref.stage === 18 ? "output/final_rms" : "output/projection");
            else onNavigateNode?.(`block/${ref.layer}/${ref.stage}`);
          }}
          onConsumer={(layer, stage) => {
            if (layer < 0) onNavigateNode?.(stage === 19 ? "output/probs" : "output/final_rms");
            else onNavigateNode?.(`block/${layer}/${stage}`);
          }}
        />
      )}
    </div>
  );
}

function formatNum(v: number | undefined): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "missing";
  return String(v);
}

function Field({ id, value }: { id: string; value: number }) {
  return (
    <span data-testid={id} data-value={String(value)}>
      {String(value)}
    </span>
  );
}

function MatrixPickReadout({
  flat,
  rows,
  cols,
  weight,
  snap,
  snapOther,
  layer,
  stage,
  onExplainIndex,
}: {
  flat: number;
  rows: number;
  cols: number;
  weight: number | undefined;
  snap: PositionSnapshot | null;
  snapOther: PositionSnapshot | null;
  layer: number;
  stage: number;
  onExplainIndex?: (outputIndex: number, inputIndex?: number) => void;
}) {
  const inStage = LINEAR_INPUT_STAGE[stage];
  const xA = snap && inStage !== undefined ? activationSlice(snap, layer, inStage) : null;
  const xB = snapOther && inStage !== undefined ? activationSlice(snapOther, layer, inStage) : null;
  const yA = snap ? activationSlice(snap, layer, stage) : null;
  const yB = snapOther ? activationSlice(snapOther, layer, stage) : null;
  const col = flat % cols;
  const row = Math.floor(flat / cols);
  const facts = weightFacts({
    rows,
    cols,
    flat,
    weight,
    xA: xA && col < xA.length ? xA[col] : undefined,
    xB: xB && col < xB.length ? xB[col] : undefined,
    yA: yA && row < yA.length ? yA[row] : undefined,
    yB: yB && row < yB.length ? yB[row] : undefined,
  });
  if ("error" in facts) {
    return (
      <p className="gc-inspector-meta" data-testid="matrix-cell" data-error={facts.error}>
        {facts.error}
      </p>
    );
  }
  return (
    <div className="gc-inspector-meta" data-testid="matrix-cell">
      <div>
        input[{facts.inputIndex}] weight[{facts.row},{facts.col}] output[{facts.outputIndex}] contribution[{facts.contributionIndex}]
      </div>
      <div>
        W <Field id="weight-value" value={facts.weight} />
      </div>
      <div>
        xA <Field id="x-a" value={facts.xA} /> xB <Field id="x-b" value={facts.xB} />
      </div>
      <div>
        contribA <Field id="contrib-a" value={facts.contribA} /> contribB <Field id="contrib-b" value={facts.contribB} /> Δ{" "}
        <Field id="contrib-delta" value={facts.contribDelta} />
      </div>
      <div>
        yA <Field id="y-a" value={facts.yA} /> yB <Field id="y-b" value={facts.yB} />
      </div>
      {onExplainIndex ? (
        <button type="button" className="linkish" data-testid="explain-value" onClick={() => onExplainIndex(facts.outputIndex, facts.inputIndex)}>
          Explain value
        </button>
      ) : null}
    </div>
  );
}

function TermPathReadout({
  trace,
  termIndex,
  snap,
  snapOther,
  layer,
  stage,
}: {
  trace: OperationTrace;
  termIndex: number;
  snap: PositionSnapshot | null;
  snapOther: PositionSnapshot | null;
  layer: number;
  stage: number;
}) {
  const inStage = LINEAR_INPUT_STAGE[stage];
  const xA = snap && inStage !== undefined ? activationSlice(snap, layer, inStage) : null;
  const xB = snapOther && inStage !== undefined ? activationSlice(snapOther, layer, inStage) : null;
  const yA = snap ? activationSlice(snap, layer, stage) : null;
  const yB = snapOther ? activationSlice(snapOther, layer, stage) : null;
  const outputIndex = trace.resultRef.index ?? -1;
  const facts = termPathFacts({
    inputIndex: termIndex,
    outputIndex,
    xA: xA?.[termIndex],
    xB: xB?.[termIndex],
    weight: trace.series?.w?.[termIndex],
    product: trace.terms?.[termIndex],
    runningSum: trace.prefixes?.[termIndex + 1],
    outputA: outputIndex >= 0 ? yA?.[outputIndex] : undefined,
    outputB: outputIndex >= 0 ? yB?.[outputIndex] : undefined,
  });
  if ("error" in facts) {
    return (
      <p className="gc-inspector-meta" data-testid="term-path" data-error={facts.error}>
        {facts.error}
      </p>
    );
  }
  return (
    <div className="gc-inspector-meta" data-testid="term-path">
      <div>
        x[{facts.inputIndex}] → W[{facts.outputIndex},{facts.inputIndex}] → product → Σ → y[{facts.outputIndex}]
      </div>
      <div>
        xA <Field id="path-x-a" value={facts.xA} /> xB <Field id="path-x-b" value={facts.xB} /> W <Field id="path-w" value={facts.weight} />
      </div>
      <div>
        productA <Field id="path-product-a" value={facts.productA} /> productB <Field id="path-product-b" value={facts.productB} /> Δ{" "}
        <Field id="path-product-delta" value={facts.productDelta} />
      </div>
      <div>
        runningSum <Field id="path-sum" value={facts.runningSum} /> yA <Field id="path-y-a" value={facts.outputA} /> yB{" "}
        <Field id="path-y-b" value={facts.outputB} />
      </div>
    </div>
  );
}