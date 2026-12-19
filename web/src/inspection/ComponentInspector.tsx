import { useMemo, useState } from "react";
import { buildModelGraph, graphNeighbors, nodeById } from "./modelGraph";
import { STAGE_LABELS } from "./stages";
import { softmaxDistribution } from "./distribution";
import { stats1d } from "./tensorStats";
import type { PositionSnapshot } from "./types";
import { TensorHeatmap } from "./TensorHeatmap";
import { presentationGrid } from "./tensorPresentation";
import { AttentionRows } from "./AttentionRows";
import { InspectionValueField } from "./InspectionValueField";
import { VisualizationLegend } from "./VisualizationLegend";
import { OperationInspector } from "./OperationInspector";
import type { OperationTrace } from "./operationTrace";
import { activationSlice } from "./tensorResolver";
import { LINEAR_INPUT_STAGE, termPathFacts, weightFacts } from "./selectionAddress";
import { formatInspectScalar } from "./inspectFormat";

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
  operationTraceB?: OperationTrace | null;
  operationLoading?: boolean;
  operationError?: string | null;
  onTraceTermIndex?: (i: number) => void;
  traceTermIndex?: number;
};

function pairDiffViews(
  viewA: { values: Float32Array; rows: number; cols: number },
  viewB: { values: Float32Array; rows: number; cols: number },
  stage: number | undefined,
): { values: Float32Array; rows: number; cols: number } | null {
  if (viewA.values.length === viewB.values.length && viewA.cols === viewB.cols) {
    const d = new Float32Array(viewA.values.length);
    for (let i = 0; i < d.length; i++) d[i] = viewB.values[i] - viewA.values[i];
    return { values: d, rows: viewA.rows, cols: viewA.cols };
  }
  if (stage === 7 || stage === 8) {
    const cols = Math.min(viewA.cols, viewB.cols);
    const rows = Math.min(viewA.rows, viewB.rows);
    const d = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      for (let t = 0; t < cols; t++) {
        d[r * cols + t] = viewB.values[r * viewB.cols + t] - viewA.values[r * viewA.cols + t];
      }
    }
    return { values: d, rows, cols };
  }
  return viewA;
}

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
    const cols = d.cols > 0 ? d.cols : w;
    const rows = head >= 0 ? 1 : d.rows;
    const n = head >= 0 ? cols : d.rows * cols;
    const values =
      head >= 0
        ? snap.values.subarray(d.offsetFloats + head * cols, d.offsetFloats + head * cols + cols)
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
  operationTraceB,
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

  const asDisplayed=(v:{values:Float32Array;rows:number;cols:number}|null)=>v&&(nodeId==="output/softmax"||nodeId==="output/prediction")?{...v,values:Float32Array.from(softmaxDistribution(v.values).probs)}:v;
  const viewA =asDisplayed(
    snap && stage !== undefined && layer !== undefined
      ? viewForStage(snap, layer, stage, head, w)
      : snap && stage === 19
        ? (() => {
            const d = snap.descriptors.find((x) => x.stage === 19);
            return d
              ? { values: snap.values.subarray(d.offsetFloats, d.offsetFloats + d.rows), rows: d.rows, cols: 1 }
              : null;
          })()
        : null);

  const viewB =asDisplayed(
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
        : null);

  const displayView =
    dataSide === "B" && viewB
      ? viewB
      : dataSide === "diff" && viewA && viewB
        ? pairDiffViews(viewA, viewB, stage)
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
        {layer !== undefined && layer>=0 ? ` · L${layer}` : ""}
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
          [{vectorPick}] A={formatInspectScalar(viewA.values[vectorPick])}
          {viewB ? ` · B=${formatInspectScalar(viewB.values[vectorPick])} · Δ=${formatInspectScalar(viewB.values[vectorPick] - viewA.values[vectorPick])}` : ""}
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
          traceB={operationTraceB}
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
            if (layer < 0) onNavigateNode?.(stage === 19 ? "output/softmax" : "output/final_rms");
            else onNavigateNode?.(`block/${layer}/${stage}`);
          }}
        />
      )}
    </div>
  );
}

function Field({ id, value }: { id: string; value: number }) {
  return <InspectionValueField id={id} value={value} />;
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

export function PinnedValueTable(props: {
  trace: OperationTrace;
  traceB?: OperationTrace | null;
  termIndex: number;
  snap: PositionSnapshot | null;
  snapOther: PositionSnapshot | null;
  layer: number;
  stage: number;
}) {
  return (
    <div className="gc-value-pin" data-testid="value-pin">
      <TermPathReadout {...props} />
      <VisualizationLegend encoding="activations" dataSide="diff" overlay="none" deltaAvailable variant="contrib" />
    </div>
  );
}

function TermPathReadout({
  trace,
  traceB,
  termIndex,
  snap,
  snapOther,
  layer,
  stage,
}: {
  trace: OperationTrace;
  traceB?: OperationTrace | null;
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
    productB: traceB?.terms?.[termIndex],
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
        x[{facts.inputIndex}] → W[{facts.outputIndex},{facts.inputIndex}] → y[{facts.outputIndex}]
      </div>
      <table className="gc-value-table">
        <thead>
          <tr>
            <th>Value</th>
            <th>A</th>
            <th>B</th>
            <th>Δ</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>x[{facts.inputIndex}]</td>
            <td><Field id="path-x-a" value={facts.xA} /></td>
            <td><Field id="path-x-b" value={facts.xB} /></td>
            <td><Field id="path-x-delta" value={facts.xB - facts.xA} /></td>
          </tr>
          <tr>
            <td>W</td>
            <td colSpan={3}><Field id="path-w" value={facts.weight} /></td>
          </tr>
          <tr>
            <td>product</td>
            <td><Field id="path-product-a" value={facts.productA} /></td>
            <td><Field id="path-product-b" value={facts.productB} /></td>
            <td><Field id="path-product-delta" value={facts.productDelta} /></td>
          </tr>
          <tr>
            <td>sum</td>
            <td colSpan={3}><Field id="path-sum" value={facts.runningSum} /></td>
          </tr>
          <tr>
            <td>y[{facts.outputIndex}]</td>
            <td><Field id="path-y-a" value={facts.outputA} /></td>
            <td><Field id="path-y-b" value={facts.outputB} /></td>
            <td><Field id="path-y-delta" value={facts.outputB - facts.outputA} /></td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}