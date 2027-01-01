import { useEffect, useMemo, useState } from "react";
import { buildModelGraph, graphNeighbors, nodeById } from "./modelGraph";
import { STAGE_LABELS } from "./stages";
import { activationView, tensorDisplay, type MatrixDisplay } from "./matrixDisplay";
import { stats1d } from "./tensorStats";
import type { PositionSnapshot } from "./types";
import { TensorHeatmap } from "./TensorHeatmap";
import { matrixToHeatIndex, heatToMatrixIndex } from "./selectionMapping";
import { presentationGrid } from "./tensorPresentation";
import { AttentionRows } from "./AttentionRows";
import { InspectionValueField } from "./InspectionValueField";
import { VisualizationLegend } from "./VisualizationLegend";
import { OperationInspector } from "./OperationInspector";
import type { OperationTrace } from "./operationTrace";
import { activationSlice } from "./tensorResolver";
import { LINEAR_INPUT_STAGE, weightFacts } from "./selectionAddress";
import { formatInspectScalar } from "./inspectFormat";
import { componentActivationAt } from "./liveMeasures";
import { GC_STAGE_BLOCK_OUTPUT } from "./stages";
import type { SceneSelection } from "../scene/sceneTypes";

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
  operationPickedIndex?: number | null;
  onPickOperationIndex?: (index: number) => void;
  matrixShape?: { rows: number; cols: number } | null;
  matrix?: MatrixDisplay | null;
  matrixValues?: Float32Array | null;
  activationMatrixCols?: number | null;
  onPickActivationMatrix?: (flat: number) => void;
  operationTrace?: OperationTrace | null;
  operationTraceA?: OperationTrace | null;
  operationTraceB?: OperationTrace | null;
  operationLoading?: boolean;
  operationError?: string | null;
  onTraceTermIndex?: (i: number) => void;
  traceTermIndex?: number;
  selection?: SceneSelection;
  deltaAvailable?: boolean;
};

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
  operationPickedIndex,
  onPickOperationIndex,
  matrixShape,
  matrix,
  matrixValues,
  activationMatrixCols,
  onPickActivationMatrix,
  operationTrace,
  operationTraceA,
  operationTraceB,
  operationLoading,
  operationError,
  onTraceTermIndex,
  traceTermIndex,
  selection = null,
  deltaAvailable = false,
}: Props) {
  const [pickedIndex, setPickedIndex] = useState<number | null>(null);
  useEffect(() => {
    if (selection) setPickedIndex(selection.dim);
    else setPickedIndex(null);
  }, [selection]);
  const vectorPick = pickedIndex;
  const graph = useMemo(() => buildModelGraph(), []);
  const neighbors = nodeId ? graphNeighbors(graph, nodeId) : { inputs: [], outputs: [] };
  const inspectStage =
    stage ??
    (layer !== undefined && layer >= 0 && selection && nodeId?.match(/^block\/\d+$/) ? GC_STAGE_BLOCK_OUTPUT : undefined);

  const selectionActivation = useMemo(() => {
    if (!selection) return null;
    return componentActivationAt(snap, snapOther, selection.layer, selection.dim, dataSide, deltaAvailable);
  }, [selection, snap, snapOther, dataSide, deltaAvailable]);

  const viewA = matrix ? null : activationView(snap, layer, inspectStage, head, position, nodeId);
  const viewB = matrix ? null : activationView(snapOther, layer, inspectStage, head, positionOther, nodeId);
  const { view: displayView, scale } = matrix ?? tensorDisplay(viewA, viewB, dataSide, inspectStage, nodeId);
  const weights = matrix?.scale.unit === "parameter";
  const attentionCols = (inspectStage === 7 || inspectStage === 8) ? displayView?.cols : undefined;
  const heatPick = weights ? matrixPickedFlat : onPickOperationIndex ? operationPickedIndex : activationMatrixCols != null
    ? matrixPickedFlat == null ? null : matrixToHeatIndex(matrixPickedFlat, activationMatrixCols, attentionCols)
    : vectorPick;
  const heatPres = displayView ? presentationGrid(displayView.rows, displayView.cols, displayView.values.length) : null;
  const st = displayView ? stats1d(displayView.values.filter(Number.isFinite)) : null;
  const stageName = nodeId === "output/softmax" ? "Probabilities" : nodeId === "output/prediction" ? "Probabilities" : inspectStage !== undefined ? STAGE_LABELS[inspectStage] : undefined;
  const showAttn = stage === 8 && layer !== undefined && onPickToken;

  return (
    <div className="gc-component-inspector">
      <h3 className="gc-subhead">{nodeLabel}</h3>
      <p className="gc-inspector-meta">
        {dataSide === "diff" ? `Δ = B − A · positions A ${position} / B ${positionOther}` : `Side ${side} · position ${dataSide === "B" ? positionOther : position}`}
        {layer !== undefined && layer>=0 ? ` · L${layer}` : ""}
        {stageName ? ` · ${stageName}` : ""}
        {head >= 0 ? ` · H${head}` : ""}
        {displayView ? ` · ${weights ? "Weights · " : ""}shape ${displayView.rows}×${displayView.cols}` : ""}
      </p>
      {selection && selection.layer === layer ? (
        <p className="gc-inspector-meta" data-testid="component-selection">
          Dim {selection.dim}
          {selectionActivation?.display != null ? (
            <>
              {" "}
              · A={formatInspectScalar(selectionActivation.a ?? Number.NaN)}
              {selectionActivation.b != null && Number.isFinite(selectionActivation.b) ? (
                <>
                  {" "}
                  · B={formatInspectScalar(selectionActivation.b)}
                  {deltaAvailable && selectionActivation.a != null && Number.isFinite(selectionActivation.a) ? (
                    <> · Δ={formatInspectScalar(selectionActivation.b - selectionActivation.a)}</>
                  ) : null}
                </>
              ) : null}
            </>
          ) : (
            " · value pending"
          )}
        </p>
      ) : null}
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

      {displayView && heatPres && displayView.values.length > 1 ? (
        <>
          {onOpenMatrix ? (
            <button type="button" className="linkish" data-testid="open-matrix-lod3" onClick={onOpenMatrix}>
              Open matrix (LOD3)
            </button>
          ) : null}
          <TensorHeatmap
            values={displayView.values}
            scale={scale}
            rows={heatPres.rows}
            cols={heatPres.cols}
            pickedIndex={heatPick}
            onPickIndex={(index) => {
              setPickedIndex(index);
              if (weights) onPickActivationMatrix?.(index);
              else if (onPickOperationIndex) onPickOperationIndex(index);
              else if (activationMatrixCols != null && displayView) {
                const flat = heatToMatrixIndex(index, activationMatrixCols, attentionCols);
                if (flat != null) onPickActivationMatrix?.(flat);
              }
            }}
          />
        </>
      ) : null}

      {vectorPick != null && viewA && matrixPickedFlat == null ? (
        <p className="gc-inspector-meta">
          [{vectorPick}] A={formatInspectScalar(viewA.values[vectorPick])}
          {viewB ? ` · B=${formatInspectScalar(viewB.values[vectorPick])} · Δ=${formatInspectScalar(viewB.values[vectorPick] - viewA.values[vectorPick])}` : ""}
          {layer !== undefined && inspectStage !== undefined && onExplainIndex ? (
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
          traceA={operationTraceA}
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

function Field({ id, value }: { id: string; value: number | null | undefined }) {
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
      <div className="gc-inspector-meta" data-testid="matrix-cell" data-error={facts.error}>
        {facts.error} · N/A
        {onExplainIndex && Number.isInteger(flat) && flat >= 0 && flat < rows * cols && (
          <button type="button" className="linkish" data-testid="explain-value" onClick={() => onExplainIndex(row, col)}>
            Explain value
          </button>
        )}
      </div>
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
  traceA?: OperationTrace | null;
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
  traceA,
  traceB,
  termIndex,
  snap,
  snapOther,
  layer,
  stage,
}: {
  trace: OperationTrace;
  traceA?: OperationTrace | null;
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
  const a = traceA?.terms?.[termIndex];
  const b = traceB?.terms?.[termIndex];
  const delta = (a: number | undefined, b: number | undefined) => a != null && b != null ? b - a : undefined;
  const facts = {
    inputIndex: termIndex, outputIndex,
    xA: traceA ? xA?.[termIndex] : undefined,
    xB: traceB ? xB?.[termIndex] : undefined,
    weight: trace.series?.w?.[termIndex], productA: a, productB: b,
    productDelta: delta(a, b), runningSum: trace.prefixes?.[termIndex + 1],
    outputA: traceA && outputIndex >= 0 ? yA?.[outputIndex] : undefined,
    outputB: traceB && outputIndex >= 0 ? yB?.[outputIndex] : undefined,
  };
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
            <td><Field id="path-x-delta" value={delta(facts.xA, facts.xB)} /></td>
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
            <td><Field id="path-y-delta" value={delta(facts.outputA, facts.outputB)} /></td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
