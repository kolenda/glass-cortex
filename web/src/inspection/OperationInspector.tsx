import type { OperationTrace } from "./operationTrace";
import { consumersOf, inputsForOutput, producersOf } from "./operationRelations";

type Props = {
  trace: OperationTrace | null;
  loading?: boolean;
  error?: string | null;
  queryPosition?: number;
  onProducer?: (ref: OperationTrace["resultRef"]) => void;
  onConsumer?: (layer: number, stage: number) => void;
  onTermSelect?: (termIndex: number) => void;
  termIndex?: number;
  termFilter?: "all" | "nonzero" | "positive" | "negative";
  termTopK?: number;
};

function filterTermIndices(terms: number[], filter: Props["termFilter"], topK?: number): number[] {
  let idx = terms.map((_, i) => i);
  if (filter === "nonzero") idx = idx.filter((i) => terms[i] !== 0);
  else if (filter === "positive") idx = idx.filter((i) => terms[i] > 0);
  else if (filter === "negative") idx = idx.filter((i) => terms[i] < 0);
  if (topK != null && topK > 0 && idx.length > topK) {
    idx = [...idx].sort((a, b) => Math.abs(terms[b]) - Math.abs(terms[a])).slice(0, topK);
    idx.sort((a, b) => a - b);
  }
  return idx;
}

export function OperationInspector({
  trace,
  loading,
  error,
  queryPosition = 0,
  onProducer,
  onConsumer,
  onTermSelect,
  termIndex,
  termFilter = "all",
  termTopK,
}: Props) {
  if (loading) return <div className="gc-op-inspector">Loading trace…</div>;
  if (error) return <div className="gc-op-inspector gc-op-inspector-error">{error}</div>;
  if (!trace) return <div className="gc-op-inspector muted">Select a value and choose Explain value.</div>;

  const terms = trace.terms ?? [];
  const visibleTermIdx = filterTermIndices(terms, termFilter, termTopK);
  const activeTerm = termIndex ?? null;
  const produced = producersOf(trace.resultRef);
  const used = consumersOf(trace.resultRef);
  const operandRefs = inputsForOutput(trace.resultRef, queryPosition);

  return (
    <div className="gc-op-inspector" data-testid="operation-inspector">
      <header className="gc-op-inspector-head">
        <strong>Operation trace</strong>
        <span>
          L{trace.resultRef.layer} stage {trace.resultRef.stage}
          {trace.resultRef.index != null ? ` [${trace.resultRef.index}]` : ""}
        </span>
      </header>
      <div className="gc-op-inspector-result">
        <div>Result: {trace.resultValue}</div>
        {trace.captured != null && <div>Captured: {trace.captured}</div>}
        {trace.reconstructed != null && <div>Reconstructed: {trace.reconstructed}</div>}
        {trace.precision && (
          <div>
            Δ {trace.precision.absErr.toExponential(2)} (rel {trace.precision.relErr.toExponential(2)})
          </div>
        )}
      </div>
      {produced.length > 0 && (
        <section>
          <h4>Produced by</h4>
          <ul className="gc-op-operand-list">
            {produced.map((ref, i) => (
              <li key={i}>
                <button type="button" className="linkish" onClick={() => onProducer?.(ref)}>
                  L{ref.layer} · stage {ref.stage}
                  {ref.index != null ? `[${ref.index}]` : ref.head != null && ref.head >= 0 ? ` H${ref.head}` : ""}
                  {ref.t != null ? ` t=${ref.t}` : ""}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
      {used.length > 0 && (
        <section>
          <h4>Used by</h4>
          <ul className="gc-op-operand-list">
            {used.map((c, i) => (
              <li key={i}>
                <button type="button" className="linkish" onClick={() => onConsumer?.(c.layer, c.stage)}>
                  {c.label} (L{c.layer} · {c.stage})
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
      {trace.operands.length > 0 && (
        <section>
          <h4>Operands</h4>
          <ul className="gc-op-operand-list">
            {trace.operands.map((o, i) => (
              <li key={i}>
                <button type="button" className="linkish" onClick={() => onProducer?.(o.ref)}>
                  {o.label}
                </button>{" "}
                = {o.value} <span className="muted">({o.provenance})</span>
              </li>
            ))}
          </ul>
        </section>
      )}
      {operandRefs.length > 0 && trace.operands.length === 0 && (
        <section>
          <h4>Inputs</h4>
          <ul className="gc-op-operand-list">
            {operandRefs.map((ref, i) => (
              <li key={i}>
                <button type="button" className="linkish" onClick={() => onProducer?.(ref)}>
                  L{ref.layer} · stage {ref.stage}
                  {ref.index != null ? `[${ref.index}]` : ""}
                  {ref.t != null ? ` t=${ref.t}` : ""}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
      {terms.length > 0 && (
        <section>
          <h4>
            Terms {activeTerm != null ? `${activeTerm + 1}/${terms.length}` : `(${visibleTermIdx.length}/${terms.length} visible)`}
          </h4>
          <div className="gc-op-term-nav">
            <button
              type="button"
              disabled={activeTerm == null || activeTerm <= 0}
              onClick={() => onTermSelect?.(Math.max(0, (activeTerm ?? 0) - 1))}
            >
              Prev
            </button>
            <button
              type="button"
              disabled={activeTerm == null || activeTerm >= terms.length - 1}
              onClick={() => onTermSelect?.(Math.min(terms.length - 1, (activeTerm ?? -1) + 1))}
            >
              Next
            </button>
          </div>
          <ol className="gc-op-term-list" start={1}>
            {(termFilter === "all" && termTopK == null ? terms.map((_, i) => i) : visibleTermIdx).map((i) => (
              <li key={i} className={activeTerm === i ? "active" : undefined}>
                <button type="button" className="linkish" onClick={() => onTermSelect?.(i)}>
                  term[{i}] = {terms[i]}
                </button>
                {trace.prefixes && trace.prefixes[i + 1] != null ? (
                  <span className="muted"> → prefix {trace.prefixes[i + 1]}</span>
                ) : null}
              </li>
            ))}
          </ol>
        </section>
      )}
      {trace.error && <p className="gc-op-inspector-error">{trace.error}</p>}
    </div>
  );
}