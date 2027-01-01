import { canUsedBy, describeHit, type DiffHit, type DiffMetric } from "./differences";

type Scope = "model" | "block" | "component" | "tensor";

type Props = {
  metric: DiffMetric;
  scope: Scope;
  relative: boolean;
  row: string;
  col: string;
  hits: DiffHit[];
  status: string;
  hasPrev: boolean;
  hasNext: boolean;
  onMetric: (m: DiffMetric) => void;
  onScope: (s: Scope) => void;
  onRelative: (v: boolean) => void;
  onRow: (v: string) => void;
  onCol: (v: string) => void;
  onRefresh: () => void;
  onPrev: () => void;
  onNext: () => void;
  onOpen: (hit: DiffHit) => void;
  onUsedBy: (hit: DiffHit) => void;
  onCancel: () => void;
};

const METRICS: { id: DiffMetric; label: string }[] = [
  { id: "activation", label: "Activation differences" },
  { id: "signFlip", label: "Sign flips" },
  { id: "contribution", label: "Contribution shifts" },
  { id: "attention", label: "Attention ΔP" },
  { id: "score", label: "Scores" },
  { id: "logit", label: "Logits" },
  { id: "probability", label: "Token probabilities" },
];

export function DifferenceInspector(props: Props) {
  const deltaText = (hit: DiffHit) =>
    hit.metric === "probability" ? `${(hit.delta * 100).toFixed(2)} pp` : hit.delta.toExponential(3);
  return (
    <section className="gc-diff" data-testid="difference-panel" aria-label="Differences">
      <h3>Differences</h3>
      <p className="gc-inspector-meta">{props.status}</p>
      <div className="gc-diff-controls">
        <select aria-label="Difference metric" value={props.metric} onChange={(e) => props.onMetric(e.target.value as DiffMetric)}>
          {METRICS.map((m) => (
            <option key={m.id} value={m.id}>{m.label}</option>
          ))}
        </select>
        <select aria-label="Difference scope" value={props.scope} onChange={(e) => props.onScope(e.target.value as Scope)}>
          <option value="model">Model</option>
          <option value="block">Block</option>
          <option value="component">Component</option>
          <option value="tensor">Tensor</option>
        </select>
        <label className="chk">
          <input
            type="checkbox"
            aria-label="Relative within tensor"
            checked={props.relative}
            onChange={(e) => props.onRelative(e.target.checked)}
          />
          Relative within tensor
        </label>
        <label className="gc-diff-index">
          j
          <input aria-label="Output index j" data-testid="diff-row" value={props.row} onChange={(e) => props.onRow(e.target.value)} />
        </label>
        <label className="gc-diff-index">
          i
          <input aria-label="Input index i" data-testid="diff-col" disabled={!['activation', 'signFlip', 'contribution'].includes(props.metric)} value={props.col} onChange={(e) => props.onCol(e.target.value)} />
        </label>
        <button type="button" onClick={props.onRefresh}>Update</button>
        <button type="button" data-testid="diff-cancel" onClick={props.onCancel}>Cancel</button>
        <button type="button" data-testid="diff-prev" disabled={!props.hasPrev} onClick={props.onPrev}>Prev</button>
        <button type="button" data-testid="diff-next" disabled={!props.hasNext} onClick={props.onNext}>Next</button>
      </div>
      <ol className="gc-diff-list">
        {props.hits.map((hit) => {
          const text = describeHit(hit);
          return (
            <li key={`${hit.metric}:${hit.address}`}>
              <button type="button" data-testid="diff-hit" title={text.tip} onClick={() => props.onOpen(hit)}>
                {text.title} Δ={deltaText(hit)}
              </button>
              {canUsedBy(hit) ? (
                <button type="button" data-testid="diff-used-by" onClick={() => props.onUsedBy(hit)}>
                  Used by
                </button>
              ) : null}
            </li>
          );
        })}
      </ol>
      {props.hits.length === 0 ? <p className="gc-inspector-meta">No differences</p> : null}
    </section>
  );
}
