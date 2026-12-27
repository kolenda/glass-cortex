import { formatInspectScalar } from "../inspection/inspectFormat";
import type { EmbedSide, L0Status } from "./embedding";
import { embedFlatIndex, flatAddressFormula, lookupFormula } from "./embedding";
import "./embedding.css";

type Props = {
  tokenId: number | null;
  tokenIdB?: number | null;
  tokenTextB: string | null;
  tokenText: string | null;
  tokenClass: string | null;
  positionA: number | null;
  positionB: number | null;
  dim: number | null;
  side: EmbedSide;
  embedA: number | null;
  embedB: number | null;
  l0A: number | null;
  l0B: number | null;
  l0StatusA: L0Status;
  l0StatusB: L0Status;
  deltaAvailable: boolean;
  onVocabulary: () => void;
  onL0: () => void;
  onOpenMatrix: () => void;
  canL0: boolean;
};

function provenance(status: L0Status): string {
  if (status === "captured") return "Captured L0 input";
  if (status === "mismatch-position") return "Snapshot belongs to another position";
  return "Captured L0 unavailable";
}

export function EmbeddingInspector({
  tokenId,
  tokenIdB = null,
  tokenTextB,
  tokenText,
  tokenClass,
  positionA,
  positionB,
  dim,
  side,
  embedA,
  embedB,
  l0A,
  l0B,
  l0StatusA,
  l0StatusB,
  deltaAvailable,
  onVocabulary,
  onL0,
  onOpenMatrix,
  canL0,
}: Props) {
  if (tokenId == null) {
    return (
      <section className="gc-embed-inspector" data-testid="embedding-inspector">
        <h3>Embedding lookup</h3>
        <p>Selects one learned vector using the token ID.</p>
        <p>Each matrix row stores the learned representation of one vocabulary token.</p>
      </section>
    );
  }
  const j = dim;
  const flat = j == null ? null : embedFlatIndex(tokenId, j);
  const embed = side === "B" ? embedB : embedA;
  const l0 = side === "B" ? l0B : l0A;
  const l0Status = side === "B" ? l0StatusB : l0StatusA;
  const subtract = (b: number | null, a: number | null) =>
    b == null || a == null ? "N/A" : formatInspectScalar(b - a);
  const comparison = side === "diff";
  return (
    <section className="gc-embed-inspector" data-testid="embedding-inspector">
      <h3>Embedding lookup</h3>
      {comparison ? (
        <>
          <p>Dimension {j ?? "—"} · Δ = B − A</p>
          <table>
            <thead><tr><th>Source</th><th>A</th><th>B</th></tr></thead>
            <tbody>
              <tr><th>Token</th><td>{tokenText ?? "—"}</td><td>{tokenTextB ?? "—"}</td></tr>
              <tr><th>ID</th><td>{tokenId}</td><td>{tokenIdB ?? "—"}</td></tr>
              <tr><th>Position</th><td>{positionA ?? "—"}</td><td>{positionB ?? "—"}</td></tr>
              <tr><th>Matrix cell</th><td>[{tokenId},{j ?? "—"}]</td><td>{tokenIdB == null ? "—" : `[${tokenIdB},${j ?? "—"}]`}</td></tr>
              <tr><th>Flat index</th><td>{flat ?? "—"}</td><td>{j == null || tokenIdB == null ? "—" : embedFlatIndex(tokenIdB, j)}</td></tr>
              <tr><th>Embedding</th><td>{formatInspectScalar(embedA)}</td><td>{formatInspectScalar(embedB)}</td></tr>
              <tr><th>Captured L0</th><td>{formatInspectScalar(l0A)}</td><td>{formatInspectScalar(l0B)}</td></tr>
              <tr><th>L0 − embed</th><td>{subtract(l0A, embedA)}</td><td>{subtract(l0B, embedB)}</td></tr>
            </tbody>
          </table>
          {j == null ? <p>Select a dimension.</p> : (
            <dl className="gc-embed-results">
              <dt>Δ embedding</dt><dd>{subtract(embedB, embedA)}</dd>
              <dt>Δ captured L0</dt><dd>{deltaAvailable ? subtract(l0B, l0A) : "N/A"}</dd>
            </dl>
          )}
        </>
      ) : (
        <>
          <p>Selects one learned vector using the token ID. Each row stores one vocabulary representation. A dimension is one numerical coordinate, without a known human-readable meaning.</p>
          <div className="gc-vocab-token">
            {tokenText || "∅"} · ID {tokenId}
          </div>
          <dl>
            <dt>Token text</dt>
            <dd>{tokenText || "—"}</dd>
            <dt>Class</dt>
            <dd>{tokenClass ?? "—"}</dd>
            <dt>Position A</dt>
            <dd>{positionA == null ? "—" : positionA}</dd>
            <dt>Position B</dt>
            <dd>{positionB == null ? "—" : positionB}</dd>
            <dt>Token ID</dt>
            <dd>{tokenId}</dd>
            <dt>Dimension</dt>
            <dd>{dim == null ? "—" : dim}</dd>
            <dt>Matrix cell</dt>
            <dd>{j == null ? `[${tokenId}, —]` : `[${tokenId}, ${j}]`}</dd>
            <dt>Flat index</dt>
            <dd>{flat == null ? "—" : flat}</dd>
            <dt>Embedding weight</dt>
            <dd>{j == null ? "select a dimension" : formatInspectScalar(embed)}</dd>
            <dt>Captured L0</dt>
            <dd>{l0Status !== "captured" ? "N/A" : j == null ? "select a dimension" : formatInspectScalar(l0)}</dd>
            <dt>L0 − embed</dt>
            <dd>{subtract(l0, embed)}</dd>
            <dt>Provenance</dt>
            <dd>
              Static W_embed · {provenance(l0Status)}
            </dd>
          </dl>
          {j != null ? (
            <>
              <p className="gc-embed-formula">{lookupFormula(tokenId, j)}</p>
              <p className="gc-embed-formula">{flatAddressFormula(tokenId, j)}</p>
            </>
          ) : (
            <p className="gc-embed-formula">embedding[j] = W_embed[tokenId, j]</p>
          )}
        </>
      )}
      <p>L0 input is the initial residual stream before the first transformer block. On the normal Stories260K path it copies the embedding row.</p>
      <button type="button" onClick={onVocabulary}>
        Vocabulary
      </button>
      <button type="button" disabled={!canL0} onClick={onL0}>
        Block L0 input
      </button>
      <button type="button" onClick={onOpenMatrix}>
        Weight matrix
      </button>
    </section>
  );
}
