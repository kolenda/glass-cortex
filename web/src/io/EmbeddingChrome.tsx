import type { EmbedSide, L0Status } from "./embedding";
import type { EmbedStation, MatrixViewMode } from "./embeddingLayout";
import { formatScaleTick } from "../inspection/scaleMap";
import "./vocabulary.css";
import "./embedding.css";

type Props = {
  visible: boolean;
  side: EmbedSide;
  matrixMode: MatrixViewMode;
  onMatrixMode: (mode: MatrixViewMode) => void;
  onFit: () => void;
  onReset: () => void;
  onFocusStation: (station: EmbedStation) => void;
  scaleM: number;
  tokenId: number | null;
  tokenIdB?: number | null;
  tokenText: string | null;
  dim: number | null;
  l0Status: L0Status;
  weightsReady: boolean;
};

const STATIONS: { id: EmbedStation; label: string }[] = [
  { id: "prompt", label: "Prompt" },
  { id: "vocab", label: "Vocab" },
  { id: "matrix", label: "Matrix" },
  { id: "vector", label: "Embed" },
  { id: "l0", label: "L0" },
];

export function EmbeddingChrome({
  visible,
  side,
  matrixMode,
  onMatrixMode,
  onFit,
  onReset,
  onFocusStation,
  scaleM,
  tokenId,
  tokenIdB = null,
  tokenText,
  dim,
  l0Status,
  weightsReady,
}: Props) {
  if (!visible) return null;
  const sideLabel = side === "diff" ? "Δ B−A" : side;
  return (
    <div className="gc-vocab-chrome gc-embed-chrome" data-testid="embedding-chrome">
      <div className="gc-vocab-chrome-head">
        <strong>Embedding lookup · {sideLabel}</strong>
        <div className="gc-vocab-surface" role="group" aria-label="Matrix view">
          {(["overview", "detail"] as MatrixViewMode[]).map((id) => (
            <button
              key={id}
              type="button"
              data-testid={`embed-matrix-${id}`}
              className={matrixMode === id ? "active" : ""}
              aria-pressed={matrixMode === id}
              onClick={() => onMatrixMode(id)}
            >
              {id === "overview" ? "Overview" : "Detail"}
            </button>
          ))}
        </div>
      </div>
      <div className="gc-vocab-chrome-controls" style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
        <button type="button" data-testid="embed-fit" onClick={onFit}>
          Fit scene
        </button>
        <button type="button" data-testid="embed-reset" onClick={onReset}>
          Reset camera
        </button>
        {STATIONS.map((s) => (
          <button key={s.id} type="button" data-testid={`embed-focus-${s.id}`} onClick={() => onFocusStation(s.id)}>
            {s.label}
          </button>
        ))}
      </div>
      <div className="gc-vocab-legend gc-embed-legend" aria-label="Embedding legend">
        <span className="pos">+ turquoise</span>
        <span className="neg">− amber</span>
        <span className="zero">≈ 0</span>
        <span className="row">selected row</span>
        <span>
          ±{formatScaleTick(scaleM)} shared max
        </span>
        {tokenId != null ? (
          <span>
            {side === "diff" && tokenIdB != null && tokenIdB !== tokenId
              ? `ID A ${tokenId} · B ${tokenIdB}`
              : `ID ${tokenId}`}
            {side !== "diff" && tokenText ? ` ${tokenText}` : ""}
            {dim != null ? ` · j=${dim}` : ""}
          </span>
        ) : null}
      </div>
      <div className="gc-embed-note">
        {side === "diff" ? "A and B rows → Δ embedding (B − A) → Δ L0" : "Lookup selects one matrix row. It does not multiply."}
        {!weightsReady ? " · weights loading" : ""}
        {l0Status === "captured" ? " · L0 captured" : l0Status === "mismatch-position" ? " · L0 snapshot is another position" : " · L0 unavailable"}
      </div>
    </div>
  );
}
