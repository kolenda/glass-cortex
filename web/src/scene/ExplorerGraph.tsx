import { useMemo } from "react";
import { buildModelGraph, nodeById, nodesForLod, type ModelNode } from "../inspection/modelGraph";

type Props = {
  lod: 0 | 1 | 2;
  expandedBlock: number | null;
  selectedNodeId: string | null;
  breadcrumbs: string[];
  onLodChange: (lod: 0 | 1 | 2) => void;
  onExpandedBlockChange: (layer: number | null) => void;
  onSelectNode: (node: ModelNode) => void;
  onExpandNode?: (node: ModelNode) => void;
  onBack: () => void;
};

export function ExplorerGraph({
  lod,
  expandedBlock,
  selectedNodeId,
  breadcrumbs,
  onLodChange,
  onExpandedBlockChange,
  onSelectNode,
  onExpandNode,
  onBack,
}: Props) {
  const graph = useMemo(() => buildModelGraph(), []);
  const visible = useMemo(() => nodesForLod(graph, lod, expandedBlock), [graph, lod, expandedBlock]);

  return (
    <div className="gc-explorer gc-explorer-nav">
      <div className="gc-explorer-toolbar">
        <button type="button" onClick={onBack}>
          ← Back
        </button>
        <span className="gc-breadcrumbs">{breadcrumbs.join(" › ")}</span>
      </div>
      <MotionBar lod={lod} setLod={onLodChange} expandedBlock={expandedBlock} setExpandedBlock={onExpandedBlockChange} />
      <ul className="gc-explorer-tree" role="tree" aria-label="Component index (auxiliary)">
        {visible.map((n) => (
          <li key={n.id}>
            <button
              type="button"
              className={selectedNodeId === n.id ? "active" : ""}
              onClick={() => onSelectNode(n)}
              onDoubleClick={() => {
                if (onExpandNode && n.kind === "group" && n.layer !== undefined) onExpandNode(n);
              }}
            >
              {n.label}
            </button>
          </li>
        ))}
      </ul>
      {selectedNodeId ? (
        <p className="gc-inspector-meta gc-explorer-hint">
          Primary navigation: 3D scene (click / double-click). ID: {selectedNodeId}
        </p>
      ) : null}
    </div>
  );
}

function MotionBar({
  lod,
  setLod,
  expandedBlock,
  setExpandedBlock,
}: {
  lod: 0 | 1 | 2;
  setLod: (v: 0 | 1 | 2) => void;
  expandedBlock: number | null;
  setExpandedBlock: (v: number | null) => void;
}) {
  return (
    <div className="gc-explorer-toolbar" data-testid="explorer-motion-bar">
      <span>LOD</span>
      {([0, 1, 2] as const).map((l) => (
        <button
          key={l}
          type="button"
          data-testid={`explorer-lod-${l}`}
          className={lod === l ? "active" : ""}
          disabled={l === 2 && expandedBlock === null}
          title={l === 2 && expandedBlock === null ? "Expand a block in the 3D scene (LOD 1) first" : undefined}
          onClick={() => {
            if (l === 2 && expandedBlock === null) return;
            setLod(l);
          }}
        >
          LOD {l}
        </button>
      ))}
      {expandedBlock !== null ? (
        <button type="button" onClick={() => { setExpandedBlock(null); setLod(1); }}>
          Collapse L{expandedBlock}
        </button>
      ) : null}
    </div>
  );
}

export function explorerBreadcrumbs(
  lod: 0 | 1 | 2,
  expandedBlock: number | null,
  selectedNodeId: string | null,
  detail?: { mode: string; outputIndex?: number } | null,
): string[] {
  const level = detail?.mode === "operation" ? "LOD4" : detail?.mode === "matrix" ? "LOD3" : `LOD${lod}`;
  const parts = ["Model", level];
  if (expandedBlock !== null) parts.push(`L${expandedBlock}`);
  if (selectedNodeId) {
    const n = nodeById(buildModelGraph(), selectedNodeId);
    if (n) {
      const name =
        detail?.mode === "operation" && detail.outputIndex != null ? `${n.label}[${detail.outputIndex}]` : n.label;
      parts.push(name);
    }
  }
  return parts;
}