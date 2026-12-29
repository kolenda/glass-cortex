import { useMemo } from "react";
import { buildModelGraph, nodeById, nodesForLod, type ModelNode } from "../inspection/modelGraph";
import { VisualizationLayerPicker } from "../inspection/VisualizationLayerPicker";
import type { CompareOverlay } from "../inspection/VisualizationLegend";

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
  onCrumb?:(level:number)=>void;
  effectiveLod?: 0 | 1 | 2 | 3 | 4;
  onOpenMatrix?: () => void;
  matrixOpenEnabled?: boolean;
  onOpenOperation?: () => void;
  onDifferences?: () => void;
  encoding?: "structure" | "activations" | "weights";
  encodingNote?: string;
  onEncoding?: (value: "structure" | "activations" | "weights") => void;
  dataSide?: "A" | "B" | "diff";
  sceneOverlay?: CompareOverlay;
  onSceneOverlay?: (value: CompareOverlay) => void;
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
  onBack,onCrumb,
  effectiveLod,
  onOpenMatrix,
  matrixOpenEnabled = true,
  onOpenOperation,
  onDifferences,
  encoding = "structure",
  encodingNote,
  onEncoding,
  dataSide = "A",
  sceneOverlay = "none",
  onSceneOverlay,
}: Props) {
  void encodingNote;
  const graph = useMemo(() => buildModelGraph(), []);
  const visible = useMemo(() => nodesForLod(graph, lod, expandedBlock), [graph, lod, expandedBlock]);

  return (
    <div className="gc-explorer gc-explorer-nav">
      <div className="gc-explorer-toolbar">
        <button type="button" onClick={onBack}>
          ← Back
        </button>
        <span className="gc-breadcrumbs">{breadcrumbs.map((b,i)=><span key={i}>{i>0?" › ":""}<button type="button" onClick={()=>onCrumb?.(i===0?0:b==="Layers"||b==="Output"||b==="Embedding"?1:/^L[0-4]$/.test(b)?2:3)}>{b}</button></span>)}</span>
      </div>
      <MotionBar
        lod={lod}
        effectiveLod={effectiveLod ?? lod}
        setLod={onLodChange}
        expandedBlock={expandedBlock}
        setExpandedBlock={onExpandedBlockChange}
        onOpenMatrix={onOpenMatrix}
        matrixOpenEnabled={matrixOpenEnabled}
        onOpenOperation={onOpenOperation}
        onDifferences={onDifferences}
        encoding={encoding}
        onEncoding={onEncoding}
        dataSide={dataSide}
        sceneOverlay={sceneOverlay}
        onSceneOverlay={onSceneOverlay}
      />
      <ul className="gc-explorer-tree" role="tree" aria-label="Component index (auxiliary)">
        {visible.map((n) => (
          <li key={n.id}>
            <button
              type="button"
              className={selectedNodeId === n.id ? "active" : ""}
              onClick={() => onSelectNode(n)}
              onKeyDown={e=>{if(e.key==="Enter"){e.preventDefault();e.stopPropagation();onExpandNode?.(n)}}}
              onDoubleClick={() => {
                onExpandNode?.(n);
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
  effectiveLod,
  setLod,
  expandedBlock,
  setExpandedBlock,
  onOpenMatrix,
  matrixOpenEnabled = true,
  onOpenOperation,
  onDifferences,
  encoding = "structure",
  onEncoding,
  dataSide = "A",
  sceneOverlay = "none",
  onSceneOverlay,
}: {
  lod: 0 | 1 | 2;
  effectiveLod: 0 | 1 | 2 | 3 | 4;
  setLod: (v: 0 | 1 | 2) => void;
  expandedBlock: number | null;
  setExpandedBlock: (v: number | null) => void;
  onOpenMatrix?: () => void;
  matrixOpenEnabled?: boolean;
  onOpenOperation?: () => void;
  onDifferences?: () => void;
  encoding?: "structure" | "activations" | "weights";
  onEncoding?: (value: "structure" | "activations" | "weights") => void;
  dataSide?: "A" | "B" | "diff";
  sceneOverlay?: CompareOverlay;
  onSceneOverlay?: (value: CompareOverlay) => void;
}) {
  void lod;
  return (
    <div className="gc-explorer-toolbar" data-testid="explorer-motion-bar">
      <span>LOD</span>
      {([0, 1, 2] as const).map((l) => (
        <button
          key={l}
          type="button"
          data-testid={`explorer-lod-${l}`}
          className={effectiveLod === l ? "active" : ""}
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
      <button
        type="button"
        data-testid="explorer-lod-3"
        className={effectiveLod === 3 ? "active" : ""}
        disabled={effectiveLod !== 3 && (!matrixOpenEnabled || !onOpenMatrix)}
        title={effectiveLod !== 3 && !matrixOpenEnabled ? "Run Compare and select a stage first" : undefined}
        onClick={() => onOpenMatrix?.()}
      >
        LOD 3
      </button>
      <button type="button" data-testid="explorer-lod-4" className={effectiveLod === 4 ? "active" : ""} onClick={() => onOpenOperation?.()}>
        LOD 4
      </button>
      <button type="button" data-testid="open-differences" onClick={() => onDifferences?.()}>
        Differences
      </button>
      {onEncoding ? (
        <VisualizationLayerPicker
          compact
          encoding={encoding}
          onEncoding={onEncoding}
          overlay={sceneOverlay}
          onOverlay={(v) => onSceneOverlay?.(v)}
          dataSide={dataSide}
        />
      ) : null}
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
  const parts=["Model"];
  if(lod>=1)parts.push(selectedNodeId?.startsWith("output/")?"Output":selectedNodeId?.startsWith("embedding/")?"Embedding":"Layers");
  if(lod===2&&expandedBlock!=null)parts.push("L"+expandedBlock);
  const name=selectedNodeId?nodeById(buildModelGraph(),selectedNodeId)?.label:null;
  if(lod===1 && selectedNodeId?.match(/^block\/\d+$/))parts.push("L"+selectedNodeId.split("/")[1]);
  if(name&&!selectedNodeId?.match(/^block\/\d+$/))parts.push(name);
  if(detail?.mode==="operation")parts[parts.length-1]+="["+detail.outputIndex+"]";
  parts.push(level);
  return parts;
}