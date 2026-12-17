/** Immutable architecture graph for Stories260K (GC.3). */

export type ModelNodeKind = "group" | "stage" | "weight";

export type ModelNode = {
  id: string;
  parentId: string | null;
  kind: ModelNodeKind;
  label: string;
  layer?: number;
  stage?: number;
  minLod: 0 | 1 | 2;
};

export type ModelEdge = {
  id: string;
  from: string;
  to: string;
  role: "tensor" | "residual" | "branch";
};

const BLOCK_STAGES: { stage: number; label: string }[] = [
  { stage: 0, label: "Block input" },
  { stage: 1, label: "Attn RMSNorm" },
  { stage: 2, label: "Q pre-RoPE" },
  { stage: 3, label: "K pre-RoPE" },
  { stage: 4, label: "Value" },
  { stage: 5, label: "Q post-RoPE" },
  { stage: 6, label: "K post-RoPE" },
  { stage: 7, label: "Scores" },
  { stage: 8, label: "Probs" },
  { stage: 9, label: "Head merge" },
  { stage: 10, label: "Wo" },
  { stage: 11, label: "Residual + attn" },
  { stage: 12, label: "FFN RMSNorm" },
  { stage: 13, label: "Gate" },
  { stage: 14, label: "Up" },
  { stage: 15, label: "SwiGLU" },
  { stage: 16, label: "Down" },
  { stage: 17, label: "Block output" },
];

export type ModelGraph = {
  nodes: ModelNode[];
  edges: ModelEdge[];
};

export function buildModelGraph(): ModelGraph {
  const nodes: ModelNode[] = [];
  const edges: ModelEdge[] = [];
  const add = (n: ModelNode) => nodes.push(n);
  const link = (from: string, to: string, role: ModelEdge["role"] = "tensor") =>
    edges.push({ id: `${from}->${to}`, from, to, role });

  add({ id: "input", parentId: null, kind: "group", label: "Input", minLod: 0 });
  add({ id: "input/text", parentId: "input", kind: "stage", label: "Text", minLod: 1 });
  add({ id: "input/tokenizer", parentId: "input", kind: "stage", label: "Tokenizer", minLod: 1 });
  add({ id: "input/ids", parentId: "input", kind: "stage", label: "Token IDs", minLod: 1 });
  add({ id: "embedding", parentId: null, kind: "group", label: "Embedding lookup", minLod: 0 });
  add({ id: "embedding/table", parentId: "embedding", kind: "weight", label: "Shared W_embed / W_cls", minLod: 1 });

  for (let L = 0; L < 5; L++) {
    const gid = `block/${L}`;
    add({ id: gid, parentId: null, kind: "group", label: `Block L${L}`, layer: L, minLod: 0 });
    for (const s of BLOCK_STAGES) {
      add({
        id: `${gid}/${s.stage}`,
        parentId: gid,
        kind: "stage",
        label: s.label,
        layer: L,
        stage: s.stage,
        minLod: s.stage <= 1 || s.stage >= 16 ? 1 : 2,
      });
    }
    if (L > 0) link(`block/${L - 1}/17`, `${gid}/0`, "tensor");
    const p = (a: number, b: number, role: ModelEdge["role"] = "tensor") => link(`${gid}/${a}`, `${gid}/${b}`, role);
    p(0, 1);
    p(0, 11, "branch");
    p(1, 2);
    p(1, 3);
    p(1, 4);
    p(2, 5);
    p(3, 6);
    p(5, 7);
    p(6, 7);
    p(7, 8);
    p(4, 9, "branch");
    p(8, 9);
    p(9, 10);
    p(10, 11);
    p(11, 12, "residual");
    p(12, 13);
    p(12, 14);
    p(13, 15);
    p(14, 15);
    p(15, 16);
    p(16, 17);
    p(11, 17, "branch");
  }

  add({ id: "output", parentId: null, kind: "group", label: "Output head", minLod: 0 });
  add({ id: "output/final_rms", parentId: "output", kind: "stage", label: "Final RMSNorm", stage: 18, minLod: 1 });
  add({ id: "output/projection", parentId: "output", kind: "weight", label: "Projection (shared)", minLod: 1 });
  add({ id: "output/logits", parentId: "output", kind: "stage", label: "Logits", stage: 19, minLod: 1 });
  add({ id: "output/softmax", parentId: "output", kind: "stage", label: "Softmax", minLod: 1 });
  add({ id: "output/prediction", parentId: "output", kind: "stage", label: "Prediction", minLod: 1 });

  link("input/text", "input/tokenizer", "tensor");
  link("input/tokenizer", "input/ids", "tensor");
  link("input/ids", "embedding/table", "tensor");
  link("embedding/table", "block/0/0", "tensor");
  link("embedding", "block/0", "tensor");
  link("block/4/17", "output/final_rms", "tensor");
  link("output/final_rms", "output/projection", "tensor");
  link("output/projection", "output/logits", "tensor");
  link("output/logits", "output/softmax", "tensor");
  link("output/softmax", "output/prediction", "tensor");

  return { nodes, edges };
}

export function nodeById(graph: ModelGraph, id: string): ModelNode | undefined {
  return graph.nodes.find((n) => n.id === id);
}

export function graphNeighbors(graph: ModelGraph, nodeId: string): { inputs: ModelEdge[]; outputs: ModelEdge[] } {
  const inputs = graph.edges.filter((e) => e.to === nodeId);
  const outputs = graph.edges.filter((e) => e.from === nodeId);
  return { inputs, outputs };
}

export function nodesForLod(graph: ModelGraph, lod: 0 | 1 | 2, expandedBlock: number | null): ModelNode[] {
  return graph.nodes.filter((n) => {
    if (lod === 0) return n.minLod === 0 && n.parentId === null;
    if (lod === 1) {
      if (n.kind === "stage" && n.layer !== undefined) return false;
      return (
        n.minLod <= 1 &&
        (n.layer === undefined || expandedBlock === null || (n.kind === "group" && n.layer === expandedBlock))
      );
    }
    if (expandedBlock === null) return false;
    return n.layer === expandedBlock && n.kind === "stage";
  });
}