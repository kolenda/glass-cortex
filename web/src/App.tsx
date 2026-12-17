import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CompareResponse, WorkerOut } from "./worker/types";
import InferenceWorker from "./worker/inference.worker?worker";
import {
  GlassScene,
  selectionSensitivity,
  type DataSide,
  type SceneSelection,
  type ViewMode,
} from "./scene/GlassScene";
import { FiberBenchmarkScene } from "./scene/FiberBenchmarkScene";
import { RenderDebugPanel } from "./render/DebugPanel";
import { RenderStatsOverlay } from "./render/RenderStatsOverlay";
import { TokenStrip } from "./inspection/TokenStrip";
import { useInspection } from "./inspection/useInspection";
import { useOperationInspect } from "./inspection/useOperationInspect";
import type { PositionSnapshot } from "./inspection/types";
import { ComponentInspector } from "./inspection/ComponentInspector";
import { buildModelGraph, nodeById, type ModelNode } from "./inspection/modelGraph";
import { ExplorerGraph, explorerBreadcrumbs } from "./scene/ExplorerGraph";
import { navExpandNode } from "./scene/useExplorerNavigation";
import { explorerViewCamera } from "./scene/explorerZoom";
import type { ExplorerDetailPath } from "./scene/explorerNavTypes";
import {
  GC_WEIGHT_W1,
  GC_WEIGHT_W2,
  GC_WEIGHT_W3,
  GC_WEIGHT_WK,
  GC_WEIGHT_WO,
  GC_WEIGHT_WQ,
  GC_WEIGHT_WV,
} from "./inspection/types";

const STAGE_WEIGHT_TILE: Record<number, { weightId: number; rows: number; cols: number }> = {
  2: { weightId: GC_WEIGHT_WQ, rows: 64, cols: 64 },
  3: { weightId: GC_WEIGHT_WK, rows: 32, cols: 64 },
  4: { weightId: GC_WEIGHT_WV, rows: 32, cols: 64 },
  10: { weightId: GC_WEIGHT_WO, rows: 64, cols: 64 },
  13: { weightId: GC_WEIGHT_W1, rows: 172, cols: 64 },
  14: { weightId: GC_WEIGHT_W3, rows: 172, cols: 64 },
  16: { weightId: GC_WEIGHT_W2, rows: 64, cols: 172 },
};

const DEFAULT_A = "Once upon a time there was a little dog.";
const DEFAULT_B = "Once upon a time there was a little cat.";

type SideResult = NonNullable<CompareResponse["a"]>;

function RankRow({
  label,
  value,
  max,
  tone,
}: {
  label: string;
  value: number;
  max: number;
  tone: "cyan" | "amber";
}) {
  const w = max > 0 ? (Math.abs(value) / max) * 100 : 0;
  return (
    <div className={`rank-row ${tone}`}>
      <span className="rank-label">{label}</span>
      <div className="rank-track">
        <div className="rank-fill" style={{ width: `${w}%` }} />
      </div>
      <span className="rank-val">{value.toFixed(4)}</span>
    </div>
  );
}

export function App() {
  const bench = useMemo(() => {
    const q = new URLSearchParams(window.location.search);
    const raw = q.get("bench");
    if (!raw) return null;
    const count = Number(raw);
    if (!Number.isFinite(count) || count <= 0) return null;
    return { count, orbit: q.get("orbit") === "1" };
  }, []);

  const [promptA, setPromptA] = useState(DEFAULT_A);
  const [promptB, setPromptB] = useState(DEFAULT_B);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [maxSeq, setMaxSeq] = useState(512);
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [snapA, setSnapA] = useState<PositionSnapshot | null>(null);
  const [snapB, setSnapB] = useState<PositionSnapshot | null>(null);
  const [explorerLod, setExplorerLod] = useState<0 | 1 | 2>(0);
  const [explorerBlock, setExplorerBlock] = useState<number | null>(null);
  const [explorerNodeId, setExplorerNodeId] = useState<string | null>(null);
  const [explorerHead, setExplorerHead] = useState(2);
  const [explorerFitToken, setExplorerFitToken] = useState(0);
  const [explorerDetail, setExplorerDetail] = useState<ExplorerDetailPath | null>(null);
  useEffect(() => {
    (window as unknown as { __gcExplorerDetail?: ExplorerDetailPath | null }).__gcExplorerDetail = explorerDetail;
  }, [explorerDetail]);
  const [matrixPickedFlat, setMatrixPickedFlat] = useState<number | null>(null);
  const [matrixWeightA, setMatrixWeightA] = useState<Float32Array | null>(null);
  const [matrixWeightB, setMatrixWeightB] = useState<Float32Array | null>(null);
  const [matrixWeightShape, setMatrixWeightShape] = useState<{ rows: number; cols: number } | null>(null);
  const explorerNavStack = useRef<
    {
      lod: 0 | 1 | 2;
      block: number | null;
      nodeId: string | null;
      head: number;
      detail: ExplorerDetailPath | null;
      camera: { position: [number, number, number]; target: [number, number, number] } | null;
    }[]
  >([]);
  const [viewMode, setViewMode] = useState<ViewMode>("fibers");
  const [dataSide, setDataSide] = useState<DataSide>("A");
  const [topK, setTopK] = useState(8);
  const [adjacentOnly, setAdjacentOnly] = useState(true);
  const [minAbs, setMinAbs] = useState(0);
  const [attLayer, setAttLayer] = useState(4);
  const [attHead, setAttHead] = useState(2);
  const [selection, setSelection] = useState<SceneSelection>(null);
  const [cameraReset, setCameraReset] = useState(0);
  const resetCamera = useCallback(() => {
    setCameraReset((c) => c + 1);
    if (viewModeRef.current === "explorer") setExplorerFitToken((t) => t + 1);
  }, []);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [fiberAnimate, setFiberAnimate] = useState(
    () => !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  const [debugOpen, setDebugOpen] = useState(
    () => new URLSearchParams(window.location.search).get("debug") === "1",
  );
  const runIdRef = useRef(0);
  const reqId = useRef(0);
  const workerRef = useRef<Worker | null>(null);
  const viewModeRef = useRef(viewMode);
  viewModeRef.current = viewMode;

  const explorerBack = useCallback(() => {
    if (explorerDetail) {
      const prev = explorerNavStack.current.pop();
      setExplorerDetail(prev?.detail ?? null);
      setMatrixPickedFlat(null);
      if (prev?.camera) explorerViewCamera.restore = prev.camera;
      setExplorerFitToken((t) => t + 1);
      return;
    }
    const prev = explorerNavStack.current.pop();
    if (!prev) {
      setExplorerNodeId(null);
      return;
    }
    setExplorerLod(prev.lod);
    setExplorerBlock(prev.block);
    setExplorerNodeId(prev.nodeId);
    setExplorerHead(prev.head);
    setExplorerDetail(prev.detail);
    setMatrixPickedFlat(null);
    setExplorerFitToken((t) => t + 1);
  }, [explorerDetail]);

  const onExplorerSelect = useCallback((node: ModelNode | null) => {
    setExplorerNodeId(node?.id ?? null);
    if (node?.layer !== undefined && node.stage === 8) setAttLayer(node.layer);
  }, []);

  const onExplorerExpand = useCallback(
    (node: ModelNode) => {
      explorerNavStack.current.push({
        lod: explorerLod,
        block: explorerBlock,
        nodeId: explorerNodeId,
        head: explorerHead,
        detail: explorerDetail,
        camera: explorerViewCamera.current,
      });
      const nav = navExpandNode(node, explorerLod);
      setExplorerLod(nav.lod);
      setExplorerBlock(nav.expandedBlock);
      setExplorerNodeId(node.id);
      if (node.layer !== undefined) setAttLayer(node.layer);
      if (node.stage === 8) setExplorerHead(2);
      setExplorerFitToken((t) => t + 1);
    },
    [explorerLod, explorerBlock, explorerNodeId, explorerHead, explorerDetail],
  );

  useEffect(() => {
    if (viewMode === "explorer") setExplorerFitToken((t) => t + 1);
  }, [explorerLod, explorerBlock, viewMode]);

  const explorerSelected = useMemo(() => {
    if (!explorerNodeId) return null;
    return nodeById(buildModelGraph(), explorerNodeId) ?? null;
  }, [explorerNodeId]);

  const explorerCrumbs = useMemo(
    () => explorerBreadcrumbs(explorerLod, explorerBlock, explorerNodeId, explorerDetail),
    [explorerLod, explorerBlock, explorerNodeId, explorerDetail],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      const typing = tag === "INPUT" || tag === "TEXTAREA";
      if (e.key === "Escape") {
        if (viewMode === "explorer") explorerBack();
        else setSelection(null);
      }
      if (e.key === "F2") {
        e.preventDefault();
        setDebugOpen((v) => !v);
      }
      if (!typing && e.altKey && e.key === "ArrowLeft" && viewMode === "explorer") {
        e.preventDefault();
        explorerBack();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [viewMode, explorerBack]);

  useEffect(() => {
    const w = new InferenceWorker();
    workerRef.current = w;
    w.onmessage = (ev: MessageEvent<WorkerOut>) => {
      const msg = ev.data;
      if (msg.type === "ready") {
        setMaxSeq(msg.maxSeqLen);
        setLoading(false);
        return;
      }
      if (msg.type === "progress") {
        setProgress(msg.message);
        return;
      }
      if (msg.type === "sensitivityProgress") {
        if (msg.runId === runIdRef.current) setProgress(msg.message);
        return;
      }
      if (msg.type === "sensitivityDone") {
        if (msg.runId !== runIdRef.current) return;
        if (!msg.ok) {
          if (msg.error !== "cancelled") setError(msg.error ?? "fibers failed");
          return;
        }
        setResult((prev) => {
          if (!prev?.ok || !prev.a || !prev.b || !msg.sensitivityA || !msg.sensitivityB) return prev;
          const next = {
            ...prev,
            a: { ...prev.a, sensitivity: msg.sensitivityA },
            b: { ...prev.b, sensitivity: msg.sensitivityB },
            sensitivityReady: true,
            timingFibersMs: msg.timingMs,
          };
          (window as unknown as { __gcLast?: CompareResponse }).__gcLast = next;
          return next;
        });
        setProgress(null);
        return;
      }
      if (msg.type === "error") {
        setError(msg.message);
        setRunning(false);
        return;
      }
      if (msg.type === "compare") {
        setRunning(false);
        setProgress(null);
        if (!msg.ok) {
          if (msg.error !== "cancelled") setError(msg.error ?? "comparison failed");
          setResult(null);
          return;
        }
        setError(null);
        setResult(msg);
        setSnapA(msg.snapshotA ?? null);
        setSnapB(msg.snapshotB ?? null);
        (window as unknown as { __gcLast?: CompareResponse }).__gcLast = msg;
        if (viewModeRef.current === "fibers" && msg.a && msg.b && workerRef.current) {
          const positionA = msg.positionA ?? msg.a.ids.length - 1;
          const positionB = msg.positionB ?? msg.b.ids.length - 1;
          workerRef.current.postMessage({
            type: "computeFibers",
            runId: msg.runId,
            positionA,
            positionB,
          });
        }
      }
    };
    w.postMessage({ type: "init", requestId: ++reqId.current });
    return () => w.terminate();
  }, []);

  const { positionA, positionB, pickToken, resetPositions } = useInspection(result);
  const runIdForInspect = result?.ok ? result.runId : 0;
  const { trace: operationTrace, loading: operationLoading, error: operationError, explain: explainOperation, clear: clearOperationTrace } =
    useOperationInspect(workerRef.current, runIdForInspect);
  const [traceTermIndex, setTraceTermIndex] = useState<number | undefined>(undefined);

  const explainPickedValue = useCallback(
    (outputIndex: number, inputIndex?: number) => {
      const node = explorerSelected;
      if (!node || node.layer === undefined || node.stage === undefined || !result?.ok) return;
      const sessionId = dataSide === "B" ? result.sessionIdB : result.sessionIdA;
      if (sessionId == null) return;
      const position = dataSide === "B" ? positionB : positionA;
      explainOperation({
        sessionId,
        position,
        layer: node.layer,
        stage: node.stage,
        outputIndex,
        side: dataSide === "B" ? "B" : "A",
      });
      const spec = STAGE_WEIGHT_TILE[node.stage];
      explorerNavStack.current.push({
        lod: explorerLod,
        block: explorerBlock,
        nodeId: explorerNodeId,
        head: explorerHead,
        detail: explorerDetail,
        camera: explorerViewCamera.current,
      });
      setExplorerDetail({
        mode: "operation",
        ownerId: node.id,
        outputIndex,
        termIndex: inputIndex,
        tensor: { layer: node.layer, stage: node.stage, index: outputIndex },
        rows: spec?.cols ?? 64,
        cols: 1,
      });
      setTraceTermIndex(inputIndex);
      setExplorerFitToken((t) => t + 1);
    },
    [explorerSelected, result, dataSide, positionA, positionB, explainOperation, explorerLod, explorerBlock, explorerNodeId, explorerHead, explorerDetail],
  );

  const openMatrixDetail = useCallback(() => {
    const node = explorerSelected;
    if (!node?.id || node.layer === undefined || node.stage === undefined) return;
    explorerNavStack.current.push({
      lod: explorerLod,
      block: explorerBlock,
      nodeId: explorerNodeId,
      head: explorerHead,
      detail: explorerDetail,
      camera: explorerViewCamera.current,
    });
    const stage = node.stage;
    const spec = STAGE_WEIGHT_TILE[stage];
    setExplorerDetail({
      mode: "matrix",
      ownerId: node.id,
      tensor: { layer: node.layer, stage },
      attHead: explorerHead,
      matrixSource: stage in STAGE_WEIGHT_TILE ? "weight" : "activation",
      rows: spec?.rows ?? 64,
      cols: spec?.cols ?? 64,
    });
    setMatrixPickedFlat(null);
    setTraceTermIndex(undefined);
    clearOperationTrace();
    setExplorerFitToken((t) => t + 1);
  }, [explorerSelected, explorerLod, explorerBlock, explorerNodeId, explorerHead, explorerDetail, clearOperationTrace]);

  useEffect(() => {
    setExplorerDetail(null);
    setMatrixPickedFlat(null);
    setMatrixWeightA(null);
    setMatrixWeightB(null);
    setMatrixWeightShape(null);
  }, [result?.runId]);

  useEffect(() => {
    if (!explorerDetail?.tensor || explorerDetail.matrixSource !== "weight" || !workerRef.current || !result?.ok) {
      setMatrixWeightA(null);
      setMatrixWeightB(null);
      setMatrixWeightShape(null);
      return;
    }
    const spec = STAGE_WEIGHT_TILE[explorerDetail.tensor.stage];
    if (!spec) return;
    const w = workerRef.current;
  const layer = explorerDetail.tensor.layer;
  const loadSide = (sessionId: number | null | undefined, runId: number, setValues: (v: Float32Array | null) => void) => {
      if (sessionId == null) {
        setValues(null);
        return;
      }
      const requestId = ++reqId.current;
      const onMsg = (ev: MessageEvent<WorkerOut>) => {
        const m = ev.data;
        if (m.type !== "inspectTensor" || m.requestId !== requestId) return;
        w.removeEventListener("message", onMsg);
        if (m.ok && m.data) setValues(m.data);
        else setValues(null);
      };
      w.addEventListener("message", onMsg);
      w.postMessage({
        type: "inspectTensor",
        requestId,
        runId,
        revision: 0,
        sessionId,
        position: 0,
        queryPosition: 0,
        weightId: spec.weightId,
        layer,
        r0: 0,
        r1: spec.rows,
        c0: 0,
        c1: spec.cols,
      });
    };
    setMatrixWeightShape({ rows: spec.rows, cols: spec.cols });
    loadSide(result.sessionIdA, result.runId, setMatrixWeightA);
    loadSide(result.sessionIdB, result.runId, setMatrixWeightB);
  }, [explorerDetail, result?.ok, result?.runId, result?.sessionIdA, result?.sessionIdB]);

  useEffect(() => {
    if (!result?.ok || !workerRef.current || result.sessionIdA == null) return;
    const w = workerRef.current;
    const requestId = ++reqId.current;
    const onMsg = (ev: MessageEvent<WorkerOut>) => {
      const m = ev.data;
      if (m.type !== "capturePosition" || m.requestId !== requestId) return;
      if (m.ok && m.snapshot) setSnapA(m.snapshot);
      w.removeEventListener("message", onMsg);
    };
    w.addEventListener("message", onMsg);
    w.postMessage({
      type: "capturePosition",
      requestId,
      runId: result.runId,
      sessionId: result.sessionIdA,
      position: positionA,
    });
  }, [positionA, result?.ok, result?.runId, result?.sessionIdA]);

  useEffect(() => {
    if (!result?.ok || !workerRef.current || result.sessionIdB == null) return;
    const w = workerRef.current;
    const requestId = ++reqId.current;
    const onMsg = (ev: MessageEvent<WorkerOut>) => {
      const m = ev.data;
      if (m.type !== "capturePosition" || m.requestId !== requestId) return;
      if (m.ok && m.snapshot) setSnapB(m.snapshot);
      w.removeEventListener("message", onMsg);
    };
    w.addEventListener("message", onMsg);
    w.postMessage({
      type: "capturePosition",
      requestId,
      runId: result.runId,
      sessionId: result.sessionIdB,
      position: positionB,
    });
  }, [positionB, result?.ok, result?.runId, result?.sessionIdB]);

  useEffect(() => {
    const w = workerRef.current;
    if (!w) return;
    const nextId = () => ++reqId.current;
    const post = (msg: WorkerOut, expect: WorkerOut["type"]): Promise<WorkerOut> =>
      new Promise((resolve) => {
        const requestId = "requestId" in msg && msg.requestId ? msg.requestId : nextId();
        (msg as { requestId: number }).requestId = requestId;
        const onMsg = (ev: MessageEvent<WorkerOut>) => {
          const m = ev.data;
          if (m.type !== expect || ("requestId" in m && m.requestId !== requestId)) return;
          w.removeEventListener("message", onMsg);
          resolve(m);
        };
        w.addEventListener("message", onMsg);
        w.postMessage(msg);
      });

    (window as unknown as { __gcInspectHarness?: Record<string, unknown> }).__gcInspectHarness = {
      runId: () => result?.runId ?? 0,
      lastCompare: () => (window as unknown as { __gcLast?: CompareResponse }).__gcLast ?? null,
      trace: (p: {
        sessionId: number;
        position: number;
        layer: number;
        stage: number;
        outputIndex: number;
        side?: "A" | "B";
        runId?: number;
      }) =>
        post(
          {
            type: "inspectOperation",
            requestId: 0,
            runId: p.runId ?? result?.runId ?? 0,
            revision: 0,
            sessionId: p.sessionId,
            position: p.position,
            layer: p.layer,
            stage: p.stage,
            outputIndex: p.outputIndex,
            side: p.side ?? "A",
          },
          "inspectOperation",
        ).then((m) => {
          if (!m.ok || !m.trace) throw new Error(m.error ?? "inspectOperation failed");
          return m.trace;
        }),
      capture: (p: { sessionId: number; position: number; runId?: number }) =>
        post(
          {
            type: "capturePosition",
            requestId: 0,
            runId: p.runId ?? result?.runId ?? 0,
            sessionId: p.sessionId,
            position: p.position,
          },
          "capturePosition",
        ).then((m) => {
          if (!m.ok || !m.snapshot) throw new Error(m.error ?? "capture failed");
          return m.snapshot;
        }),
      readWeight: (p: {
        weightId: number;
        layer?: number;
        r0: number;
        r1: number;
        c0: number;
        c1: number;
        sessionId: number;
        runId?: number;
      }) =>
        post(
          {
            type: "inspectTensor",
            requestId: 0,
            runId: p.runId ?? result?.runId ?? 0,
            revision: 0,
            sessionId: p.sessionId,
            position: 0,
            queryPosition: 0,
            weightId: p.weightId,
            layer: p.layer ?? 0,
            r0: p.r0,
            r1: p.r1,
            c0: p.c0,
            c1: p.c1,
          },
          "inspectTensor",
        ).then((m) => {
          if (!m.ok || !m.data) throw new Error(m.error ?? "readWeight failed");
          return { rows: m.rows ?? 0, cols: m.cols ?? 0, data: m.data };
        }),
      readKv: (p: {
        sessionId: number;
        layer: number;
        kind: "K" | "V";
        kvHead: number;
        t0: number;
        t1: number;
        queryPosition: number;
        runId?: number;
      }) =>
        post(
          {
            type: "inspectTensor",
            requestId: 0,
            runId: p.runId ?? result?.runId ?? 0,
            revision: 0,
            sessionId: p.sessionId,
            position: p.queryPosition,
            queryPosition: p.queryPosition,
            layer: p.layer,
            kvKind: p.kind,
            kvHead: p.kvHead,
            t0: p.t0,
            t1: p.t1,
          },
          "inspectTensor",
        ).then((m) => {
          if (!m.ok || !m.data) throw new Error(m.error ?? "readKv failed");
          return m.data;
        }),
      runOperationsVerify: (runId?: number) =>
        post(
          {
            type: "runOperationsVerify",
            requestId: 0,
            runId: runId ?? result?.runId ?? 0,
          },
          "runOperationsVerify",
        ).then((m) => {
          if (m.type !== "runOperationsVerify") throw new Error("unexpected worker response");
          if (!m.report && m.error) throw new Error(m.error);
          return m.report!;
        }),
    };
    return () => {
      delete (window as unknown as { __gcInspectHarness?: unknown }).__gcInspectHarness;
    };
  }, [result?.runId]);

  const pair = useMemo(() => {
    if (!result?.ok || !result.a || !result.b) return null;
    return { a: result.a, b: result.b };
  }, [result]);

  const sensView = useMemo(() => {
    if (!pair) return null;
    if (dataSide === "A") return pair.a.sensitivity;
    if (dataSide === "B") return pair.b.sensitivity;
    const d = new Float32Array(pair.a.sensitivity.length);
    for (let i = 0; i < d.length; i++) d[i] = pair.b.sensitivity[i] - pair.a.sensitivity[i];
    return d;
  }, [pair, dataSide]);

  const selDetail = useMemo(() => {
    if (!pair || !selection || !sensView) return null;
    const { incoming, outgoing } = selectionSensitivity(sensView, selection);
    const la = selection.layer;
    const d = selection.dim;
    const xA = pair.a.blockOutputs[la * pair.a.dim + d];
    const xB = pair.b.blockOutputs[la * pair.b.dim + d];
    return { incoming, outgoing, xA, xB, dx: xB - xA };
  }, [pair, selection, sensView]);

  const runCompare = useCallback(() => {
    if (!workerRef.current) return;
    setRunning(true);
    setError(null);
    setProgress("Starting…");
    const runId = ++runIdRef.current;
    workerRef.current.postMessage({
      type: "compare",
      requestId: ++reqId.current,
      runId,
      promptA,
      promptB,
    });
  }, [promptA, promptB]);

  useEffect(() => {
    if (viewMode !== "fibers" || !result?.ok || !result.a || !result.b || !workerRef.current) return;
    const baseA = result.positionA ?? result.a.ids.length - 1;
    const baseB = result.positionB ?? result.b.ids.length - 1;
    if (positionA === baseA && positionB === baseB) return;
    const t = setTimeout(() => {
      setResult((p) => (p ? { ...p, sensitivityReady: false } : p));
      workerRef.current?.postMessage({
        type: "computeFibers",
        runId: result.runId,
        positionA,
        positionB,
      });
    }, 150);
    return () => clearTimeout(t);
  }, [positionA, positionB, viewMode, result?.ok, result?.runId, result?.positionA, result?.positionB, result?.a, result?.b]);

  const reset = useCallback(() => {
    setPromptA(DEFAULT_A);
    setPromptB(DEFAULT_B);
    setResult(null);
    setError(null);
    setSelection(null);
    resetPositions();
    setAttHead(2);
    setAttLayer(4);
    setCameraReset((x) => x + 1);
  }, [resetPositions]);

  if (bench) {
    return (
      <main className="scene-stage full">
        <FiberBenchmarkScene count={bench.count} orbit={bench.orbit} />
      </main>
    );
  }

  const inMax = selDetail
    ? Math.max(...selDetail.incoming.slice(0, 8).map((e) => Math.abs(e.s)), 1e-8)
    : 1;
  const outMax = selDetail
    ? Math.max(...selDetail.outgoing.slice(0, 8).map((e) => Math.abs(e.s)), 1e-8)
    : 1;

  return (
    <>
    <div className="gc-shell">
      <header className="gc-header">
        <div className="gc-brand">
          <span className="gc-logo" aria-hidden />
          <span className="gc-name">GlassCortex</span>
        </div>
        <nav className="gc-tabs" aria-label="View mode">
          <button
            type="button"
            className={viewMode === "fibers" ? "active" : ""}
            onClick={() => setViewMode("fibers")}
          >
            Fibers
          </button>
          <button
            type="button"
            className={viewMode === "attention" ? "active" : ""}
            onClick={() => setViewMode("attention")}
          >
            Attention
          </button>
          <button
            type="button"
            className={viewMode === "explorer" ? "active" : ""}
            onClick={() => setViewMode("explorer")}
          >
            Explorer
          </button>
        </nav>
        <span className="gc-status">
          <span className="gc-dot" />
          Stories260K
        </span>
      </header>

      <div className="gc-prompt-bar">
        <div className="gc-prompt gc-prompt-a">
          <input
            id="prompt-a"
            className="gc-prompt-input"
            value={promptA}
            onChange={(e) => setPromptA(e.target.value)}
            aria-label="Prompt A"
          />
        </div>
        <div className="gc-prompt gc-prompt-b">
          <input
            id="prompt-b"
            className="gc-prompt-input"
            value={promptB}
            onChange={(e) => setPromptB(e.target.value)}
            aria-label="Prompt B"
          />
        </div>
        <div className="gc-prompt-actions">
          <button type="button" className="primary" disabled={loading || running} onClick={runCompare}>
            {running ? "Running…" : "Run"}
          </button>
          <button type="button" disabled={running} onClick={() => { setPromptA(promptB); setPromptB(promptA); }}>
            Swap
          </button>
          <button type="button" disabled={running} onClick={reset}>
            Reset
          </button>
          {running ? (
            <button type="button" onClick={() => workerRef.current?.postMessage({ type: "cancel", runId: runIdRef.current })}>
              Cancel
            </button>
          ) : null}
        </div>
      </div>

      <div className="gc-subhead">
        {pair ? (
          <div className="gc-token-bars">
            <TokenStrip
              side="A"
              labels={pair.a.tokenLabels}
              ids={pair.a.ids}
              position={positionA}
              onPick={(i) => pickToken("A", i)}
            />
            <TokenStrip
              side="B"
              labels={pair.b.tokenLabels}
              ids={pair.b.ids}
              position={positionB}
              onPick={(i) => pickToken("B", i)}
            />
          </div>
        ) : null}
        {progress ? <p className="gc-progress">{progress}</p> : null}
        {error ? <p className="gc-error">{error}</p> : null}
        {loading ? <p className="gc-progress">Loading WASM…</p> : null}
      </div>

      <main className={`gc-main${viewMode === "explorer" ? " gc-main-explorer" : ""}`}>
        {viewMode === "explorer" ? (
          <div className="gc-explorer-shell">
            <aside className="gc-explorer-nav-col" aria-label="Explorer tree">
              <ExplorerGraph
                lod={explorerLod}
                expandedBlock={explorerBlock}
                selectedNodeId={explorerNodeId}
                breadcrumbs={explorerCrumbs}
                onLodChange={setExplorerLod}
                onExpandedBlockChange={setExplorerBlock}
                onSelectNode={(n) => {
                  onExplorerSelect(n);
                }}
                onExpandNode={onExplorerExpand}
                onBack={explorerBack}
              />
            </aside>
            <section className="scene-stage" aria-label="Explorer 3D">
              <GlassScene
                sideA={pair?.a ?? null}
                sideB={pair?.b ?? null}
                dataSide={dataSide}
                viewMode="fibers"
                explorer={{
                  lod: explorerLod,
                  expandedLayer: explorerBlock,
                  onLodChange: setExplorerLod,
                  selectedNodeId: explorerNodeId,
                  onSelectNode: onExplorerSelect,
                  onExpandNode: onExplorerExpand,
                  fitToken: explorerFitToken,
                  detail: explorerDetail,
                  operationTrace,
                  snapA,
                  snapB,
                  inspectPositionA: positionA,
                  inspectPositionB: positionB,
                  matrixPickedFlat,
                  onMatrixPick: (flat) => {
                    setMatrixPickedFlat(flat);
                  },
                  onPickTerm: (i) => {
                    setTraceTermIndex(i);
                    setExplorerDetail((d) => (d?.mode === "operation" ? { ...d, termIndex: i } : d));
                  },
                  matrixWeightA,
                  matrixWeightB,
                  matrixWeightShape,
                }}
                attentionLayer={attLayer}
                attentionHead={explorerHead}
                selection={null}
                onSelect={() => {}}
                topK={topK}
                adjacentOnly={adjacentOnly}
                minAbs={minAbs}
                fiberAnimate={false}
                cameraResetToken={cameraReset}
              />
            </section>
            <aside className="gc-explorer-inspector-col" aria-label="Component inspector">
              <ComponentInspector
                nodeId={explorerNodeId}
                nodeLabel={explorerSelected?.label ?? "Model"}
                layer={explorerSelected?.layer}
                stage={explorerSelected?.stage}
                head={explorerSelected?.stage === 8 ? explorerHead : -1}
                side={dataSide === "B" ? "B" : "A"}
                dataSide={dataSide}
                position={positionA}
                positionOther={positionB}
                snap={snapA}
                snapOther={snapB}
                onNavigateNode={(id) => {
                  const n = nodeById(buildModelGraph(), id);
                  if (n) onExplorerSelect(n);
                }}
                onPickToken={pickToken}
                onHeadChange={(h) => {
                  setExplorerHead(h);
                  setAttHead(h);
                }}
                onExplainIndex={explainPickedValue}
                onOpenMatrix={openMatrixDetail}
                matrixPickedFlat={matrixPickedFlat}
                matrixShape={matrixWeightShape}
                matrixValues={matrixWeightA}
                operationTrace={operationTrace}
                operationLoading={operationLoading}
                operationError={operationError}
                traceTermIndex={traceTermIndex}
                onTraceTermIndex={(i) => {
                  setTraceTermIndex(i);
                  setExplorerDetail((d) => (d?.mode === "operation" ? { ...d, termIndex: i } : d));
                }}
              />
            </aside>
          </div>
        ) : (
        <>
        <section className="scene-stage" aria-label="3D view">
          <GlassScene
            sideA={pair?.a ?? null}
            sideB={pair?.b ?? null}
            dataSide={dataSide}
            viewMode={viewMode}
            attentionLayer={attLayer}
            attentionHead={attHead}
            selection={selection}
            onSelect={setSelection}
            topK={topK}
            adjacentOnly={adjacentOnly}
            minAbs={minAbs}
            fiberAnimate={fiberAnimate}
            cameraResetToken={cameraReset}
          />
        </section>

        <aside className="gc-inspector" aria-label="Inspector">
          <div className="gc-inspector-head">
            <span className="gc-inspector-title">INSPECTOR</span>
            {selection ? (
              <span className="gc-inspector-crumb">
                L{selection.layer} / Dim {selection.dim}
              </span>
            ) : null}
          </div>
          {selection && selDetail ? (
            <>
              <p className="gc-inspector-meta">
                x(A)={selDetail.xA.toFixed(4)} · x(B)={selDetail.xB.toFixed(4)} · Δx={selDetail.dx.toFixed(4)}
              </p>
              <h4>Incoming</h4>
              {selDetail.incoming.slice(0, 8).map((e) => (
                <RankRow
                  key={`in-${e.L}-${e.i}`}
                  label={`L${e.L} : ${e.i}`}
                  value={e.s}
                  max={inMax}
                  tone="cyan"
                />
              ))}
              <h4>Outgoing</h4>
              {selDetail.outgoing.slice(0, 8).map((e) => (
                <RankRow
                  key={`out-${e.L}-${e.j}`}
                  label={`L${e.L} : ${e.j}`}
                  value={e.s}
                  max={outMax}
                  tone="amber"
                />
              ))}
            </>
          ) : pair ? (
            <div className="gc-inspector-empty">
              <p className="gc-inspector-meta">Click a point on the scene or pick L / dim below.</p>
              <h4>Top-5 next (A)</h4>
              <ol className="gc-ol">
                {pair.a.top5.map((t) => (
                  <li key={t.id}>
                    {JSON.stringify(t.label)} · {(t.prob * 100).toFixed(1)}%
                  </li>
                ))}
              </ol>
              <p className="gc-inspector-meta">Max seq {maxSeq} tokens</p>
            </div>
          ) : (
            <p className="gc-inspector-meta">Run comparison to explore sensitivity.</p>
          )}
        </aside>
        </>
        )}
      </main>

      <footer className="gc-footer">
        <div className="gc-footer-left">
          {viewMode === "fibers" ? (
            <>
              <select
                aria-label="Layer span"
                value={adjacentOnly ? "adj" : "all"}
                onChange={(e) => setAdjacentOnly(e.target.value === "adj")}
              >
                <option value="adj">Adjacent</option>
                <option value="all">All layers</option>
              </select>
              <label className="gc-slider">
                Top {topK}
                <input
                  type="range"
                  min={1}
                  max={64}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                />
              </label>
            </>
          ) : (
            <>
              <select aria-label="Attention layer" value={attLayer} onChange={(e) => setAttLayer(Number(e.target.value))}>
                {[0, 1, 2, 3, 4].map((l) => (
                  <option key={l} value={l}>
                    L{l}
                  </option>
                ))}
              </select>
              <select aria-label="Attention head" value={attHead} onChange={(e) => setAttHead(Number(e.target.value))}>
                {pair?.a.attention.map((_, h) => (
                  <option key={h} value={h}>
                    H{h}
                  </option>
                )) ?? null}
              </select>
            </>
          )}
          <div className="gc-side-toggle">
            {(["A", "B", "diff"] as DataSide[]).map((s) => (
              <button
                key={s}
                type="button"
                className={dataSide === s ? "active" : ""}
                onClick={() => setDataSide(s)}
              >
                {s === "diff" ? "Δ" : s}
              </button>
            ))}
          </div>
          <button type="button" className="ghost" onClick={() => setShowAdvanced((v) => !v)}>
            More
          </button>
          {showAdvanced ? (
            <div className="gc-advanced">
              <label>
                |S| min {minAbs.toFixed(4)}
                <input
                  type="range"
                  min={0}
                  max={0.05}
                  step={0.001}
                  value={minAbs}
                  onChange={(e) => setMinAbs(Number(e.target.value))}
                />
              </label>
              <label className="chk">
                <input
                  type="checkbox"
                  checked={fiberAnimate}
                  onChange={(e) => setFiberAnimate(e.target.checked)}
                />
                Fiber animation
              </label>
              <select
                aria-label="Pick dimension"
                defaultValue=""
                onChange={(e) => {
                  const d = Number(e.target.value);
                  const l = Number(e.target.selectedOptions[0]?.dataset.layer);
                  if (!Number.isNaN(d) && !Number.isNaN(l)) setSelection({ layer: l, dim: d });
                  e.target.value = "";
                }}
              >
                <option value="">Jump to…</option>
                {[2].map((l) =>
                  Array.from({ length: 64 }, (_, d) => (
                    <option key={`${l}-${d}`} value={d} data-layer={l}>
                      L{l} dim {d}
                    </option>
                  )),
                )}
              </select>
            </div>
          ) : null}
        </div>
        <button type="button" className="ghost" onClick={resetCamera}>
          Reset camera
        </button>
      </footer>
    </div>
    <RenderDebugPanel
      open={debugOpen}
      onToggle={() => setDebugOpen(false)}
      onResetCamera={resetCamera}
    />
    <RenderStatsOverlay />
    </>
  );
}