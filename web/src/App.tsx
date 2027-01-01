import { ioRoute } from "./scene/ioNavigation";
import { presentationState as makePresentationState } from "./inspection/presentationState";
import { VocabularyPanel, VocabularyInspector, type VocabularyView } from "./io/VocabularyPanel";
import { VocabularyExplorerChrome } from "./io/VocabularyExplorerChrome";
import { VocabularyLabelOverlay } from "./io/VocabularyLabelOverlay";
import { InputChrome, InputInspector, useInputPanel } from "./io/InputPanel";
import { inputSource, type Accepted, type Submission } from "./io/inputSource";
import { buildVocabularyUsage, filterVocabularyEntries } from "./io/vocabularyFilter";
import { parseVocabulary, type VocabularyEntry } from "./io/vocabulary";
import { OutputChrome, OutputInspector, type OutputPanelProps } from "./io/OutputPanel";
import { outputData, outputSide, traceOperator, type OutputView } from "./io/output";
import { GC_WEIGHT_RMS_FINAL } from "./inspection/types";
import { RankingPanel } from "./io/RankingPanel";
import { rankingFromSnapshot } from "./io/ranking";
import { DistributionChrome } from "./io/DistributionChrome";
import { buildDistributionField, distributionZRange, unionZRange, type DistStage, type DistView, type DistVisualScale } from "./io/distributionField";
import { generatedFollowToken } from "./io/generatedToken";
import { EmbeddingChrome } from "./io/EmbeddingChrome";
import { EmbeddingInspector } from "./io/EmbeddingInspector";
import {
  capturedL0,
  copyEmbedRow,
  embedCacheKey,
  EMBED_ASSET_VERSION,
  EMBED_DIM,
  EMBED_MODEL_KEY,
  EMBED_VOCAB,
  EMBED_WEIGHT_ID,
  EMBED_WEIGHT_LAYER,
  maxAbsOf,
  resolvePromptPosition,
} from "./io/embedding";
import type { EmbedStation, MatrixViewMode } from "./io/embeddingLayout";
import { matrixDisplay } from "./inspection/matrixDisplay";
import { assetBaseUrl } from "./assetUrl";
import { useLayoutEffect, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent, type KeyboardEvent as ReactKeyboardEvent } from "react";
import type { CompareResponse, WorkerIn, WorkerOut } from "./worker/types";
import InferenceWorker from "./worker/inference.worker?worker";
import { createTimelineController, type TimelineController } from "./generation/timelineController";
import {
  GenerationPromptControls,
  GenerationTimeline,
  type AppShellMode,
} from "./generation/GenerationTimeline";
import { useTimelineSnapshot } from "./generation/useTimelineController";
import type { TimelineAction } from "./generation/timelineTypes";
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
import { NavigationDebugOverlay } from "./navigation/NavigationDebugOverlay";
import { NavigationDiagnosticCanvas } from "./navigation/NavigationDiagnosticCanvas";
import { installNavDiagnosticsWindowApi, navDiagnosticsStore } from "./navigation/navDiagnosticsStore";
import { useNavDiagnosticsSettings } from "./navigation/useNavDiagnosticsSettings";
import { NavigationCanvasRecorder } from "./navigation/NavigationCanvasRecorder";
import { NavigationRecorderHud } from "./navigation/NavigationRecorderHud";
import { buildSessionState } from "./navigation/navSessionState";
import { renderSettingsStore } from "./render/renderSettingsStore";
import { sceneStats } from "./render/sceneStats";
import { TokenStrip } from "./inspection/TokenStrip";
import { useInspection } from "./inspection/useInspection";
import type { PositionSnapshot } from "./inspection/types";
import { createInspectionCoordinator, type InspectionCoordinator } from "./inspection/inspectionCoordinator";
import { usePresentation } from "./inspection/usePresentation";
import { useInspectionStore } from "./inspection/useInspectionStore";
import { sceneFromFrame } from "./inspection/frameScene";
import { InspectionDataSource } from "./inspection/InspectionDataSource";
import { VisualizationLegend } from "./inspection/VisualizationLegend";
import { AttentionPresentation, attentionRowsFromSnapshots } from "./inspection/AttentionPresentation";
import type { CompareBundle } from "./inspection/inspectionCoordinator";
import { ComponentInspector, PinnedValueTable } from "./inspection/ComponentInspector";
import { buildModelGraph, nodeById, type ModelNode } from "./inspection/modelGraph";
import { ExplorerGraph, explorerBreadcrumbs } from "./scene/ExplorerGraph";
import type { SemanticCommand } from "./scene/NavigationRig";
import { DifferenceInspector } from "./inspection/DifferenceInspector";
import { LINEAR_SPECS, navigationForHit, type DiffHit, type DiffMetric } from "./inspection/differences";
import { sourceCacheKey } from "./inspection/sourceRef";
import { SENS_FLOATS } from "./sensitivity";

import { explorerViewCamera } from "./scene/explorerZoom";
import type { ExplorerDetailPath } from "./scene/explorerNavTypes";
import { globalStages, matrixOpenTarget, operationAddress, tensorPath, weightFor } from "./scene/navigationModel";
import { hasLinearMatrixOperands } from "./scene/matrixLinks";
import { traceAddress } from "./scene/navigationModel";
import { activationSlice } from "./inspection/tensorResolver";
import { componentActivationAt } from "./inspection/liveMeasures";
import type { OperationTrace } from "./inspection/operationTrace";
import { formatInspectScalar } from "./inspection/inspectFormat";
import { softmaxDistribution as navDistribution } from "./inspection/distribution";

import { installLiveGpuWindowApi } from "./scene/liveGpu";
const model = buildModelGraph();
const DEFAULT_A = "The dog runs";
const DEFAULT_B = "The cat runs";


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
  const navDiagSettings = useNavDiagnosticsSettings();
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
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [snapA, setSnapA] = useState<PositionSnapshot | null>(null);
  const [snapB, setSnapB] = useState<PositionSnapshot | null>(null);
  const [explorerLod, setExplorerLod] = useState<0 | 1 | 2>(1);
  const [explorerBlock, setExplorerBlock] = useState<number | null>(null);
  const [explorerNodeId, setExplorerNodeId] = useState<string | null>(null);
  const [explorerHead, setExplorerHead] = useState(2);
  const [explorerFitToken, setExplorerFitToken] = useState(0);
  const [explorerDetail, setExplorerDetail] = useState<ExplorerDetailPath | null>(null);
  const [pendingOperation, setPendingOperation] = useState<ExplorerDetailPath | null>(null);
  useEffect(() => {
    (window as unknown as { __gcExplorerDetail?: ExplorerDetailPath | null }).__gcExplorerDetail = explorerDetail;
  }, [explorerDetail]);
  const [matrixPickedFlat, setMatrixPickedFlat] = useState<number | null>(null);
  const [vocabulary, setVocabulary] = useState<VocabularyEntry[] | null>(null);
  const [inputOpen,setInputOpen]=useState(false);
  const pendingInput=useRef<Submission|null>(null);
  const [acceptedInput,setAcceptedInput]=useState<Accepted|null>(null);
  const [vocabularyOpen, setVocabularyOpen] = useState(false);
  const [vocabularyView, setVocabularyView] = useState<VocabularyView>({query:"",filter:"all",scroll:0,surface:"3d"});
  const [vocabularyFitToken, setVocabularyFitToken] = useState(0);
  const [vocabularyFocusId, setVocabularyFocusId] = useState<number | null>(null);
  const [vocabularySelected, setVocabularySelected] = useState<number | null>(null);
  const vocabularyRequest = useRef(0);
  const [outputView,setOutputView] = useState<OutputView|null>(null);
  const [outputDim,setOutputDim] = useState<number|null>(null);
  const [finalScales,setFinalScales] = useState<Float32Array|null>(null);
  const [outputFit,setOutputFit] = useState(0);
  const [embeddingOpen, setEmbeddingOpen] = useState(false);
  const [embeddingIdA, setEmbeddingIdA] = useState<number | null>(null);
  const [embeddingIdB, setEmbeddingIdB] = useState<number | null>(null);
  const [embeddingPosA, setEmbeddingPosA] = useState<number | null>(null);
  const [embeddingPosB, setEmbeddingPosB] = useState<number | null>(null);
  const [embeddingDim, setEmbeddingDim] = useState<number | null>(null);
  const [embeddingFitToken, setEmbeddingFitToken] = useState(0);
  const [embeddingResetToken, setEmbeddingResetToken] = useState(0);
  const [embeddingFocus, setEmbeddingFocus] = useState<EmbedStation | null>(null);
  const [embeddingMatrixMode, setEmbeddingMatrixMode] = useState<MatrixViewMode>("overview");
  const [embedMatrix, setEmbedMatrix] = useState<Float32Array | null>(null);
  const embedMatrixKey = useRef<string | null>(null);
  const embedRequest = useRef(0);
  const [rankingCandidate, setRankingCandidate] = useState<number | null>(null);
  const [rankingLimit, setRankingLimit] = useState(5);
  const [distView, setDistView] = useState<DistView>("perspective");
  const [distFitToken, setDistFitToken] = useState(0);
  const [distFocusId, setDistFocusId] = useState<number | null>(null);
  const [distVisualScale, setDistVisualScale] = useState<DistVisualScale>("linear");
  const [matrixWeightA, setMatrixWeightA] = useState<Float32Array | null>(null);
  const [matrixWeightShape, setMatrixWeightShape] = useState<{ rows: number; cols: number } | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("explorer");
  const [dataSide, setDataSide] = useState<DataSide>("A");
  const [topK, setTopK] = useState(8);
  const [adjacentOnly, setAdjacentOnly] = useState(true);
  const [minAbs, setMinAbs] = useState(0);
  const [attLayer, setAttLayer] = useState(4);
  const [attHead, setAttHead] = useState(2);
  const [selection, setSelection] = useState<SceneSelection>(null);
  const [cameraReset, setCameraReset] = useState(0);
  const resetCamera = useCallback(() => {
    setOutputFit(t=>t+1);
    setCameraReset((c) => c + 1);
    setExplorerFitToken((t) => t + 1);
    setVocabularyFitToken((t) => t + 1);
    setDistFitToken((t) => t + 1);
    setEmbeddingFitToken((t) => t + 1);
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
  const workerListenersRef = useRef(new Set<(message: Record<string, unknown>) => void>());
  const timelineRef = useRef<TimelineController | null>(null);
  const coordinatorRef = useRef<InspectionCoordinator | null>(null);
  const [timelineCtrl, setTimelineCtrl] = useState<TimelineController | null>(null);
  const [inspectionCoord, setInspectionCoord] = useState<InspectionCoordinator | null>(null);
  const timelineSnap = useTimelineSnapshot(timelineCtrl);
  const inspectionState = useInspectionStore(inspectionCoord?.store ?? null);
  const [shellMode, setShellMode] = useState<AppShellMode>("compare");
  const shellModeRef = useRef(shellMode);
  shellModeRef.current = shellMode;
  const autoCompareStarted = useRef(false);
  const compareBundleRef = useRef<CompareBundle | null>(null);
  const dispatchTimeline = useCallback((action: TimelineAction) => {
    if (
      action.type === "pause" ||
      action.type === "previous" ||
      action.type === "next" ||
      action.type === "selectNode" ||
      action.type === "beginScrub" ||
      action.type === "updateScrub" ||
      action.type === "endScrub" ||
      action.type === "followLive"
    ) {
      coordinatorRef.current?.noteManualTime();
    }
    timelineRef.current?.dispatch(action);
  }, []);

  const explorerSelected = useMemo(() => {
    if (!explorerNodeId) return null;
    return nodeById(buildModelGraph(), explorerNodeId) ?? null;
  }, [explorerNodeId]);

  useEffect(() => {
    pendingInput.current=null;setAcceptedInput(null);
    setVocabulary(null);setEmbedMatrix(null);setFinalScales(null);
    const w = new InferenceWorker();
    workerRef.current = w;
    const listeners = workerListenersRef.current;
    listeners.clear();
    const controller = createTimelineController(
      {
        post(message) {
          w.postMessage(message);
        },
        subscribe(listener) {
          listeners.add(listener);
          return () => listeners.delete(listener);
        },
        now: () => performance.now(),
        schedule(callback, delayMs) {
          const id = window.setTimeout(callback, delayMs);
          return () => window.clearTimeout(id);
        },
      },
      { vocabSize: null },
    );
    controller.dispatch({ type: "editDraft", patch: { promptA: DEFAULT_A, promptB: DEFAULT_B } });
    timelineRef.current = controller;
    setTimelineCtrl(controller);
    const coordinator = createInspectionCoordinator({
      transport: {
        post(message) {
          w.postMessage(message);
        },
        subscribe(listener) {
          listeners.add(listener);
          return () => listeners.delete(listener);
        },
        now: () => performance.now(),
        schedule(callback, delayMs) {
          const id = window.setTimeout(callback, delayMs);
          return () => window.clearTimeout(id);
        },
      },
      timeline: controller,
    });
    coordinatorRef.current = coordinator;
    setInspectionCoord(coordinator);
    (window as unknown as { __gcInspection?: { getSnapshot: () => unknown; getStats: () => unknown } }).__gcInspection = {
      getSnapshot: () => coordinator.store.getSnapshot(),
      getStats: () => coordinator.getStats(),
    };
    (window as unknown as {
      __gcTimeline?: { getSnapshot: () => unknown; listenerCount: () => number };
    }).__gcTimeline = {
      getSnapshot: () => controller.getSnapshot(),
      listenerCount: () => listeners.size,
    };
    w.onmessage = (ev: MessageEvent<WorkerOut>) => {
      const msg = ev.data;
      for (const fn of listeners) fn(msg as unknown as Record<string, unknown>);
      if (msg.type === "ready") {
        vocabularyRequest.current = ++reqId.current;
        w.postMessage({type:"vocabulary",requestId:vocabularyRequest.current,model:"stories260K",assetVersion:"tok512-v1"} satisfies WorkerIn);
        setLoading(false);
        return;
      }
      if (msg.type === "vocabulary") {
        if (msg.requestId !== vocabularyRequest.current || msg.model !== "stories260K" || msg.assetVersion !== "tok512-v1") return;
        try { setVocabulary(msg.ok && msg.data ? parseVocabulary(msg.data) : null); } catch { setVocabulary(null); }
        return;
      }
      if (msg.type === "progress") {
        setProgress(msg.message);
        return;
      }
      if (msg.type === "sensitivityProgress") {
        if (msg.runId === runIdRef.current || msg.runId === analysisRunIdRef.current) setProgress(msg.message);
        return;
      }
      if (msg.type === "sensitivityDone") {
        if (msg.runId !== runIdRef.current && msg.runId !== analysisRunIdRef.current) return;
        if (!msg.ok) {
          if (msg.error !== "cancelled") setError(msg.error ?? "fibers failed");
          setProgress(null);
          return;
        }
        const frame = displayedRef.current;
        const keyA = frame?.A.source ? `${sourceCacheKey(frame.A.source)}:fd:h=0.002:central-v1` : null;
        const keyB = frame?.B.source ? `${sourceCacheKey(frame.B.source)}:fd:h=0.002:central-v1` : null;
        const request = fdRequest.current;
        if (!request || request.run !== msg.runId || request.a !== keyA || request.b !== keyB ||
            msg.sourceKeyA !== keyA || (msg.sourceKeyB ?? null) !== keyB) return;
        fdRequest.current = null;
        liveSensRef.current = {
          keyA: keyA ?? msg.sourceKeyA ?? null,
          keyB: keyB ?? msg.sourceKeyB ?? null,
          pA: msg.pA ?? frame?.A.snapshot?.position ?? null,
          pB: msg.pB ?? frame?.B.snapshot?.position ?? null,
          A: msg.sensitivityA ?? null,
          B: msg.sensitivityB ?? null,
        };
        setLiveSensTick((n) => n + 1);
        if (!generateLiveRef.current && frame?.A.source?.kind === "compare") setResult((prev) => {
          if (!prev?.ok || !prev.a || prev.runId !== msg.runId) return prev;
          const next = {
            ...prev,
            a: msg.sensitivityA ? { ...prev.a, sensitivity: msg.sensitivityA } : prev.a,
            b: prev.b && msg.sensitivityB ? { ...prev.b, sensitivity: msg.sensitivityB } : prev.b,
            sensitivityReady: !!(msg.sensitivityA && (msg.sensitivityB || !prev.b)),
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
        const submitted=pendingInput.current;
        if(!submitted||submitted.runId!==msg.runId||submitted.requestId!==msg.requestId||workerRef.current!==w)return;
        pendingInput.current=null;
        setAcceptedInput(null);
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
        if (msg.sessionIdA != null && msg.sessionIdB != null && msg.a && msg.b) {
          const bundle: CompareBundle = {
            runId: msg.runId,
            sessionIdA: msg.sessionIdA,
            sessionIdB: msg.sessionIdB,
            positionA: msg.positionA ?? msg.a.ids.length - 1,
            positionB: msg.positionB ?? msg.b.ids.length - 1,
            snapshotA: msg.snapshotA,
            snapshotB: msg.snapshotB,
            idsA: msg.a.ids,
            idsB: msg.b.ids,
            labelsA: msg.a.tokenLabels,
            labelsB: msg.b.tokenLabels,
          };
          setAcceptedInput({...submitted,sessions:{A:msg.sessionIdA,B:msg.sessionIdB},ids:{A:msg.a.ids,B:msg.b.ids}});
          compareBundleRef.current = bundle;
          if (shellModeRef.current === "compare") {
            coordinatorRef.current?.setMode("compare");
            coordinatorRef.current?.setCompare(bundle);
          }
        }

      }
      if (msg.type === "analyzeDifferences") {
        if (msg.requestId !== diffReq.current) return;
        if (!msg.ok || !msg.report) {
          setDiffStatus(msg.error === "cancelled" ? "Ranking cancelled." : (msg.error ?? "Difference analysis failed"));
          setDiffHits([]);
          return;
        }
        setDiffHits(msg.report.hits);
        setDiffNext(msg.report.nextCursor);
        setDiffStatus(
          `${msg.report.hits.length} hits · compared ${msg.report.compared} · skipped ${msg.report.skipped} · linear pairs ${msg.report.linearPairs}`,
        );
      }
    };
    w.postMessage({ type: "init", requestId: ++reqId.current, assetBase: assetBaseUrl() });
    return () => {
      coordinator.dispose();
      coordinatorRef.current = null;
      setInspectionCoord(null);
      controller.dispose();
      timelineRef.current = null;
      setTimelineCtrl(null);
      delete (window as unknown as { __gcTimeline?: unknown }).__gcTimeline;
      delete (window as unknown as { __gcInspection?: unknown }).__gcInspection;
      listeners.clear();
      w.terminate();
    };
  }, []);

  useEffect(() => {
    installNavDiagnosticsWindowApi();
    installLiveGpuWindowApi();
  }, []);

  const { positionA, positionB, pickToken, resetPositions } = useInspection(result);
  const generateLive = shellMode === "generate" && timelineSnap.phase !== "idle" && timelineSnap.runId != null;
  const pickInspectToken = useCallback(
    (side: "A" | "B", index: number) => {
      if (generateLive) {
        const chip = timelineSnap.sides[side]?.chips.find((item) => item.position === index);
        if (chip) dispatchTimeline({ type: "selectNode", address: chip.address });
        return;
      }
      pickToken(side, index);
    },
    [dispatchTimeline, generateLive, pickToken, timelineSnap.sides],
  );
  const presentation = usePresentation(inspectionState.displayed, `${shellMode}/${timelineSnap.runId}/${timelineSnap.playback === "playing" ? "play" : timelineSnap.k}`);
  const displayed = presentation.candidate;
  const presentationState = makePresentationState(inspectionState, displayed);
  function vocabularyPromptIds(side: "A" | "B"): readonly number[] | null {
    const frame = displayed?.[side];
    const source = frame?.source;
    if (!source) return null;
    if (source.kind === "compare") return frame.prefixIds;
    const view = timelineSnap.sides[side];
    if (!view || timelineSnap.runId !== source.runId || view.branchId !== source.branchId) return null;
    const prompt = view.chips.filter(chip => chip.position < view.promptLength);
    return prompt.length === view.promptLength ? prompt.map(chip => chip.tokenId) : null;
  }
  const vocabularyIdsA = vocabularyPromptIds("A"), vocabularyIdsB = vocabularyPromptIds("B");
  const embeddingIdsA = shellMode === "compare" ? (result?.a?.ids ?? vocabularyIdsA) : vocabularyIdsA;
  const embeddingIdsB = shellMode === "compare" ? (result?.b?.ids ?? vocabularyIdsB) : vocabularyIdsB;
  const embeddingLabelsA = (shellMode === "compare" ? result?.a?.tokenLabels : null) ?? displayed?.A.prefixLabels ?? null;
  const embeddingLabelsB = (shellMode === "compare" ? result?.b?.tokenLabels : null) ?? displayed?.B.prefixLabels ?? null;
  const [distribution,setDistribution]=useState<DistStage|null>(null);
  const inputActive=inputOpen && viewMode==="explorer" && !vocabularyOpen && !embeddingOpen && !explorerDetail && !outputView;
  function submittedSource(side:"A"|"B",enabled=inputActive || (viewMode==="explorer" && explorerLod<2 && !explorerDetail)){
    const frame=displayed?.[side];
    return enabled && frame?.source?.kind===shellMode
      ?inputSource(side,frame.source,acceptedInput,timelineSnap,vocabularyRequest.current,frame.prefixIds):null;
  }
  const inputPanel=useInputPanel(submittedSource("A"),submittedSource("B"),dataSide,vocabulary,promptA,promptB,
    (target,src,index,other)=>{
      remember();setInputOpen(false);explorerViewCamera.restore=null;
      const id=src.ids[index];
      setVocabularySelected(id);
      if(target==="vocabulary"){
        setVocabularyView({query:"",filter:"all",surface:"3d",scroll:0});
        setVocabularyOpen(true);setVocabularyFitToken(t=>t+1);
      }else{
        const chosen={src,index};
        const a=src.side==="A"?chosen:other,b=src.side==="B"?chosen:other;
        setEmbeddingPosA(a?.index??null);setEmbeddingPosB(b?.index??null);
        setEmbeddingIdA(a?a.src.ids[a.index]:null);setEmbeddingIdB(b?b.src.ids[b.index]:null);
        if(!other)setDataSide(src.side);
        setEmbeddingOpen(true);setEmbeddingFitToken(t=>t+1);
      }
    },remember);
  function openInput(station=-1){
    remember();explorerViewCamera.restore=null;explorerViewCamera.suspended=null;
    setOutputView(null);setVocabularyOpen(false);setEmbeddingOpen(false);setViewMode("explorer");
    setExplorerNodeId(["input/text","input/tokenizer","input/ids"][station===4?2:station===3?1:0]);
    setExplorerLod(1);setExplorerDetail(null);setPendingOperation(null);setDiffOpen(false);
    setInputOpen(true);inputPanel.open(Math.max(0,station),submittedSource("A",true),submittedSource("B",true),station>=0);
  }
  const vocabulary3dActive = vocabularyOpen && vocabularyView.surface === "3d";
  const embedding3dActive = embeddingOpen && !vocabularyOpen;
  const distStage = distribution;
  const outputActive = !!outputView && !vocabularyOpen && !embeddingOpen && viewMode==="explorer" && !explorerDetail;
  const dist3dActive = !inputActive && !outputActive && !explorerDetail && !vocabularyOpen && !embeddingOpen && viewMode === "explorer" && distStage != null;
  const vocabUsageForFocus = useMemo(() => buildVocabularyUsage(vocabularyIdsA, vocabularyIdsB), [vocabularyIdsA, vocabularyIdsB]);
  const liveScene = sceneFromFrame(displayed);
  const useLiveFrame = generateLive || (shellMode === "compare" && !!displayed?.A.snapshot);
  const snapAView = useLiveFrame ? liveScene.snapA : snapA;
  const snapBView = useLiveFrame ? liveScene.snapB : snapB;
  const inspectPosA = useLiveFrame ? liveScene.positionA : positionA;
  const inspectPosB = useLiveFrame ? liveScene.positionB : positionB;
  const embedRowA = embedMatrix && embeddingIdA != null ? copyEmbedRow(embedMatrix, embeddingIdA) : null;
  const embedRowB = embedMatrix && embeddingIdB != null ? copyEmbedRow(embedMatrix, embeddingIdB) : null;
  const l0CapA = capturedL0(snapAView, embeddingPosA);
  const l0CapB = capturedL0(snapBView, embeddingPosB);
  const embedScaleM = Math.max(maxAbsOf(embedMatrix), maxAbsOf(embedRowA), maxAbsOf(embedRowB), 1e-6);
  const embedL0Status = dataSide === "B" ? l0CapB.status : l0CapA.status;
  const rankingA = useMemo(() => rankingFromSnapshot(snapAView), [snapAView]);
  const rankingB = useMemo(() => rankingFromSnapshot(snapBView), [snapBView]);
  const distField = useMemo(
    () => distStage
      ? buildDistributionField(distStage, dataSide, rankingA, rankingB, displayed?.deltaAvailable ?? false, rankingLimit, distVisualScale)
      : null,
    [distStage, dataSide, rankingA, rankingB, displayed?.deltaAvailable, rankingLimit, distVisualScale],
  );
  const distFitRange = useMemo(() => {
    if (!distStage) return { minZ: 0, maxZ: 0 };
    if (dataSide === "diff") return distributionZRange(distField?.heights);
    const a = buildDistributionField(distStage, "A", rankingA, rankingB, displayed?.deltaAvailable ?? false, rankingLimit, distVisualScale);
    const b = buildDistributionField(distStage, "B", rankingA, rankingB, displayed?.deltaAvailable ?? false, rankingLimit, distVisualScale);
    return unionZRange(distributionZRange(a.heights), distributionZRange(b.heights));
  }, [distStage, dataSide, distField, rankingA, rankingB, displayed?.deltaAvailable, rankingLimit, distVisualScale]);
  const generateSelectedId = useMemo(() => {
    const side = dataSide === "B" ? "B" : "A";
    return generatedFollowToken({
      shellMode,
      stage: distStage??"prediction",
      dataSide,
      inspectPos: side === "B" ? inspectPosB : inspectPosA,
      source: displayed?.[side]?.source ?? null,
      timeline: {
        runId: timelineSnap.runId,
        phase: timelineSnap.phase,
        playback: timelineSnap.playback,
        stepInFlight: timelineSnap.stepInFlight,
        side: timelineSnap.sides[side] ?? null,
      },
    });
  }, [shellMode, distStage, dataSide, inspectPosA, inspectPosB, displayed, timelineSnap]);
  const [traceTermIndex, setTraceTermIndex] = useState<number | undefined>(undefined);
  const [diffOpen, setDiffOpen] = useState(false);
  const [diffMetric, setDiffMetric] = useState<DiffMetric>("signFlip");
  const [diffScope, setDiffScope] = useState<"model" | "block" | "component" | "tensor">("model");
  const [diffRelative, setDiffRelative] = useState(false);
  const [diffCursor, setDiffCursor] = useState(0);
  const [diffNext, setDiffNext] = useState<number | undefined>();
  const [linkMode, setLinkMode] = useState<"selected" | "row" | "column" | "filtered" | "all">("selected");
  const [encoding, setEncoding] = useState<"structure" | "activations" | "weights">("activations");
  const encodingTouched = useRef(false);
  const [encodingNote, setEncodingNote] = useState("");
  const [selectedOverlay, setSceneOverlay] = useState<"none" | "temporal">("none");
  const sceneOverlay = dataSide === "diff" ? "none" : selectedOverlay;
  const presentationAddress = JSON.stringify([presentation.candidateId, viewMode, dataSide, explorerDetail?.ownerId, explorerDetail?.mode, explorerDetail?.outputIndex, explorerHead, encoding, sceneOverlay, linkMode, inputOpen, outputView, embeddingOpen, vocabularyOpen, distribution, embeddingIdA, embeddingIdB, embeddingDim, embeddingMatrixMode, outputDim, vocabularySelected, vocabularyView.surface]);
  const presentationSerial = useRef(0);
  const presentationKey = useMemo(() => `${presentationAddress.slice(0, -1)},${++presentationSerial.current}]`, [presentationAddress]);
  const presentationPending = presentation.useCommit(presentationKey);
  const presentationCovered = !!displayed && presentationPending && !!window.WebGL2RenderingContext;

  useEffect(() => {
    inspectionCoord?.setTemporalWanted(sceneOverlay === "temporal");
  }, [inspectionCoord, sceneOverlay]);
  const shellRef = useRef<HTMLDivElement>(null);
  const [treeWidth, setTreeWidth] = useState<number | null>(null);
  const [inspectorWidth, setInspectorWidth] = useState<number | null>(null);
  function resizePanel(side: "tree" | "inspector", wanted: number) {
    const shell = shellRef.current;
    if (!shell) return;
    const other = shell.querySelector<HTMLElement>(side === "tree" ? ".gc-explorer-inspector-col" : ".gc-explorer-nav-col");
    const max = Math.max(0, Math.min(640, shell.clientWidth * 0.35, shell.clientWidth - (other?.offsetWidth ?? 0) - 232));
    const min = Math.min(side === "tree" ? 160 : 200, max);
    (side === "tree" ? setTreeWidth : setInspectorWidth)(Math.round(Math.max(min, Math.min(max, wanted))));
  }
  function dividerPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    event.currentTarget.dataset.dragging = "true";
  }
  function dividerPointerMove(side: "tree" | "inspector", event: ReactPointerEvent<HTMLDivElement>) {
    if (event.currentTarget.dataset.dragging !== "true" || !shellRef.current) return;
    const rect = shellRef.current.getBoundingClientRect();
    resizePanel(side, side === "tree" ? event.clientX - rect.left : rect.right - event.clientX);
  }
  function dividerKeyDown(side: "tree" | "inspector", event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const panel = shellRef.current?.querySelector<HTMLElement>(side === "tree" ? ".gc-explorer-nav-col" : ".gc-explorer-inspector-col");
    if (!panel) return;
    const direction = event.key === "ArrowRight" ? 1 : -1;
    resizePanel(side, panel.offsetWidth + direction * (side === "tree" ? 1 : -1) * (event.shiftKey ? 40 : 10));
  }
  function divider(side: "tree" | "inspector") {
    return <div className={`gc-panel-divider gc-panel-divider-${side}`} role="separator" tabIndex={0}
      aria-orientation="vertical" aria-label={side === "tree" ? "Resize Explorer panel" : "Resize Inspector panel"}
      onPointerDown={dividerPointerDown}
      onPointerMove={(event) => dividerPointerMove(side, event)}
      onPointerUp={(event) => { delete event.currentTarget.dataset.dragging; }}
      onPointerCancel={(event) => { delete event.currentTarget.dataset.dragging; }}
      onLostPointerCapture={(event) => { delete event.currentTarget.dataset.dragging; }}
      onKeyDown={(event) => dividerKeyDown(side, event)} />;
  }
  const [hideTree, setHideTree] = useState(false);
  const [hideInspector, setHideInspector] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  const layoutRevision = renderSettingsStore.layoutRevision;
  useEffect(() => {
    const snapshot = () =>
      buildSessionState({
        viewMode,
        explorerLod,
        explorerBlock,
        explorerNodeId,
        explorerDetail,
        focusMode,
        hideTree,
        hideInspector,
        fitToken: explorerFitToken,
        layoutRevision,
        recordingName: navDiagnosticsStore.settings.recordingName,
      });
    navDiagnosticsStore.registerSessionProvider(snapshot);
    navDiagnosticsStore.setLiveSessionState(snapshot());
  }, [
    viewMode,
    explorerLod,
    explorerBlock,
    explorerNodeId,
    explorerDetail,
    focusMode,
    hideTree,
    hideInspector,
    explorerFitToken,
    layoutRevision,
    navDiagSettings.recordingName,
  ]);
  const [diffRow, setDiffRow] = useState("");
  const [diffCol, setDiffCol] = useState("");
  const diffReq = useRef(0);
  const [diffHits, setDiffHits] = useState<DiffHit[]>([]);
  const [diffConsumer, setDiffConsumer] = useState<{ layer: number; stage: number } | null>(null);
  const [diffStatus, setDiffStatus] = useState("Open Differences to rank the current positions.");
  const diffPairKey = useRef<string | null>(null);
  const analysisRunIdRef = useRef(0);
  const fdRequest = useRef<{ run: number; a: string; b: string | null } | null>(null);
  const liveSensRef = useRef<{
    keyA: string | null;
    keyB: string | null;
    pA: number | null;
    pB: number | null;
    A: Float32Array | null;
    B: Float32Array | null;
  }>({
    keyA: null,
    keyB: null,
    pA: null,
    pB: null,
    A: null,
    B: null,
  });
  const [liveSensTick, setLiveSensTick] = useState(0);
  const displayedRef = useRef(displayed);
  displayedRef.current = displayed;
  const generateLiveRef = useRef(generateLive);
  generateLiveRef.current = generateLive;

  useEffect(()=>{Object.assign(window,{__gcSelection:selection,__gcViewMode:viewMode,__gcLod:explorerLod,__gcNode:explorerNodeId,__gcCamera:()=>explorerViewCamera.current,__gcVisitCount:()=>history.current.past.length,__gcVocabSelect:setVocabularySelected,__gcVocabFocus:(id:number)=>{setVocabularySelected(id);setVocabularyFocusId(id);},__gcDistSelect:(id:number)=>{setRankingCandidate(id);setMatrixPickedFlat(id);},__gcDistFocus:(id:number)=>{setRankingCandidate(id);setMatrixPickedFlat(id);setDistFocusId(id);},__gcDistView:setDistView,__gcDistScale:setDistVisualScale,__gcRankingLimit:setRankingLimit,__gcOpenDistribution:(stage:string)=>{setVocabularyOpen(false);setEmbeddingOpen(false);setViewMode("explorer");setExplorerLod(1);setDistribution(stage==="logits"?"logit":stage as DistStage);setExplorerNodeId(`output/${stage}`);setExplorerDetail(null);setDistFitToken(t=>t+1);},__gcOpenEmbedding:()=>{setVocabularyOpen(false);setEmbeddingOpen(true);setViewMode("explorer");setExplorerDetail(null);setEmbeddingIdA(embeddingIdsA?.[inspectPosA]??null);setEmbeddingIdB(embeddingIdsB?.[inspectPosB]??null);setEmbeddingPosA(embeddingIdsA?.[inspectPosA]==null?null:inspectPosA);setEmbeddingPosB(embeddingIdsB?.[inspectPosB]==null?null:inspectPosB);setEmbeddingFitToken(t=>t+1);},__gcEmbedSelectVocab:(id:number)=>{setVocabularySelected(id);setEmbeddingIdA(id);setEmbeddingIdB(id);setEmbeddingPosA(resolvePromptPosition(embeddingIdsA,id,null,inspectPosA));setEmbeddingPosB(resolvePromptPosition(embeddingIdsB,id,null,inspectPosB));},__gcEmbedSelectPrompt:(side:"A"|"B",p:number)=>{const ids=side==="B"?embeddingIdsB:embeddingIdsA;const id=ids?.[p];if(id==null)return;pickInspectToken(side,p);if(side==="A"){setEmbeddingPosA(p);setEmbeddingIdA(id);}else{setEmbeddingPosB(p);setEmbeddingIdB(id);}setVocabularySelected(id);},__gcEmbedDim:setEmbeddingDim,__gcEmbedFocus:setEmbeddingFocus,__gcEmbedMatrixMode:setEmbeddingMatrixMode,__gcEmbedFit:()=>setEmbeddingFitToken(t=>t+1),__gcSceneStats:sceneStats});},[selection,viewMode,explorerLod,explorerNodeId,pickInspectToken,vocabularyIdsA,vocabularyIdsB,embeddingIdsA,embeddingIdsB,inspectPosA,inspectPosB]);
  useEffect(() => {
    (window as unknown as { __gcEmbedState?: unknown }).__gcEmbedState = {
      open: embeddingOpen,
      idA: embeddingIdA,
      idB: embeddingIdB,
      posA: embeddingPosA,
      posB: embeddingPosB,
      dim: embeddingDim,
      rowA: embedRowA ? Array.from(embedRowA) : null,
      rowB: embedRowB ? Array.from(embedRowB) : null,
      l0A: l0CapA.values ? Array.from(l0CapA.values) : null,
      l0B: l0CapB.values ? Array.from(l0CapB.values) : null,
      l0StatusA: l0CapA.status,
      l0StatusB: l0CapB.status,
      matrixReady: !!embedMatrix,
      cell419_38: embedMatrix ? embedMatrix[26854] : null,
      matrixBytes: embedMatrix ? embedMatrix.byteLength : 0,
    };
  }, [embeddingOpen, embeddingIdA, embeddingIdB, embeddingPosA, embeddingPosB, embeddingDim, embedRowA, embedRowB, l0CapA, l0CapB, embedMatrix]);
  const stage = explorerSelected?.stage ?? globalStages[explorerNodeId ?? ""];
  const activePosition = dataSide==="B"?inspectPosB:inspectPosA;
  const visiblePosition=dataSide==="diff"?Math.min(inspectPosA,inspectPosB):activePosition;
  useEffect(() => {
    const stage = explorerDetail?.tensor?.stage;
    if (explorerDetail?.mode !== "matrix" || (stage !== 7 && stage !== 8)) return;
    if (explorerDetail.cols !== visiblePosition + 1) {
      setExplorerDetail({ ...explorerDetail, cols: visiblePosition + 1 });
      setMatrixPickedFlat(null);
    }
  }, [explorerDetail, visiblePosition]);
  const matrix = useMemo(() => matrixDisplay(explorerDetail, dataSide, snapAView, snapBView,
    inspectPosA, inspectPosB, matrixWeightA, matrixWeightShape),
    [explorerDetail, dataSide, snapAView, snapBView, inspectPosA, inspectPosB, matrixWeightA, matrixWeightShape]);
  const activeSnap = dataSide==="B"?snapBView:snapAView;
  const embeddingRow=(dataSide==="B"?snapBView:snapAView) ? (dataSide==="B"?displayed?.B.prefixIds:displayed?.A.prefixIds)?.[activePosition] ?? (dataSide==="B"?result?.b:result?.a)?.ids?.[activePosition] : (dataSide==="B"?result?.b:result?.a)?.ids?.[activePosition];
  const pickedScalar=useMemo(()=>{
    if(matrixPickedFlat==null||!explorerDetail?.tensor||explorerDetail.matrixSource==="weight")return null;
    const {layer,stage}=explorerDetail.tensor;
    const value=(snap:PositionSnapshot|null)=>{
      const xs=snap&&activationSlice(snap,layer,stage);
      if(!xs)return undefined;
      if(snap&&[7,8].includes(stage)){
        const cap=explorerDetail.cols??(snap.position+1);
        const row=Math.floor(matrixPickedFlat/cap);
        const col=matrixPickedFlat%cap;
        if(col>=snap.position+1)return undefined;
        return xs[row*(snap.position+1)+col];
      }
      if(matrixPickedFlat>=xs.length)return undefined;
      return ["output/softmax","output/prediction"].includes(explorerDetail.ownerId)?navDistribution(xs).probs[matrixPickedFlat]:xs[matrixPickedFlat];
    };
    const a=value(snapAView),b=value(snapBView);

    const x=dataSide==="A"?a:dataSide==="B"?b:a!=null&&b!=null?b-a:undefined;
    return x?.toPrecision(6)??"N/A";
  },[matrixPickedFlat,explorerDetail,dataSide,snapAView,snapBView,inspectPosA,inspectPosB]);
  const op = explorerDetail?.mode === "operation" ? explorerDetail : null;
  const lastOperation = useRef<{ owner: string; output: number; sourceA: string | null; sourceB: string | null; a: OperationTrace | null; b: OperationTrace | null } | null>(null);
  const detailFrame = displayed?.detail;
  const operationSourceA = displayed?.A.source ? sourceCacheKey(displayed.A.source) : null;
  const operationSourceB = displayed?.B.source ? sourceCacheKey(displayed.B.source) : null;
  const traceMatches = !!op?.tensor && op.outputIndex != null && !!detailFrame?.address &&
    detailFrame.address.operator === traceOperator(op.ownerId,op.tensor.stage) &&
    detailFrame.address.layer === traceAddress(op.ownerId, op.tensor.layer, op.tensor.stage, op.outputIndex).layer &&
    detailFrame.address.stage === traceAddress(op.ownerId, op.tensor.layer, op.tensor.stage, op.outputIndex).stage &&
    detailFrame.address.outputIndex === traceAddress(op.ownerId, op.tensor.layer, op.tensor.stage, op.outputIndex).outputIndex &&
    detailFrame.address.head === op.tensor.head && detailFrame.address.t === op.tensor.t;
  if (op && traceMatches && detailFrame?.status === "ready") {
    lastOperation.current = { owner: op.ownerId, output: op.outputIndex!, sourceA: operationSourceA, sourceB: operationSourceB, a: detailFrame.traceA, b: detailFrame.traceB };
  }
  const heldOperation = pendingOperation && op && lastOperation.current?.owner === op.ownerId &&
    lastOperation.current.output === op.outputIndex && lastOperation.current.sourceA === operationSourceA &&
    lastOperation.current.sourceB === operationSourceB ? lastOperation.current : null;
  const traceA = traceMatches && detailFrame?.status !== "missing" ? detailFrame?.traceA ?? null : heldOperation?.a ?? null;
  const traceB = traceMatches && detailFrame?.status !== "missing" ? detailFrame?.traceB ?? null : heldOperation?.b ?? null;
  const operationTrace = dataSide === "B" ? traceB : dataSide === "diff" && !traceB ? null : traceA;
  const operationTraceB = traceB;
  const operationLoading = !heldOperation && inspectionState.pending && !!op && detailFrame?.status !== "ready";
  const operationError = op && !heldOperation ? (detailFrame?.status === "unavailable" ? detailFrame.reason : inspectionState.error) : null;

  // A visit only references the ranking currently held for its source pair.
  const diffResults=useRef(new WeakMap<DiffHit[],number>());
  const diffSequence=useRef(0);
  function rankingKey(){
    if(!diffResults.current.has(diffHits))diffResults.current.set(diffHits,++diffSequence.current);
    return diffResults.current.get(diffHits);
  }
  function snapshot() {
    return {distribution,sourceA:displayed?.A.source,sourceB:displayed?.B.source,lod:explorerLod,block:explorerBlock,nodeId:explorerNodeId,head:explorerHead,detail:explorerDetail,
      camera:explorerViewCamera.current,flat:matrixPickedFlat,rankingCandidate,rankingLimit,distView,distVisualScale,mode:viewMode,selection,side:dataSide,
      term:traceTermIndex,diffOpen,diffCursor,diffKey:rankingKey(),diffHits,diffPair:diffPairKey.current,diffConsumer,diffNext,diffStatus,diffScope,diffMetric,diffRelative,diffRow,diffCol,
      vocabularyOpen,vocabularySelected,vocabularyView,positionA,positionB,linkMode,encoding,treeScroll:document.querySelector(".gc-explorer-nav-col")?.scrollTop??0,scroll:document.querySelector(".gc-explorer-inspector-col")?.scrollTop??0,
      inputOpen,inputView:inputPanel.view,outputView,outputDim,embeddingOpen,embeddingIdA,embeddingIdB,embeddingPosA,embeddingPosB,embeddingDim,embeddingMatrixMode};
  }
  type Visit = ReturnType<typeof snapshot>;
  type Entry={view:Visit;parents:Visit[]};
  const parents=useRef<Visit[]>([]);
  const pendingVisit=useRef<Entry|null>(null);
  const history=useRef<{past:Entry[];future:Entry[]}>({past:[],future:[]});
  const reversal=useRef<{future:Entry[];evicted?:Entry}|null>(null);
  const currentEntry=():Entry=>({view:snapshot(),parents:parents.current});
  function routeKey(v:Visit){
    if(v.vocabularyOpen)return "vocabulary/"+v.vocabularyView.surface;
    if(v.embeddingOpen)return "embedding/"+v.embeddingMatrixMode;
    if(v.inputOpen)return "input/"+v.nodeId+"/"+v.inputView.detail;
    if(v.outputView)return "output/"+v.outputView;
    if(v.distribution)return "distribution/"+v.distribution;
    if(v.detail)return v.detail.mode+"/"+v.detail.ownerId;
    return "model/"+v.lod+"/"+v.block+"/"+v.diffOpen;
  }
  function ancestry(from:Entry,to:Visit):Visit[]{
    const v=from.view,key=routeKey(to),origin=routeKey(v);
    const modelVisit=(lod:0|1|2,nodeId:string|null,block:number|null=null):Visit=>({
      ...to,mode:"explorer",lod,nodeId,block,detail:null,distribution:null,outputView:null,
      inputOpen:false,embeddingOpen:false,vocabularyOpen:false,selection:null,diffOpen:false,
      camera:null,flat:null,term:undefined,scroll:0,treeScroll:0
    });
    const path=[...from.parents,v];
    const root=path.find(a=>routeKey(a).startsWith("model/0/"))??modelVisit(0,null);
    if(to.detail){
      const owner=to.detail.ownerId;
      if(to.detail.mode==="operation"&&v.detail?.mode==="matrix"&&v.detail.ownerId===owner)return path;
      const layer=nodeById(model,owner)?.layer;
      const stack=origin.startsWith("model/")||v.inputOpen||v.outputView||v.embeddingOpen||v.distribution||v.vocabularyOpen
        ?path:[root,modelVisit(layer==null?1:2,owner,layer??null)];
      if(to.detail.mode==="operation"&&to.detail.tensor){
        const t=to.detail.tensor;
        stack.push({...modelVisit(layer==null?1:2,owner,layer??null),detail:tensorPath(owner,t.layer,t.stage,visiblePosition),flat:to.flat});
      }
      return stack;
    }
    if(key.startsWith("model/")){
      if(to.lod===0)return [];
      if(to.lod===1)return [root];
      return origin.startsWith("model/1/")?path:[root,modelVisit(1,to.block==null?null:"block/"+to.block)];
    }
    if((to.inputOpen&&v.inputOpen&&to.inputView.detail&&!v.inputView.detail)||
       (to.embeddingOpen&&v.embeddingOpen&&to.embeddingMatrixMode==="detail"&&v.embeddingMatrixMode==="overview")||
       (to.outputView&&v.outputView&&(v.outputView==="overview"||to.outputView==="dot"&&v.outputView==="matrix")))return path;
    const existing=from.parents.map(routeKey).lastIndexOf(key);
    if(existing>=0)return from.parents.slice(0,existing);
    const owner=to.vocabularyOpen?"input/tokenizer":to.embeddingOpen?(to.nodeId==="embedding/table"?"embedding/table":"embedding"):
      to.distribution?"output/"+(to.distribution==="logit"?"logits":to.distribution):to.nodeId;
    const level=owner==="embedding"||owner==="output"?0:1;
    if(origin.startsWith("model/")&&(v.nodeId===owner||v.lod===level&&v.mode==="explorer"&&v.nodeId==null&&to.inputOpen&&to.inputView.detail))return [...from.parents,{...v,nodeId:owner}];
    const parent=modelVisit(level,owner);
    return level===0?[parent]:[root,parent];
  }
  function remember(){
    explorerViewCamera.skipEntrance=false;
    pendingVisit.current??=currentEntry();
    setDistribution(null);
  }
  useLayoutEffect(()=>{
    if(!location.search.includes("gcProbe=1"))return;
    Object.assign(window,{__gcRoute:()=>({
      key:routeKey(snapshot()),owner:explorerNodeId,side:dataSide,lod:explorerLod,input:inputPanel.view,
      embedding:[embeddingIdA,embeddingIdB,embeddingDim],output:[outputId,outputDim],candidate:rankingCandidate,
      past:history.current.past.length,future:history.current.future.length,parents:parents.current.map(routeKey)
    })});
  });
  function commitEntry(entry:Entry){
    const h=history.current;
    h.past.push(entry);
    reversal.current={future:h.future,evicted:h.past.length>32?h.past.shift():undefined};
    h.future=[];
  }
  useLayoutEffect(()=>{
    const from=pendingVisit.current;
    if(!from)return;
    pendingVisit.current=null;
    const to=snapshot();
    if(routeKey(from.view)===routeKey(to))return;
    commitEntry(from);
    parents.current=ancestry(from,to);
  });
  function restore(v:Visit){
    workerRef.current?.postMessage({ type: "cancelAnalysis", requestId: diffReq.current });
    diffReq.current = ++reqId.current;
    pendingVisit.current=null;
    setDistribution(v.distribution);
    explorerViewCamera.suspended=null;
    setInputOpen(v.inputOpen);inputPanel.setView(v.inputView);
    setOutputView(v.outputView);setOutputDim(v.outputDim);setOutputFit(t=>t+1);
    setVocabularyOpen(v.vocabularyOpen);setVocabularySelected(v.vocabularySelected);
    setEmbeddingOpen(!!v.embeddingOpen);setEmbeddingIdA(v.embeddingIdA ?? null);setEmbeddingIdB(v.embeddingIdB ?? null);
    setEmbeddingPosA(v.embeddingPosA ?? null);setEmbeddingPosB(v.embeddingPosB ?? null);setEmbeddingDim(v.embeddingDim ?? null);
    setEmbeddingMatrixMode(v.embeddingMatrixMode ?? "overview");
    setVocabularyView({
      surface: v.vocabularyView?.surface ?? "3d",
      query: v.vocabularyView?.query ?? "",
      filter: v.vocabularyView?.filter ?? "all",
      scroll: v.vocabularyView?.scroll ?? 0,
    });
    setExplorerLod(v.lod);setExplorerBlock(v.block);setExplorerNodeId(v.nodeId);setExplorerHead(v.head);
    setAttHead(v.head);setExplorerDetail(v.detail);setMatrixPickedFlat(v.flat);setRankingCandidate(v.rankingCandidate);setRankingLimit(v.rankingLimit ?? 5);setDistView(v.distView ?? "perspective");setDistVisualScale(v.distVisualScale ?? "linear");setTraceTermIndex(v.term);
    setViewMode(v.mode);setSelection(v.selection);setDataSide(v.side);setLinkMode(v.linkMode);setEncoding(v.encoding);
    setDiffOpen(v.diffOpen);setDiffCursor(v.diffCursor);
    setDiffConsumer(v.diffConsumer);
    if (v.diffPair && v.diffPair === currentPairKey()) {
      setDiffHits(v.diffHits);diffPairKey.current=v.diffPair;setDiffNext(v.diffNext);setDiffStatus(v.diffStatus);
    } else {
      diffPairKey.current=null;setDiffHits([]);setDiffNext(undefined);setDiffStatus("Open Differences to rank the current positions.");
    }
    setDiffScope(v.diffScope);setDiffMetric(v.diffMetric);setDiffRelative(v.diffRelative);
    setDiffRow(v.diffRow);setDiffCol(v.diffCol);
    if(shellMode==="compare" && v.sourceA?.kind==="compare" && v.sourceB?.kind==="compare" &&
       displayed?.A.source?.kind==="compare" && displayed.B.source?.kind==="compare" &&
       v.sourceA.runId===displayed.A.source.runId && v.sourceB.runId===displayed.B.source.runId &&
       v.sourceA.sessionId===displayed.A.source.sessionId && v.sourceB.sessionId===displayed.B.source.sessionId){
      if(coordinatorRef.current?.hasSnapshot(v.sourceA)&&coordinatorRef.current.hasSnapshot(v.sourceB)){
        pickToken("A",v.sourceA.p);pickToken("B",v.sourceB.p);
      }else setEncodingNote("Previous positions unavailable in cache.");
    }
    explorerViewCamera.restore=v.camera;
    explorerViewCamera.focus=!v.camera&&!v.detail?v.nodeId??undefined:undefined;
    setEmbeddingFocus(null);setVocabularyFocusId(null);setDistFocusId(null);
    explorerViewCamera.skipEntrance=!!v.camera;
    if(v.inputOpen)inputPanel.fit();
    if(v.embeddingOpen)setEmbeddingFitToken(t=>t+1);
    if(v.distribution)setDistFitToken(t=>t+1);
    if(v.vocabularyOpen)setVocabularyFitToken(t=>t+1);
    setExplorerFitToken(t=>t+1);
    requestAnimationFrame(()=>{document.querySelector(".gc-explorer-inspector-col")?.scrollTo(0,v.scroll);document.querySelector(".gc-explorer-nav-col")?.scrollTo(0,v.treeScroll)});
  }
  function visit(forward=false,reverse=false){
    const {past,future}=history.current;
    const frame=(forward?future:past).pop();
    if(!frame)return;
    if(!reverse)(forward?past:future).push(currentEntry());
    else if(reversal.current){
      history.current.future=reversal.current.future;
      if(reversal.current.evicted)past.unshift(reversal.current.evicted);
    }
    reversal.current=null;
    parents.current=frame.parents;
    restore(frame.view);
  }
  function explorerBack(){visit();}
  const outputId=rankingCandidate??(dataSide==="B"?rankingB:rankingA)?.order[0]??0;
  const outputA=useMemo(()=>outputActive?outputSide(displayed?.A.snapshot??null,rankingA,embedMatrix,finalScales,outputId,outputDim??0):null,
    [outputActive,displayed?.A.snapshot,rankingA,embedMatrix,finalScales,outputId,outputDim]);
  const outputB=useMemo(()=>outputActive?outputSide(displayed?.B.snapshot??null,rankingB,embedMatrix,finalScales,outputId,outputDim??0):null,
    [outputActive,displayed?.B.snapshot,rankingB,embedMatrix,finalScales,outputId,outputDim]);
  function selectCandidate(id:number){
    setRankingCandidate(id);setVocabularySelected(id);setMatrixPickedFlat(id);
  }
  function openOutput(view:OutputView,id=outputId,j=outputDim){
    if(!outputActive||outputView!==view)remember();
    setInputOpen(false);
    // A fresh station owns its fit. Only a Visit may restore a previous I/O pose.
    explorerViewCamera.restore=null;
    explorerViewCamera.suspended=null;
    setVocabularyOpen(false);setEmbeddingOpen(false);setViewMode("explorer");setExplorerLod(1);
    setSelection(null);
    setExplorerNodeId(view==="rms"?"output/final_rms":view==="overview"?"output":"output/projection");
    setExplorerDetail(null);setPendingOperation(null);setDiffOpen(false);
    selectCandidate(id);setOutputDim(j);setOutputView(view);setOutputFit(t=>t+1);
    document.querySelector(".gc-explorer-inspector-col")?.scrollTo(0,0);
  }
  const outputValues=useMemo(()=>outputData(outputA,outputB,dataSide,displayed?.deltaAvailable??false),
    [outputA,outputB,dataSide,displayed?.deltaAvailable]);
  const outputRow=useMemo(()=>outputActive&&embedMatrix?copyEmbedRow(embedMatrix,outputId):null,
    [outputActive,embedMatrix,outputId]);
  const outputPanel:OutputPanelProps|null=outputActive&&outputView?{
    view:outputView,id:outputId,dim:outputDim,token:vocabulary?.[outputId]?.display??"…",
    data:outputValues,row:outputRow,scales:finalScales,
    select:selectCandidate,pick:setOutputDim,open:openOutput,fit:()=>setOutputFit(t=>t+1),
    navigate(target){
      if(target==="embedding"){openEmbeddingLookup(outputId,outputDim);setEmbeddingDim(outputDim);return}
      if(target==="rms"){
        explainPickedValue(outputDim??0,undefined,nodeById(model,"output/final_rms"));return;
      }
      if(target==="logit"||target==="probability"){
        explainPickedValue(outputId,target==="logit"?outputDim??undefined:undefined,nodeById(model,target==="logit"?"output/logits":"output/softmax"));return;
      }
      remember();setInputOpen(false);setOutputView(null);
      if(target==="vocabulary"){setVocabularySelected(outputId);setVocabularyOpen(true);setVocabularyFitToken(t=>t+1);return}
      setDistribution(target==="logits"?"logit":target);setExplorerNodeId("output/"+target);setDistFitToken(t=>t+1);
    }
  }:null;
  function seedEmbeddingFromInspect() {
    const idsA = embeddingIdsA;
    const idsB = embeddingIdsB;
    const idA = displayed?.A.prefixIds?.[inspectPosA]??idsA?.[inspectPosA] ?? null;
    const idB = displayed?.B.prefixIds?.[inspectPosB]??idsB?.[inspectPosB] ?? null;
    setEmbeddingIdA(idA);
    setEmbeddingIdB(idB);
    setEmbeddingPosA(idA == null ? null : inspectPosA);
    setEmbeddingPosB(idB == null ? null : inspectPosB);
  }
  function openEmbeddingLookup(tokenId?: number | null, dim?: number | null) {
    remember();setInputOpen(false);setOutputView(null);
    setVocabularyOpen(false);
    explorerViewCamera.restore=null;explorerViewCamera.suspended=null;
    setEmbeddingOpen(true);setExplorerNodeId("embedding");
    setViewMode("explorer");
    setExplorerDetail(null);
    if (tokenId != null) {
      setEmbeddingIdA(tokenId);
      setEmbeddingIdB(tokenId);
      setEmbeddingPosA(resolvePromptPosition(embeddingIdsA, tokenId, embeddingPosA, inspectPosA));
      setEmbeddingPosB(resolvePromptPosition(embeddingIdsB, tokenId, embeddingPosB, inspectPosB));
      setVocabularySelected(tokenId);
    } else if (embeddingIdA == null && embeddingIdB == null) {
      seedEmbeddingFromInspect();
    }
    if (dim != null) setEmbeddingDim(dim);
    setEmbeddingFitToken((t) => t + 1);
  }
  function selectEmbeddingVocab(id: number) {
    setVocabularySelected(id);
    setEmbeddingIdA(id);
    setEmbeddingIdB(id);
    setEmbeddingPosA(resolvePromptPosition(embeddingIdsA, id, embeddingPosA, inspectPosA));
    setEmbeddingPosB(resolvePromptPosition(embeddingIdsB, id, embeddingPosB, inspectPosB));
  }
  function selectEmbeddingPrompt(side: "A" | "B", position: number) {
    const ids = side === "B" ? embeddingIdsB : embeddingIdsA;
    const id = ids?.[position];
    if (id == null) return;
    pickInspectToken(side, position);
    if (side === "A") {
      setEmbeddingPosA(position);
      setEmbeddingIdA(id);
    } else {
      setEmbeddingPosB(position);
      setEmbeddingIdB(id);
    }
    setVocabularySelected(id);
  }
  function openEmbeddingL0() {
    remember();
    setEmbeddingOpen(false);
    setVocabularyOpen(false);
    setViewMode("explorer");
    setExplorerLod(2);
    setExplorerBlock(0);
    setExplorerNodeId("block/0/0");
    setExplorerDetail(null);
    if (embeddingDim != null) setSelection({ layer: 0, dim: embeddingDim });
    setEmbeddingFitToken((t) => t + 1);
  }
  function onExplorerSelect(n:ModelNode|null){
    if(inputActive || vocabularyOpen || embeddingOpen || outputActive || dist3dActive)return;
    setInputOpen(false);
    setOutputView(null);
    setVocabularyOpen(false);
    setEmbeddingOpen(false);
    setExplorerNodeId(n?.id??null);
    if(n?.layer!=null)setAttLayer(n.layer);
    if(n && n.kind!=="group"){
      setViewMode("explorer");setDiffOpen(false);setSelection(null);
      if(explorerDetail && explorerDetail.ownerId!==n.id){
        setExplorerDetail(null);setMatrixPickedFlat(null);
        setExplorerBlock(n.layer??null);setExplorerLod(n.layer==null?1:2);
      }
    }
  }
  function base(lod:0|1|2,block:number|null,id:string|null,save=true){
    setVocabularyOpen(false);
    setEmbeddingOpen(false);
    if(save)remember();
    setDistribution(null);
    setInputOpen(false);
    setOutputView(null);
    setPendingOperation(null);
    setExplorerLod(lod);setExplorerBlock(lod===2?block:null);setExplorerNodeId(id);
    setExplorerDetail(null);setMatrixPickedFlat(null);setTraceTermIndex(undefined);
    if(lod!==1){setViewMode("explorer");setSelection(null);}
    if(block!=null)setAttLayer(block);
    setDiffOpen(false);
  }
  function onExplorerExpand(n:ModelNode){
    const route=ioRoute(n.id);
    if(route==="children"&&explorerLod===1&&!explorerDetail&&!inputActive&&!outputActive&&!dist3dActive&&!embeddingOpen&&!vocabularyOpen){setExplorerNodeId("input");setExplorerFitToken(t=>t+1);return}
    if(route==="children"){setExplorerFitToken(t=>t+1);base(1,null,"input");return}
    if(route==="text"||route==="pieces"||route==="ids")return openInput(route==="text"?0:route==="pieces"?3:4);
    if(route==="overview"||route==="rms"||route==="matrix")return openOutput(route);
    if(route==="lookup"||route==="table"){
      openEmbeddingLookup();seedEmbeddingFromInspect();setExplorerNodeId(n.id);
      setEmbeddingMatrixMode(route==="table" && dataSide!=="diff" && (dataSide==="B"?embeddingIdsB?.[inspectPosB]:embeddingIdsA?.[inspectPosA])!=null?"detail":"overview");
      setEmbeddingFocus(route==="table"?"matrix":null);return;
    }
    if(route==="logit"||route==="softmax"||route==="prediction"){
      base(1,null,n.id);setViewMode("explorer");setDistribution(route);
      if(rankingCandidate==null)setRankingCandidate((dataSide==="B"?rankingB:rankingA)?.order[0]??null);
      setDistFitToken(t=>t+1);return;
    }
    if(n.kind==="group"&&n.layer!=null)base(2,n.layer,n.id);
    else openMatrixDetail(n);
  }
  function openMatrixDetail(n=explorerSelected){
    if(!n)return;
    const target = matrixOpenTarget(n);
    if(!target)return;
    const { ownerId, layer, stage } = target;
    const d=tensorPath(ownerId,layer,stage,visiblePosition);
    if(d.matrixSource!=="weight"&&!activeSnap && !generateLive){onExplorerSelect(n);return;}
    remember();
    base(n.layer==null?1:2,n.layer??(layer>=0?layer:null),ownerId,false);
    setViewMode("explorer");
    setExplorerDetail(d);
    setMatrixPickedFlat(null);
    setTraceTermIndex(undefined);
    setExplorerFitToken((t) => t + 1);
  }
  function pickOperationOutput(index: number) {
    if (!op?.tensor || op.outputIndex == null) return;
    const stage = op.tensor.stage;
    const attention = stage === 7 || stage === 8;
    const width = visiblePosition + 1;
    const outputIndex = attention ? index % width : index;
    const tensor = attention ? { ...op.tensor, head: Math.floor(index / width), t: outputIndex } : op.tensor;
    if (outputIndex === op.outputIndex && tensor.head === op.tensor.head && tensor.t === op.tensor.t) {
      if (pendingOperation) setPendingOperation({ ...op });
      return;
    }
    setPendingOperation({ ...op, outputIndex, tensor });
  }
  function pickOperationTerm(index: number) {
    setTraceTermIndex(index);
    const shape = op?.tensor && weightFor(op.ownerId, op.tensor.stage);
    if (shape && op?.outputIndex != null && index < shape.cols) setMatrixPickedFlat(op.outputIndex * shape.cols + index);
    setExplorerDetail((d) => d?.mode === "operation" ? { ...d, termIndex: index } : d);
    setPendingOperation((d) => d ? { ...d, termIndex: index } : d);
  }
  function explainPickedValue(outputIndex:number,inputIndex?:number,owner=explorerSelected){
    if(!owner||(!result?.ok && !generateLive && !displayed?.A.snapshot))return;
    const st=owner.stage??globalStages[owner.id];
    if(st==null)return;
    const matrix=tensorPath(owner.id,owner.layer??-1,st,visiblePosition);
    setPendingOperation(null);
    remember();
    setDistribution(null);setInputOpen(false);setEmbeddingOpen(false);setVocabularyOpen(false);setOutputView(null);setViewMode("explorer");setDiffOpen(false);setExplorerNodeId(owner.id);
    const attention = st === 7 || st === 8;
    const t = outputIndex % (activePosition + 1);
    setExplorerDetail({...matrix,mode:"operation",
      tensor: attention ? { ...matrix.tensor!, head: Math.floor(outputIndex / (activePosition + 1)), t } : matrix.tensor,
      outputIndex: attention ? t : outputIndex, termIndex:inputIndex,
      rows:matrix.matrixSource==="weight"?matrix.cols:st===9?activePosition+1:st===8?activePosition+1:st===7?8:64,cols:1});
    setTraceTermIndex(inputIndex);
  }
  function up(){
    const path=parents.current;
    if(!path.length){
      if(explorerLod>0||explorerDetail||inputActive||outputActive||embeddingOpen||vocabularyOpen||dist3dActive)
        base(0,null,null);
      return;
    }
    commitEntry(currentEntry());
    parents.current=path.slice(0,-1);
    restore(path[path.length-1]);
  }
  function onSemantic(cmd:SemanticCommand){
    switch(cmd.type){
      case "io":{const n=nodeById(model,cmd.id);if(n)onExplorerExpand(n);break;}
      case "select":onExplorerSelect(nodeById(model,cmd.id)??null);break;
      case "enter":base(cmd.level,cmd.layer,cmd.id);break;
      case "matrix":openMatrixDetail(nodeById(model,cmd.ownerId));break;
      case "operation":{
        if(!explorerDetail)return;
        const a=operationAddress(explorerDetail,cmd.row,cmd.col);
        if(!a)return;
        if(cmd.ownerId==="embedding/table"&&cmd.row!==embeddingRow){
          setEncodingNote("Only row "+embeddingRow+" is gathered for the current token.");return;
        }
        setMatrixPickedFlat(cmd.row*explorerDetail.cols!+cmd.col);
        const i=[7,8].includes(explorerDetail.tensor!.stage)?cmd.row*(activePosition+1)+cmd.col:a.index;
        explainPickedValue(i,a.term,nodeById(model,cmd.ownerId));break;
      }
      case "up":up();break;
      case "reverse":visit(false,true);break;
      case "back":visit();break;
      case "forward":visit(true);break;
      case "home":base(0,null,null);resetCamera();break;
    }
  }
  const explorerCrumbs=explorerBreadcrumbs(explorerLod,explorerBlock,explorerNodeId,explorerDetail);
  const navRef=useRef(onSemantic);navRef.current=onSemantic;
  useEffect(()=>{
    function key(e:KeyboardEvent){
      if(e.key==="F2"){e.preventDefault();setDebugOpen(v=>!v);return;}
      if((e.target as HTMLElement)?.closest("input,textarea,select,[contenteditable=true]"))return;
      if ((e.target as HTMLElement | null)?.closest?.(".gt-sampler-pop, .gc-gen-timeline, input, textarea, select")) return;
      const type=e.key==="Escape"?"up":e.key==="Home"?"home":e.altKey&&e.key==="ArrowLeft"?"back":e.altKey&&e.key==="ArrowRight"?"forward":null;
      if(type){e.preventDefault();navRef.current({type});}
    }
    window.addEventListener("keydown",key);
    return ()=>window.removeEventListener("keydown",key);
  },[]);
  useEffect(()=>{
    history.current={past:[],future:[]};
    parents.current=[];pendingVisit.current=null;reversal.current=null;setSelection(null);
  },[result?.runId,timelineSnap.runId,shellMode]);
  useEffect(() => {
    if (pendingOperation && (!op || op.ownerId !== pendingOperation.ownerId)) setPendingOperation(null);
  }, [op?.ownerId, pendingOperation]);
  const requestedOp = pendingOperation ?? op;
  useEffect(()=>{
    if(!requestedOp?.tensor||requestedOp.outputIndex==null){
      coordinatorRef.current?.setDetail(null);
      return;
    }

    const {stage,layer}=requestedOp.tensor;
    const addr = traceAddress(requestedOp.ownerId,layer,stage,requestedOp.outputIndex);
    coordinatorRef.current?.setDetail({
      operator: traceOperator(requestedOp.ownerId,stage),
      head: requestedOp.tensor.head, t: requestedOp.tensor.t,
      layer: addr.layer,
      stage: addr.stage,
      outputIndex: addr.outputIndex,
      lod: 4,
    });
  },[requestedOp?.ownerId,requestedOp?.outputIndex,requestedOp?.tensor?.layer,requestedOp?.tensor?.stage,requestedOp?.tensor?.head,requestedOp?.tensor?.t]);
  useEffect(() => {
    if (!pendingOperation?.tensor || pendingOperation.outputIndex == null || !detailFrame?.address) return;
    const address = traceAddress(pendingOperation.ownerId, pendingOperation.tensor.layer, pendingOperation.tensor.stage, pendingOperation.outputIndex);
    if (detailFrame.address.operator !== traceOperator(pendingOperation.ownerId,pendingOperation.tensor.stage) ||
        detailFrame.address.layer !== address.layer || detailFrame.address.stage !== address.stage || detailFrame.address.outputIndex !== address.outputIndex ||
        detailFrame.address.head !== pendingOperation.tensor.head || detailFrame.address.t !== pendingOperation.tensor.t) return;
    if (detailFrame.status === "ready") {
      setExplorerDetail(pendingOperation);
      const shape = weightFor(pendingOperation.ownerId, pendingOperation.tensor.stage);
      if (shape && pendingOperation.termIndex != null) setMatrixPickedFlat(pendingOperation.outputIndex * shape.cols + pendingOperation.termIndex);
      setPendingOperation(null);
    } else if (detailFrame.status === "unavailable") {
      setPendingOperation(null);
    }
  }, [pendingOperation, detailFrame]);
  useEffect(() => {
    if (shellMode !== "compare") return;
    coordinatorRef.current?.setComparePositions(positionA, positionB);
  }, [positionA, positionB, shellMode]);
  useEffect(() => {
    if (!generateLive) return;
    coordinatorRef.current?.setMode("generate");
  }, [generateLive]);
  const weightOwner=explorerDetail?.matrixSource==="weight"?explorerDetail.ownerId:null;
  useEffect(()=>{
    setMatrixWeightA(null);setMatrixWeightShape(null);
    const worker=workerRef.current;
    if(!weightOwner||!explorerDetail?.tensor||!worker||loading)return;
    const spec=weightFor(weightOwner,explorerDetail.tensor.stage);
    if(!spec)return;
    if(spec.weightId===EMBED_WEIGHT_ID){
      if(embedMatrix){setMatrixWeightA(embedMatrix);setMatrixWeightShape({rows:spec.rows,cols:spec.cols});}
      return;
    }
    const requestId=++reqId.current;
    const listener=(e:MessageEvent<WorkerOut>)=>{
      const m=e.data;
      if(m.type!=="inspectTensor"||m.requestId!==requestId)return;
      worker.removeEventListener("message",listener);
      if(m.ok&&m.data){
        setMatrixWeightA(m.data);setMatrixWeightShape({rows:spec.rows,cols:spec.cols});
      }else setError(m.error??"Weight unavailable");
    };
    worker.addEventListener("message",listener);
    worker.postMessage({type:"inspectTensor",requestId,runId:runIdRef.current,revision:requestId,
      weightId:spec.weightId,layer:Math.max(0,explorerDetail.tensor.layer),r0:0,r1:spec.rows,c0:0,c1:spec.cols});
    return ()=>worker.removeEventListener("message",listener);
  },[weightOwner,loading,embedMatrix]);

  const needTable=(viewMode==="explorer"&&explorerLod<2)||embeddingOpen||outputActive||weightOwner==="embedding/table"||weightOwner==="output/projection";

  useEffect(() => {
    const key = embedCacheKey(EMBED_MODEL_KEY, EMBED_ASSET_VERSION);
    if (embedMatrix && embedMatrixKey.current === key) return;
    const worker = workerRef.current;
    if (!needTable || !worker || loading) return;
    const requestId = ++reqId.current;
    embedRequest.current = requestId;
    const listener = (e: MessageEvent<WorkerOut>) => {
      const m = e.data;
      if (m.type !== "inspectTensor" || m.requestId !== requestId) return;
      worker.removeEventListener("message", listener);
      if (embedRequest.current !== requestId) return;
      if (m.ok && m.data && m.data.length === EMBED_VOCAB * EMBED_DIM) {
        embedMatrixKey.current = key;
        setEmbedMatrix(m.data);
      } else setError(m.error??"Shared vocabulary matrix unavailable");
    };
    worker.addEventListener("message", listener);
    worker.postMessage({
      type: "inspectTensor",
      requestId,
      runId: runIdRef.current,
      revision: requestId,
      weightId: EMBED_WEIGHT_ID,
      layer: EMBED_WEIGHT_LAYER,
      r0: 0,
      r1: EMBED_VOCAB,
      c0: 0,
      c1: EMBED_DIM,
    });
    return () => worker.removeEventListener("message", listener);
  }, [needTable, loading, embedMatrix]);

  useEffect(()=>{
    const worker=workerRef.current;
    if(!(outputActive||needTable)||finalScales||!worker||loading)return;
    const requestId=++reqId.current;
    const listener=(e:MessageEvent<WorkerOut>)=>{
      const m=e.data;
      if(m.type!=="inspectTensor"||m.requestId!==requestId)return;
      worker.removeEventListener("message",listener);
      if(worker===workerRef.current&&m.ok&&m.data?.length===EMBED_DIM)setFinalScales(m.data);
      else if(worker===workerRef.current)setError(m.error??"Final RMSNorm scales unavailable");
    };
    worker.addEventListener("message",listener);
    worker.postMessage({type:"inspectTensor",requestId,runId:runIdRef.current,revision:requestId,
      weightId:GC_WEIGHT_RMS_FINAL,layer:0,r0:0,r1:EMBED_DIM,c0:0,c1:1});
    return ()=>worker.removeEventListener("message",listener);
  },[outputActive,needTable,finalScales,loading]);

  useEffect(() => {
    if (shellMode !== "compare" || !result?.ok || !workerRef.current || result.sessionIdA == null) return;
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
  }, [positionA, result?.ok, result?.runId, result?.sessionIdA, shellMode]);

  useEffect(() => {
    if (shellMode !== "compare" || !result?.ok || !workerRef.current || result.sessionIdB == null) return;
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
  }, [positionB, result?.ok, result?.runId, result?.sessionIdB, shellMode]);

  useEffect(() => {
    if (!workerRef.current) return;
    const w = workerRef.current;
    const nextId = () => ++reqId.current;
    type Request = Extract<WorkerIn, { type: WorkerOut["type"]; requestId: number }>;
    function post<T extends Request["type"]>(msg: Request & { type: T }): Promise<Extract<WorkerOut, { type: T }>>;
    function post(msg: Request): Promise<WorkerOut> {
      return new Promise((resolve) => {
        const onMsg = (ev: MessageEvent<WorkerOut>) => {
          const m = ev.data;
          if (m.type !== msg.type || m.requestId !== msg.requestId) return;
          w.removeEventListener("message", onMsg);
          resolve(m);
        };
        w.addEventListener("message", onMsg);
        w.postMessage(msg);
      });
    }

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
        post({
          type: "inspectOperation",
          requestId: nextId(),
          runId: p.runId ?? result?.runId ?? 0,
          revision: 0,
          sessionId: p.sessionId,
          position: p.position,
          layer: p.layer,
          stage: p.stage,
          outputIndex: p.outputIndex,
          side: p.side ?? "A",
        }).then((m) => {
          if (!m.ok || !m.trace) throw new Error(m.error ?? "inspectOperation failed");
          return m.trace;
        }),
      capture: (p: { sessionId: number; position: number; runId?: number }) =>
        post({
          type: "capturePosition",
          requestId: nextId(),
          runId: p.runId ?? result?.runId ?? 0,
          sessionId: p.sessionId,
          position: p.position,
        }).then((m) => {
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
        post({
          type: "inspectTensor",
          requestId: nextId(),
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
        }).then((m) => {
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
        post({
          type: "inspectTensor",
          requestId: nextId(),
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
        }).then((m) => {
          if (!m.ok || !m.data) throw new Error(m.error ?? "readKv failed");
          return m.data;
        }),
      runOperationsVerify: (runId?: number) =>
        post({
          type: "runOperationsVerify",
          requestId: nextId(),
          runId: runId ?? result?.runId ?? 0,
        }).then((m) => {
          if (!m.report && m.error) throw new Error(m.error);
          return m.report!;
        }),
      analyzeDifferences: (p: {
        sessionA: number;
        sessionB: number;
        positionA: number;
        positionB: number;
        layer?: number;
        stage?: number;
        metrics: DiffMetric[];
        filters?: { row?: number; col?: number; minAbs?: number; signOnly?: boolean };
        limit?: number;
        runId?: number;
      }) =>
        post({
          type: "analyzeDifferences",
          requestId: nextId(),
          runId: p.runId ?? result?.runId ?? 0,
          sessionA: p.sessionA,
          sessionB: p.sessionB,
          positionA: p.positionA,
          positionB: p.positionB,
          layer: p.layer,
          stage: p.stage,
          metrics: p.metrics,
          filters: p.filters,
          limit: p.limit,
        }).then((m) => {
          if (!m.ok || !m.report) throw new Error(m.error ?? "analyzeDifferences failed");
          return m.report;
        }),
    };
    return () => {
      delete (window as unknown as { __gcInspectHarness?: unknown }).__gcInspectHarness;
    };
  }, [result?.runId]);

  const pair = useMemo(() => {
    const nanSens = () => {
      const s = new Float32Array(SENS_FLOATS);
      s.fill(Number.NaN);
      return s;
    };
    const keyA = displayed?.A.source ? `${sourceCacheKey(displayed.A.source)}:fd:h=0.002:central-v1` : null;
    const keyB = displayed?.B.source ? `${sourceCacheKey(displayed.B.source)}:fd:h=0.002:central-v1` : null;
    const live = liveSensRef.current;
    const attach = (side: typeof liveScene.sideA, key: string | null, data: Float32Array | null, compareSens?: Float32Array) => {
      if (!side) return null;
      if (data && key && live.keyA === keyA && live.keyB === keyB) {
        return { ...side, sensitivity: data };
      }
      if (!generateLive && compareSens && result?.sensitivityReady) return { ...side, sensitivity: compareSens };
      return { ...side, sensitivity: nanSens() };
    };
    if (generateLive) {
      if (!liveScene.sideA && !liveScene.sideB) return null;
      return {
        a: attach(liveScene.sideA, keyA, live.A),
        b: attach(liveScene.sideB, keyB, live.B),
      };
    }
    if (viewMode !== "explorer" && result?.ok && result.a && result.b) {
      return {
        a: attach(result.a, keyA, live.A, result.a.sensitivity),
        b: attach(result.b, keyB, live.B, result.b.sensitivity),
      };
    }
    if (useLiveFrame && (liveScene.sideA || liveScene.sideB)) {
      return {
        a: attach(liveScene.sideA, keyA, live.A, result?.a?.sensitivity),
        b: attach(liveScene.sideB, keyB, live.B, result?.b?.sensitivity),
      };
    }
    if (!result?.ok || !result.a || !result.b) return null;
    return { a: result.a, b: result.b };
  }, [generateLive, useLiveFrame, liveScene.sideA, liveScene.sideB, result, viewMode, displayed, liveSensTick]);

  const sensView = useMemo(() => {
    if (!pair) return null;
    const usable = (s: Float32Array | null | undefined) => (s && s.length > 0 && Number.isFinite(s[0]) ? s : null);
    if (dataSide === "A") return usable(pair.a?.sensitivity);
    if (dataSide === "B") return usable(pair.b?.sensitivity);
    const a = usable(pair.a?.sensitivity);
    const b = usable(pair.b?.sensitivity);
    if (!a || !b) return null;
    const d = new Float32Array(a.length);
    for (let i = 0; i < d.length; i++) d[i] = b[i] - a[i];
    return d;
  }, [pair, dataSide]);

  const selDetail = useMemo(() => {
    if (!selection) return null;
    const deltaOk = displayed?.deltaAvailable ?? false;
    const act = componentActivationAt(
      snapAView,
      snapBView,
      selection.layer,
      selection.dim,
      dataSide,
      deltaOk,
      pair?.a?.blockOutputs,
      pair?.b?.blockOutputs,
      pair?.a?.dim ?? 64,
    );
    if (act.display == null && act.a == null && act.b == null) return null;
    const xA = act.a ?? Number.NaN;
    const xB = act.b ?? Number.NaN;
    if (!sensView || !pair?.a) {
      return {
        incoming: [] as ReturnType<typeof selectionSensitivity>["incoming"],
        outgoing: [] as ReturnType<typeof selectionSensitivity>["outgoing"],
        xA,
        xB,
        dx: deltaOk && Number.isFinite(xA) && Number.isFinite(xB) ? xB - xA : Number.NaN,
        display: act.display,
      };
    }
    const { incoming, outgoing } = selectionSensitivity(sensView, selection);
    return {
      incoming,
      outgoing,
      xA,
      xB,
      dx: deltaOk && Number.isFinite(xA) && Number.isFinite(xB) ? xB - xA : Number.NaN,
      display: act.display,
    };
  }, [pair, selection, sensView, snapAView, snapBView, dataSide, displayed?.deltaAvailable]);

  useEffect(() => {
    timelineCtrl?.dispatch({ type: "editDraft", patch: { promptA, promptB } });
  }, [promptA, promptB, timelineCtrl]);

  const requestShellMode = useCallback(
    (next: AppShellMode) => {
      if (next === shellMode) return;
      const snap = timelineRef.current?.getSnapshot();
      const hasHistory = !!snap && snap.phase !== "idle" && snap.runId != null;
      if (hasHistory) {
        const ok = window.confirm("Switching modes will discard the current generation history. Continue?");
        if (!ok) return;
        timelineRef.current?.dispatch({ type: "cancel" });
      }
      shellModeRef.current = next;
      cancelAnalyses();
      if (next === "generate") autoCompareStarted.current = true;
      if (next === "compare") {
        coordinatorRef.current?.setMode("compare");
        if (compareBundleRef.current) coordinatorRef.current?.setCompare(compareBundleRef.current);
        if (!encodingTouched.current) setEncoding("activations");
      }
      if (next === "generate" && !encodingTouched.current) setEncoding("activations");
      setShellMode(next);
    },
    [shellMode],
  );

  const runCompare = useCallback(() => {
    if (shellMode !== "compare") return;
    if (!workerRef.current) return;
    autoCompareStarted.current = true;
    setRunning(true);
    setError(null);
    setProgress("Starting…");
    const runId = ++runIdRef.current;
    const requestId=++reqId.current;
    pendingInput.current={requestId,runId,A:promptA,B:promptB};
    workerRef.current.postMessage({
      type: "compare",
      requestId,
      runId,
      promptA,
      promptB,
    });
  }, [promptA, promptB, shellMode]);

  useEffect(() => {
    if (bench || loading || shellMode !== "compare" || autoCompareStarted.current) return;
    const timer = window.setTimeout(() => {
      if (!autoCompareStarted.current && shellModeRef.current === "compare") runCompare();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [bench, loading, shellMode, runCompare]);

  const currentPairKey = useCallback(() => {
    const frame = displayedRef.current;
    if (frame?.A.source && frame?.B.source) return `${sourceCacheKey(frame.A.source)}|${sourceCacheKey(frame.B.source)}`;
    if (result?.ok && result.sessionIdA != null && result.sessionIdB != null) {
      return `compare:${result.runId}:${result.sessionIdA}:${positionA}|${result.sessionIdB}:${positionB}`;
    }
    return null;
  }, [positionA, positionB, result]);

  const cancelAnalyses = useCallback(() => {
    workerRef.current?.postMessage({ type: "cancelAnalysis", requestId: diffReq.current });
    fdRequest.current = null;
    diffReq.current = ++reqId.current;
    liveSensRef.current = { keyA: null, keyB: null, pA: null, pB: null, A: null, B: null };
    setLiveSensTick((n) => n + 1);
    setDiffHits([]);
    setDiffNext(undefined);
    diffPairKey.current = null;
  }, []);

  const refreshDiff = useCallback(
    (metric: DiffMetric = diffMetric, rowText = diffRow, colText = diffCol, cursor = diffCursor, consumerOf = diffConsumer) => {
      const frame = displayedRef.current;
      const paused = !generateLive || timelineSnap.playback === "paused";
      const sourceA = frame?.A.source ?? null;
      const sourceB = frame?.B.source ?? null;
      if (!paused || inspectionState.computeBlocked || presentationCovered) {
        setDiffStatus("Differences need a matching paused pair.");
        setDiffHits([]);
        return;
      }
      if (!workerRef.current) return;
      if (generateLive || useLiveFrame) {
        if (!sourceA || !sourceB || frame?.A.status !== "ready" || frame?.B.status !== "ready") {
          setDiffStatus(sourceA && !sourceB ? "Differences need both sides A and B." : "Waiting for a matching inspection pair.");
          setDiffHits([]);
          return;
        }
      } else if (!result?.ok || result.sessionIdA == null || result.sessionIdB == null) {
        setDiffStatus("Run a comparison first.");
        return;
      }
      const rowSet = rowText.trim() !== "" && Number.isFinite(Number(rowText));
      const colSet = colText.trim() !== "" && Number.isFinite(Number(colText));
      if ([rowText, colText].some(v => v.trim() !== "" && (!Number.isInteger(Number(v)) || Number(v) < 0))) {
        workerRef.current.postMessage({ type: "cancelAnalysis", requestId: diffReq.current });
        diffReq.current = ++reqId.current;
        setDiffHits([]); setDiffNext(undefined); setDiffStatus("Indices must be non-negative integers.");
        return;
      }
      const requestId = ++reqId.current;
      diffReq.current = requestId;
      const scopeLayer = explorerSelected?.layer;
      const scopeStage = explorerSelected?.stage;
      // Only a component or tensor scope maps an operator to its input activation.
      const consumer = (diffScope === "component" || diffScope === "tensor") && colSet && (metric === "signFlip" || metric === "activation")
        ? LINEAR_SPECS.find(s => s.stage === scopeStage && s.layers.includes(scopeLayer ?? -1)) : undefined;
      const layer =
        diffScope === "model" ? undefined : diffScope === "block" ? (explorerBlock ?? scopeLayer) : scopeLayer;
      const stage = diffScope === "component" || diffScope === "tensor" ? scopeStage : undefined;
      setDiffOpen(true);
      setDiffHits([]);setDiffNext(undefined);setDiffStatus("Ranking…");
      diffPairKey.current = currentPairKey();
      workerRef.current.postMessage({
        type: "analyzeDifferences",
        requestId,
        runId: generateLive ? (timelineSnap.runId ?? 0) : (result?.runId ?? 0),
        sessionA: result?.sessionIdA ?? 0,
        sessionB: result?.sessionIdB ?? 0,
        positionA: sourceA?.p ?? positionA,
        positionB: sourceB?.p ?? positionB,
        sourceA: sourceA ?? undefined,
        sourceB: sourceB ?? undefined,
        layer: consumerOf ? consumerOf.layer : layer,
        stage: consumerOf ? undefined : consumer?.inStage ?? stage,
        consumerOf: consumerOf ?? undefined,
        metrics: [metric],
        filters: {
          col: (metric === "contribution" || metric === "activation" || metric === "signFlip") && colSet ? Number(colText) : (metric === "activation" || metric === "signFlip") && rowSet ? Number(rowText) : undefined,
          row: metric !== "activation" && metric !== "signFlip" && rowSet ? Number(rowText) : undefined,
          relative: diffRelative,
        },
        limit: 50,
        cursor,
      });
    },
    [presentationCovered, currentPairKey, diffCol, diffConsumer, diffCursor, diffMetric, diffRelative, diffRow, diffScope, explorerBlock, explorerSelected, generateLive, inspectionState.computeBlocked, positionA, positionB, result, timelineSnap.playback, timelineSnap.runId, useLiveFrame],
  );

  function openDiffHit(hit:DiffHit){
    const t=hit.target;
    const nav=navigationForHit(hit);
    remember();setViewMode("explorer");setDiffOpen(true);setExplorerDetail(null);
    setMatrixPickedFlat(null);setTraceTermIndex(undefined);
    setExplorerBlock(nav.layer);
    setExplorerLod(nav.lod);
    setExplorerNodeId(nav.ownerId);
    setSelection(nav.residual);
    if(nav.head!=null){setExplorerHead(nav.head);setAttHead(nav.head);setAttLayer(t.layer);}
    if(nav.operation){
      const stage=t.stage;
      const tensor=tensorPath(nav.ownerId,t.layer,stage,activePosition);
      setExplorerDetail({...tensor,mode:"operation",
        tensor: {...tensor.tensor!, head: t.head, t: t.t},
        outputIndex: t.t ?? nav.operation.outputIndex,termIndex:nav.operation.termIndex,rows:tensor.matrixSource==="weight"?tensor.cols:stage===7||stage===8?activePosition+1:tensor.rows,cols:1});
      setTraceTermIndex(nav.operation.termIndex);
      if(nav.operation.termIndex!=null && tensor.cols) setMatrixPickedFlat(nav.operation.outputIndex*tensor.cols+nav.operation.termIndex);
    }
    setExplorerFitToken(x=>x+1);
  }

  useEffect(() => {
    if (!result?.ok || !result.a || !result.b) return;
    const baseA = result.positionA ?? result.a.ids.length - 1;
    const baseB = result.positionB ?? result.b.ids.length - 1;
    if (positionA === baseA && positionB === baseB) return;
    setResult((p) => (p && p.sensitivityReady ? { ...p, sensitivityReady: false } : p));
  }, [positionA, positionB, result?.ok, result?.runId, result?.positionA, result?.positionB, result?.a, result?.b, result?.sensitivityReady]);

  useEffect(() => {
    const key = currentPairKey();
    if (diffPairKey.current && key !== diffPairKey.current) {
      cancelAnalyses();
      setDiffStatus("Ranking cleared after the inspected token changed.");
    }
    const live = liveSensRef.current;
    const keyA = displayed?.A.source ? `${sourceCacheKey(displayed.A.source)}:fd:h=0.002:central-v1` : null;
    const keyB = displayed?.B.source ? `${sourceCacheKey(displayed.B.source)}:fd:h=0.002:central-v1` : null;
    if (fdRequest.current && (fdRequest.current.a !== keyA || fdRequest.current.b !== keyB)) fdRequest.current = null;
    if ((live.A || live.B) && (live.keyA !== keyA || live.keyB !== keyB)) {
      liveSensRef.current = { keyA: null, keyB: null, pA: null, pB: null, A: null, B: null };
      setLiveSensTick((n) => n + 1);
      workerRef.current?.postMessage({ type: "cancelAnalysis", requestId: diffReq.current });
    }
  }, [cancelAnalyses, currentPairKey, displayed?.A.source, displayed?.B.source, displayed?.frameId]);

  useEffect(() => {
    if (timelineSnap.playback === "playing" || timelineSnap.playback === "scrubbing") {
      cancelAnalyses();
    }
  }, [cancelAnalyses, timelineSnap.playback]);

  const reset = useCallback(() => {
    setPromptA(DEFAULT_A);
    setPromptB(DEFAULT_B);
    if (shellMode === "generate") {
      timelineRef.current?.dispatch({
        type: "editDraft",
        patch: { promptA: DEFAULT_A, promptB: DEFAULT_B },
      });
      return;
    }
    setAcceptedInput(null);pendingInput.current=null;
    setResult(null);
    setError(null);
    setSelection(null);
    resetPositions();
    setAttHead(2);
    setAttLayer(4);
    setCameraReset((x) => x + 1);
  }, [resetPositions, shellMode]);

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
  const attentionRows = useMemo(
    () => attentionRowsFromSnapshots(snapAView, snapBView, inspectPosA, inspectPosB, attLayer, attHead),
    [snapAView, snapBView, inspectPosA, inspectPosB, attLayer, attHead],
  );
  const explorerEffectiveLod =
    explorerDetail?.mode === "operation" ? 4 : explorerDetail?.mode === "matrix" ? 3 : explorerLod;
  const canOpenMatrix = useMemo(() => {
    if (!explorerSelected) return false;
    const target = matrixOpenTarget(explorerSelected);
    if (!target) return false;
    const d = tensorPath(target.ownerId, target.layer, target.stage, visiblePosition);
    if (d.matrixSource !== "weight" && !activeSnap && !generateLive) return false;
    return true;
  }, [explorerSelected, visiblePosition, activeSnap, generateLive]);

  return (
    <>
    <div className={`gc-shell${focusMode ? " focus-mode" : ""}`}>
      <header className="gc-header">
        <div className="gc-brand">
          <span className="gc-logo" aria-hidden />
          <span className="gc-name">GlassCortex</span>
        </div>
        <nav className="gc-tabs" aria-label="View mode">
          <button
            type="button"
            className={viewMode === "fibers" ? "active" : ""}
            onClick={() => {
              const sameComponentView = explorerLod === 1 && !explorerDetail;
              if (viewMode !== "fibers" && !sameComponentView) setSelection(null);
              setViewMode("fibers");
              if (explorerLod !== 1 || explorerDetail) {
                base(1,null,null);
              }
            }}
          >
            Fibers
          </button>
          <button
            type="button"
            className={viewMode === "attention" ? "active" : ""}
            onClick={() => {
              setViewMode("attention");
            }}
          >
            Attention
          </button>
          <button
            type="button"
            className={viewMode === "explorer" ? "active" : ""}
            onClick={() => {

              setViewMode("explorer");
            }}
          >
            Explorer
          </button>
          <button type="button" title="Previous view" onClick={explorerBack}>←</button>
          <button type="button" title="Next view" onClick={()=>visit(true)}>→</button>
          <button type="button" title="Parent" onClick={up}>↑</button>
          <button type="button" title="Whole model" onClick={()=>onSemantic({type:"home"})}>Home</button>
          <button type="button" data-testid="toggle-tree" onClick={() => setHideTree((v) => !v)}>Tree</button>
          <button type="button" data-testid="toggle-inspector" onClick={() => setHideInspector((v) => !v)}>Inspector</button>
          <button type="button" data-testid="focus-mode" onClick={() => setFocusMode((v) => !v)}>Focus</button>
        </nav>
        <span className="gc-status">
          <span className="gc-dot" />
          Stories260K
        </span>
      </header>

      <div className={`gc-prompt-bar${shellMode === "generate" ? " gc-prompt-bar-gen" : ""}`}>
        <div className="gc-prompt gc-prompt-a">
          <textarea rows={1} wrap="off"
            id="prompt-a"
            className="gc-prompt-input"
            value={promptA}
            onChange={(e) => setPromptA(e.target.value)}
            aria-label="Prompt A"
          />
        </div>
        <div className="gc-prompt gc-prompt-b">
          <textarea rows={1} wrap="off"
            id="prompt-b"
            className="gc-prompt-input"
            value={promptB}
            onChange={(e) => setPromptB(e.target.value)}
            aria-label="Prompt B"
          />
        </div>
        <div className="gc-prompt-actions">
          <div className="gt-mode-switch gt-mode-switch-inline" role="tablist" aria-label="Prompt mode">
            <button
              type="button"
              role="tab"
              data-testid="mode-compare"
              aria-selected={shellMode === "compare"}
              className={shellMode === "compare" ? "on" : ""}
              onClick={() => requestShellMode("compare")}
            >
              Compare
            </button>
            <button
              type="button"
              role="tab"
              data-testid="mode-generate"
              aria-selected={shellMode === "generate"}
              className={shellMode === "generate" ? "on" : ""}
              onClick={() => requestShellMode("generate")}
            >
              Generate
            </button>
          </div>
          {shellMode === "generate" ? (
            <GenerationPromptControls
              snapshot={timelineSnap}
              dispatch={dispatchTimeline}
              generateDisabled={loading}
            />
          ) : (
            <button type="button" className="primary" disabled={loading || running} onClick={runCompare}>
              {running ? "Running…" : "Run"}
            </button>
          )}
          <button
            type="button"
            disabled={shellMode === "compare" && running}
            onClick={() => {
              setPromptA(promptB);
              setPromptB(promptA);
            }}
          >
            Swap
          </button>
          <button type="button" disabled={shellMode === "compare" && running} onClick={reset}>
            Reset
          </button>
          {shellMode === "compare" && running ? (
            <button type="button" onClick={() => {pendingInput.current=null;setRunning(false);setProgress(null);workerRef.current?.postMessage({ type: "cancel", runId: runIdRef.current });}}>
              Cancel
            </button>
          ) : null}
        </div>
      </div>

      <div className={`gc-subhead${shellMode === "generate" ? " gc-gen-subhead-wrap" : ""}`}>
        {shellMode === "generate" ? (
          <>
            {loading ? <p className="gc-progress">Loading WASM…</p> : null}
            <GenerationTimeline
              snapshot={timelineSnap}
              dispatch={dispatchTimeline}
              showToolbar={false}
              forceCompact={focusMode}
            />
          </>
        ) : (
          <>
            {result?.ok && result.a && result.b ? (
              <div className="gc-token-bars">
                <TokenStrip
                  side="A"
                  labels={result.a.tokenLabels}
                  ids={result.a.ids}
                  position={positionA}
                  onPick={(i) => pickToken("A", i)}
                />
                <TokenStrip
                  side="B"
                  labels={result.b.tokenLabels}
                  ids={result.b.ids}
                  position={positionB}
                  onPick={(i) => pickToken("B", i)}
                />
              </div>
            ) : null}
            {progress ? <p className="gc-progress">{progress}</p> : null}
            {error ? <p className="gc-error">{error}</p> : null}
            {loading ? <p className="gc-progress">Loading WASM…</p> : null}
          </>
        )}
      </div>

      <main className="gc-main gc-main-explorer">
          <div ref={shellRef} className={`gc-explorer-shell${hideTree || focusMode ? " hide-tree" : ""}${hideInspector || focusMode ? " hide-inspector" : ""}`}
            style={{ "--gc-tree-width": treeWidth == null ? undefined : `${treeWidth}px`, "--gc-inspector-width": inspectorWidth == null ? undefined : `${inspectorWidth}px` } as CSSProperties}
            data-testid="unified-shell">
            <aside className="gc-explorer-nav-col" aria-label="Explorer tree">
              <div className="gc-vocab-entry"><span>Input</span><button type="button" data-testid="open-input" onClick={()=>openInput()}>Text 3D</button><button type="button" onClick={()=>{remember();setInputOpen(false);setOutputView(null);setEmbeddingOpen(false);setVocabularyOpen(true);setVocabularyView(v=>({...v,surface:v.surface??"3d"}));setVocabularyFitToken(t=>t+1);setViewMode("explorer");}}>Vocabulary</button><button type="button" data-testid="open-embedding" onClick={()=>openEmbeddingLookup()}>Embedding</button>
                <button data-testid="open-output" onClick={()=>openOutput("overview")}>Output 3D</button></div>
              <ExplorerGraph
                lod={explorerLod}
                expandedBlock={explorerBlock}
                selectedNodeId={explorerNodeId}
                breadcrumbs={explorerCrumbs}
                onLodChange={(l)=>base(l,l===2?explorerBlock:null,l===2?explorerNodeId:null)}
                onCrumb={(level)=>{if(level===0)base(0,null,null);else if(level===1)base(1,null,null);else if(level===2&&explorerBlock!=null)base(2,explorerBlock,"block/"+explorerBlock);else if(level===3&&op)up();}}
                onExpandedBlockChange={setExplorerBlock}
                onSelectNode={(n) => {
                  onExplorerSelect(n);
                }}
                onExpandNode={onExplorerExpand}
                onBack={explorerBack}
                effectiveLod={explorerDetail?.mode === "operation" ? 4 : explorerDetail?.mode === "matrix" ? 3 : explorerLod}
                onOpenMatrix={canOpenMatrix ? () => openMatrixDetail() : undefined}
                matrixOpenEnabled={canOpenMatrix}
                onOpenOperation={() => {
                  if(explorerDetail?.mode==="matrix"&&matrixPickedFlat!=null){
                    const cols=explorerDetail.cols!;
                    onSemantic({type:"operation",ownerId:explorerDetail.ownerId,row:Math.floor(matrixPickedFlat/cols),col:matrixPickedFlat%cols});
                  }else setEncodingNote("Select a value first.");
                }}
                onDifferences={() => refreshDiff()}
                encoding={encoding}
                encodingNote={encodingNote}
                onEncoding={(next) => {
                  const level = explorerEffectiveLod;
                  if (next === "weights" && level < 2) {
                    setEncodingNote("Weights start at LOD2. The level stays unchanged.");
                    return;
                  }
                  encodingTouched.current = true;
                  setEncoding(next);
                  setEncodingNote("");
                }}
                dataSide={dataSide}
                sceneOverlay={sceneOverlay}
                onSceneOverlay={setSceneOverlay}
              />
            </aside>
            {divider("tree")}
            <section className="scene-stage" aria-label="Explorer 3D" data-presentation-covered={presentationCovered} data-presentation-error={presentation.failure ?? undefined} inert={presentationCovered}>
              {inputActive && <InputChrome panel={inputPanel} lag={displayed?.lag.label}/>}
              {outputPanel && <OutputChrome {...outputPanel}/>}
              {embedding3dActive ? (
                <EmbeddingChrome
                  visible
                  side={dataSide}
                  matrixMode={embeddingMatrixMode}
                  onMatrixMode={mode=>{if(mode!==embeddingMatrixMode){remember();setEmbeddingMatrixMode(mode)}}}
                  onFit={() => setEmbeddingFitToken((t) => t + 1)}
                  onReset={() => setEmbeddingResetToken((t) => t + 1)}
                  onFocusStation={setEmbeddingFocus}
                  scaleM={embedScaleM}
                  tokenId={dataSide === "B" ? embeddingIdB : embeddingIdA}
                  tokenIdB={embeddingIdB}
                  tokenText={(() => {
                    const id = dataSide === "B" ? embeddingIdB : embeddingIdA;
                    return id == null ? null : vocabulary?.[id]?.display ?? null;
                  })()}
                  dim={embeddingDim}
                  l0Status={embedL0Status}
                  weightsReady={!!embedMatrix}
                />
              ) : null}
              {dist3dActive && distStage && distField ? (
                <DistributionChrome
                  visible
                  stage={distStage}
                  side={dataSide}
                  view={distView}
                  onView={setDistView}
                  onFit={() => setDistFitToken((t) => t + 1)}
                  field={distField}
                  generateSelectedId={distStage==="prediction"?generateSelectedId:null}
                  visualScale={distVisualScale}
                  onVisualScale={setDistVisualScale}
                  entriesLabel={distField.argmax != null ? (vocabulary?.[distField.argmax]?.display ?? `ID ${distField.argmax}`) : null}
                />
              ) : null}
              <VocabularyExplorerChrome
                visible={vocabulary3dActive}
                view={vocabularyView}
                onView={setVocabularyView}
                entries={vocabulary}
                idsA={vocabularyIdsA}
                idsB={vocabularyIdsB}
                onFit={() => setVocabularyFitToken((t) => t + 1)}
                onFocusMatch={() => {
                  const rows = filterVocabularyEntries(vocabulary, vocabularyView.query, vocabularyView.filter, vocabUsageForFocus);
                  if (rows.length === 1) {
                    setVocabularySelected(rows[0].id);
                    setVocabularyFocusId(rows[0].id);
                  }
                }}
              />
              <VocabularyLabelOverlay visible={outputActive || vocabulary3dActive || dist3dActive || embedding3dActive} />
              <VocabularyPanel view={vocabularyView} onView={setVocabularyView} visible={vocabularyOpen && vocabularyView.surface === "table"} entries={vocabulary} idsA={vocabularyIdsA} idsB={vocabularyIdsB} selected={vocabularySelected} onSelect={setVocabularySelected} />
              {shellMode === "generate" && !inputActive ? (
                <InspectionDataSource
                  surface="scene"
                  shellMode={shellMode}
                  generateLive={generateLive}
                  hasCompare={!!result?.ok}
                  state={presentationState}
                />
              ) : null}
              {(viewMode === "explorer" || viewMode === "fibers") && encoding !== "structure" && !vocabulary3dActive && !dist3dActive && !embedding3dActive && !inputActive && !outputActive ? (
                viewMode==="explorer" && !explorerDetail && ioRoute(explorerNodeId) ? (
                  <aside className="gc-viz-legend gc-viz-legend--scene gc-viz-legend--compact" data-testid="viz-legend">
                    {dataSide==="diff"?"A / B":dataSide} · {({children:"Text → Pieces → IDs",text:"Graphemes · Unicode",pieces:"UTF-8 → Pieces · +20 prefix",ids:"Position → Piece → ID",lookup:"E → L0",table:"W · row = ID",overview:"L4 → RMS → W → z → P",matrix:"x × Wᵢ → Σ",rms:"x = g × h / RMS",logit:"z · linear",softmax:"P · linear",prediction:"Top 5 · P"})[ioRoute(explorerNodeId)!]}
                    <br/>{explorerNodeId?.startsWith("input")?"Gold · selection":(dataSide==="diff"?"Δ B−A · ":"")+"+ turquoise · − amber"}
                  </aside>
                ) : <VisualizationLegend
                  matrixScale={viewMode === "explorer" ? matrix?.scale : undefined}
                  encoding={encoding}
                  dataSide={dataSide}
                  overlay={sceneOverlay}
                  deltaAvailable={displayed?.deltaAvailable ?? false}
                  lod={viewMode === "explorer" ? explorerEffectiveLod : 1}
                  overflow={false}
                />
              ) : null}
              {(hideInspector || focusMode) && explorerDetail ? (
                <div className="gc-focus-card" data-testid="focus-card">
                  {explorerDetail.ownerId} · {explorerDetail.mode}
                  {explorerDetail.outputIndex != null ? ` [${explorerDetail.outputIndex}${explorerDetail.termIndex != null ? "," + explorerDetail.termIndex : ""}]` : ""}
                </div>
              ) : null}
              <GlassScene
                presentationKey={presentationKey}
                onPresented={presentation.drawn}
                onPresentationError={presentation.failed}
                sourceCurrent={displayed ? () =>
                  coordinatorRef.current?.store.getFrame()?.target.sourceEpoch === displayed.target.sourceEpoch
                  : undefined}
                sideA={pair?.a ?? null}
                sideB={pair?.b ?? null}
                dataSide={dataSide}
                viewMode={viewMode}
                encoding={encoding}
                snapA={snapAView}
                snapB={snapBView}
                deltaAvailable={displayed?.deltaAvailable ?? false}
                vocabulary={vocabularyOpen ? {
                  active: true,
                  surface: vocabularyView.surface,
                  entries: vocabulary,
                  idsA: vocabularyIdsA,
                  idsB: vocabularyIdsB,
                  selected: vocabularySelected,
                  onSelect: setVocabularySelected,
                  query: vocabularyView.query,
                  filter: vocabularyView.filter,
                  fitToken: vocabularyFitToken,
                  focusId: vocabularyFocusId,
                  onFocusConsumed: () => setVocabularyFocusId(null),
                  onFocusToken: (id) => { setVocabularySelected(id); setVocabularyFocusId(id); },
                } : undefined}
                input={inputActive?inputPanel.scene:undefined}
                output={outputPanel?{...outputPanel,rankingA,rankingB,entries:vocabulary,matrix:embedMatrix,fitToken:outputFit}:undefined}
                distribution={dist3dActive && distStage && distField ? {
                  active: true,
                  stage: distStage,
                  side: dataSide,
                  rankingA,
                  rankingB,
                  deltaAvailable: displayed?.deltaAvailable ?? false,
                  topN: rankingLimit,
                  entries: vocabulary,
                  selected: rankingCandidate,
                  onSelect: selectCandidate,
                  fitToken: distFitToken,
                  view: distView,
                  focusId: distFocusId,
                  onFocusConsumed: () => setDistFocusId(null),
                  onFocusToken: (id) => { setRankingCandidate(id); setMatrixPickedFlat(id); setDistFocusId(id); },
                  generateSelectedId:distStage==="prediction"?generateSelectedId:null,
                  heights: distField.heights,
                  visualScale: distVisualScale,
                  fitMinZ: distFitRange.minZ,
                  fitMaxZ: distFitRange.maxZ,
                } : undefined}
                embedding={embedding3dActive ? {
                  active: true,
                  entries: vocabulary,
                  idsA: embeddingIdsA,
                  idsB: embeddingIdsB,
                  labelsA: embeddingLabelsA,
                  labelsB: embeddingLabelsB,
                  side: dataSide,
                  selectedIdA: embeddingIdA,
                  selectedIdB: embeddingIdB,
                  positionA: embeddingPosA,
                  positionB: embeddingPosB,
                  dim: embeddingDim,
                  matrix: embedMatrix,
                  matrixMode: embeddingMatrixMode,
                  snapA: snapAView,
                  snapB: snapBView,
                  fitToken: embeddingFitToken,
                  resetToken: embeddingResetToken,
                  focusStation: embeddingFocus,
                  onFocusConsumed: () => setEmbeddingFocus(null),
                  onSelectPrompt: selectEmbeddingPrompt,
                  onSelectVocab: selectEmbeddingVocab,
                  onSelectCell: (row, col) => {
                    setEmbeddingDim(col);
                    if (dataSide !== "B") {
                      setEmbeddingIdA(row);
                      setEmbeddingPosA(resolvePromptPosition(embeddingIdsA, row, embeddingPosA, inspectPosA));
                    }
                    if (dataSide !== "A") {
                      setEmbeddingIdB(row);
                      setEmbeddingPosB(resolvePromptPosition(embeddingIdsB, row, embeddingPosB, inspectPosB));
                    }
                    setVocabularySelected(row);
                  },
                  onSelectDim: (j) => setEmbeddingDim(current => current === j ? null : j),
                } : undefined}
                explorer={viewMode === "explorer" && !vocabulary3dActive && !dist3dActive && !embedding3dActive && !inputActive && !outputActive ? {
                  lod: explorerLod,
                  expandedLayer: explorerBlock,
                  onLodChange: setExplorerLod,
                  selectedNodeId: explorerNodeId,
                  onSelectNode: onExplorerSelect,
                  onExpandNode: onExplorerExpand,
                  preview:{lanes:inputPanel.lanes,vocab:vocabulary,matrix:embedMatrix,a:displayed?.A.snapshot??null,b:displayed?.B.snapshot??null,side:dataSide,ra:rankingA,rb:rankingB,delta:displayed?.deltaAvailable??false,candidate:rankingCandidate,generated:generateSelectedId,j:outputDim,scales:finalScales},
                  fitToken: explorerFitToken,
                  detail: explorerDetail,
                  operationTrace,
                  operationTraceB,
                  snapA: snapAView,
                  snapB: snapBView,
                  embeddingRow,
                  matrix,
                  matrixPickedFlat,
                  onMatrixPick: (flat) => {
                    setMatrixPickedFlat(flat);
                  },
                  onPickTerm: pickOperationTerm,
                  matrixWeightShape,
                  linkMode,
                  encoding,
                  deltaAvailable: displayed?.deltaAvailable ?? false,
                  frameId: displayed?.frameId ?? null,
                  overlay: sceneOverlay,
                  parentSnapA: displayed?.parentA?.snapshot ?? null,
                  parentSnapB: displayed?.parentB?.snapshot ?? null,
                  clock: {
                    playback: timelineSnap.playback,
                    rate: timelineSnap.rate,
                    k: displayed?.target.k ?? timelineSnap.k,
                  },
                } : undefined}
                ioGestures={{
                  context:[inputActive,inputPanel.view.detail,inputPanel.scene.command.serial,outputView,outputFit,embeddingOpen,embeddingMatrixMode,embeddingFitToken,distStage,distFitToken,distView,vocabularyOpen,vocabularyFitToken].join("/"),
                  expand:inputActive&&!inputPanel.view.detail&&inputPanel.active?.pick?()=>inputPanel.detail(true):
                    outputActive&&outputView==="matrix"&&rankingCandidate!=null?()=>openOutput("dot"):
                    embeddingOpen&&embeddingMatrixMode==="overview"&&(dataSide==="B"?embeddingIdB:embeddingIdA)!=null?
                      ()=>{remember();setEmbeddingMatrixMode("detail")}:undefined
                }}
                onSemantic={onSemantic}
                attentionLayer={attLayer}
                attentionHead={explorerHead}
                selection={selection}
                onSelect={(sel) => {
                  setSelection(sel);
                  if (sel) setExplorerNodeId(`block/${sel.layer}`);
                }}
                topK={topK}
                adjacentOnly={adjacentOnly}
                minAbs={minAbs}
                fiberAnimate={fiberAnimate}
                cameraResetToken={cameraReset}
              />
              {(focusMode||hideInspector)&&explorerSelected&&<div className="nav-card">
                {explorerSelected.label} {explorerDetail?.mode==="operation"?("["+explorerDetail.outputIndex+"] · term "+(traceTermIndex??"—")):matrixPickedFlat!=null&&explorerDetail?("["+Math.floor(matrixPickedFlat/explorerDetail.cols!)+", "+matrixPickedFlat%explorerDetail.cols!+"]"):""}
                {!result?.ok && shellMode === "compare" && <button onClick={runCompare}>Run</button>}
              </div>}
            </section>
            {divider("inspector")}
            <aside className="gc-explorer-inspector-col" aria-label="Component inspector" data-presentation-covered={presentationCovered} data-presentation-error={presentation.failure ?? undefined} inert={presentationCovered}>
              {inputActive && <InputInspector panel={inputPanel}/>}
              {explorerSelected && ioRoute(explorerSelected.id) && !explorerDetail && !inputActive && !outputActive && !embeddingOpen && !vocabularyOpen && !dist3dActive && !explorerSelected.id.startsWith("input/") && !["output","output/final_rms","output/projection"].includes(explorerSelected.id) &&
                <button onClick={()=>onExplorerExpand(explorerSelected)}>Open {explorerSelected.label} in 3D</button>}
              {!inputActive && explorerNodeId?.startsWith("input/") && !embeddingOpen && !vocabularyOpen && <button onClick={()=>openInput(explorerNodeId==="input/ids"?4:explorerNodeId==="input/tokenizer"?3:0)}>Inspect text in 3D</button>}
              {outputPanel && <OutputInspector {...outputPanel}/>}
              {vocabularyOpen && vocabularySelected!=null && <button onClick={()=>openOutput("dot",vocabularySelected)}>Projection 3D · ID {vocabularySelected}</button>}
              {embedding3dActive && <button onClick={()=>openOutput("dot",(dataSide==="B"?embeddingIdB:embeddingIdA)??outputId,embeddingDim)}>Project this row</button>}
              {vocabularyOpen && <VocabularyInspector entry={vocabularySelected == null ? null : vocabulary?.[vocabularySelected] ?? null} idsA={vocabularyIdsA} idsB={vocabularyIdsB} matchesFilter={vocabularySelected == null || !vocabulary?.[vocabularySelected] ? true : filterVocabularyEntries([vocabulary[vocabularySelected]], vocabularyView.query, vocabularyView.filter, vocabUsageForFocus).length === 1} canRank={!!(displayed?.A.snapshot || displayed?.B.snapshot)} canEmbed={vocabularySelected != null} onRanking={(stage)=>{remember();setVocabularyOpen(false);setViewMode("explorer");setExplorerLod(1);setDistribution(stage==="logits"?"logit":stage as DistStage);setExplorerNodeId(`output/${stage}`);setExplorerDetail(null);setRankingCandidate(vocabularySelected);}} onEmbedding={()=>{if(vocabularySelected==null)return; openEmbeddingLookup(vocabularySelected);}} />}
              {embeddingOpen && !vocabularyOpen ? (
                <EmbeddingInspector
                  tokenTextB={embeddingIdB == null ? null : vocabulary?.[embeddingIdB]?.display ?? null}
                  tokenId={dataSide === "B" ? embeddingIdB : embeddingIdA}
                  tokenIdB={embeddingIdB}
                  tokenText={(() => {
                    const id = dataSide === "B" ? embeddingIdB : embeddingIdA;
                    return id == null ? null : vocabulary?.[id]?.display ?? null;
                  })()}
                  tokenClass={(() => {
                    const id = dataSide === "B" ? embeddingIdB : embeddingIdA;
                    return id == null ? null : vocabulary?.[id]?.tokenClass ?? null;
                  })()}
                  positionA={embeddingPosA}
                  positionB={embeddingPosB}
                  dim={embeddingDim}
                  side={dataSide}
                  embedA={embeddingDim != null ? embedRowA?.[embeddingDim] ?? null : null}
                  embedB={embeddingDim != null ? embedRowB?.[embeddingDim] ?? null : null}
                  l0A={embeddingDim != null ? l0CapA.values?.[embeddingDim] ?? null : null}
                  l0B={embeddingDim != null ? l0CapB.values?.[embeddingDim] ?? null : null}
                  l0StatusA={l0CapA.status}
                  l0StatusB={l0CapB.status}
                  deltaAvailable={displayed?.deltaAvailable ?? false}
                  canL0={embeddingPosA != null || embeddingPosB != null}
                  onVocabulary={() => {
                    remember();
                    setEmbeddingOpen(false);
                    setVocabularyOpen(true);
                    setVocabularyView((v) => ({ ...v, surface: v.surface ?? "3d" }));
                    setVocabularyFitToken((t) => t + 1);
                  }}
                  onL0={openEmbeddingL0}
                  onOpenMatrix={() => {
                    const n = nodeById(model, "embedding/table");
                    const id = dataSide === "B" ? embeddingIdB : embeddingIdA;
                    if (!n || id == null) return;
                    setEmbeddingOpen(false);
                    openMatrixDetail(n);
                    setMatrixPickedFlat(id * 64 + (embeddingDim ?? 0));
                  }}
                />
              ) : null}
              <div style={{display:inputActive || vocabularyOpen || embeddingOpen || outputActive ?"none":undefined}}>
              {shellMode === "generate" ? (
                <InspectionDataSource
                  surface="inspector"
                  shellMode={shellMode}
                  generateLive={generateLive}
                  hasCompare={!!result?.ok}
                  state={presentationState}
                  badges
                />
              ) : null}
              {viewMode === "fibers" && explorerSelected?.stage == null ? (
                <div data-testid="sensitivity-inspector" data-sensitivity-ready={sensView ? "1" : "0"}>
                  <div className="gc-inspector-head">
                    <span className="gc-inspector-title">SENSITIVITY</span>
                    {selection ? <span className="gc-inspector-crumb">L{selection.layer} / Dim {selection.dim}</span> : null}
                  </div>
                  {selection && selDetail ? (
                    <>
                      <p className="gc-inspector-meta" data-testid="fibers-activation">
                        Position A {Number.isFinite(selDetail.xA) ? inspectPosA : "N/A"} · B {Number.isFinite(selDetail.xB) ? inspectPosB : "N/A"} · Activation A={Number.isFinite(selDetail.xA) ? formatInspectScalar(selDetail.xA) : "N/A"}
                        {` · Activation B=${Number.isFinite(selDetail.xB) ? formatInspectScalar(selDetail.xB) : "N/A"} · Δ=${Number.isFinite(selDetail.dx) ? formatInspectScalar(selDetail.dx) : "N/A"}`}
                      </p>
                      {sensView && selDetail.incoming.length + selDetail.outgoing.length > 0 ? (
                        <>
                          <h4>Incoming</h4>
                          {selDetail.incoming.slice(0, 8).map((e) => (
                            <RankRow key={`in-${e.L}-${e.i}`} label={`L${e.L} : ${e.i}`} value={e.s} max={inMax} tone="cyan" />
                          ))}
                          <h4>Outgoing</h4>
                          {selDetail.outgoing.slice(0, 8).map((e) => (
                            <RankRow key={`out-${e.L}-${e.j}`} label={`L${e.L} : ${e.j}`} value={e.s} max={outMax} tone="amber" />
                          ))}
                        </>
                      ) : (
                        <p className="gc-inspector-meta">Sensitivity ranks appear after Compute sensitivity.</p>
                      )}
                    </>
                  ) : (
                    <p className="gc-inspector-meta">{selection ? "Activation unavailable for this token." : "Pick a residual on the LOD1 panels, or use Jump to. Sensitivity is not a weight."}</p>
                  )}
                </div>
              ) : null}
              {viewMode === "attention" ? (
                <AttentionPresentation
                  layer={attLayer}
                  head={attHead}
                  positionA={inspectPosA}
                  positionB={inspectPosB}
                  rows={
                    snapAView || snapBView || generateLive
                      ? attentionRows
                      : null
                  }
                  statusA={displayed?.A.status ?? "absent"}
                  statusB={displayed?.B.status ?? "absent"}
                  reasonA={displayed?.A.reason}
                  reasonB={displayed?.B.reason}
                  deltaAvailable={displayed?.deltaAvailable ?? !!(snapAView && snapBView)}
                  blockedReason={
                    !generateLive && !result?.ok
                      ? "Run a comparison to read attention rows."
                      : generateLive && !snapAView && !snapBView
                        ? "Waiting for inspection frame…"
                        : null
                  }
                  onPickToken={pickInspectToken}
                  onHeadChange={(h) => {
                    setAttHead(h);
                    setExplorerHead(h);
                  }}
                  headCount={pair?.a?.attention.length ?? 8}
                />
              ) : null}
              {viewMode === "explorer" || explorerSelected?.stage != null ? (
              <>
              {hasLinearMatrixOperands(explorerDetail) ? (
                <label className="gc-inspector-meta">
                  Connections
                  <select
                    data-testid="lod3-links"
                    aria-label="LOD3 connections"
                    value={linkMode}
                    onChange={(e) => {
                      const mode = e.target.value as typeof linkMode;
                      setLinkMode(mode);
                      const cols = matrixWeightShape?.cols ?? 64;
                      if ((mode === "row" || mode === "filtered") && (matrixPickedFlat == null || matrixPickedFlat < 0)) {
                        setMatrixPickedFlat(28 * cols);
                      }
                      if (mode === "column" && (matrixPickedFlat == null || matrixPickedFlat < 0)) {
                        setMatrixPickedFlat(3);
                      }
                    }}
                  >
                    <option value="selected">Selected</option>
                    <option value="row">Row</option>
                    <option value="column">Column</option>
                    <option value="filtered">Filtered</option>
                    <option value="all">All</option>
                  </select>
                </label>
              ) : null}
              {explorerDetail?.mode === "operation" && operationTrace && explorerDetail.termIndex != null && explorerDetail.tensor ? (
                <PinnedValueTable
                  trace={operationTrace}
                  traceA={traceA}
                  traceB={operationTraceB}
                  termIndex={explorerDetail.termIndex}
                  snap={snapAView}
                  snapOther={snapBView}
                  layer={explorerDetail.tensor.layer}
                  stage={explorerDetail.tensor.stage}
                />
              ) : null}
              {diffOpen ? (
                <DifferenceInspector
                  metric={diffMetric}
                  scope={diffScope}
                  relative={diffRelative}
                  row={diffRow}
                  col={diffCol}
                  hits={diffHits}
                  status={diffStatus}
                  hasPrev={diffCursor > 0}
                  hasNext={diffNext != null}
                  onMetric={(m) => {
                    setDiffMetric(m);
                    setDiffConsumer(null);
                    setDiffRow("");setDiffCol("");
                    setDiffCursor(0);
                    refreshDiff(m, "", "", 0, null);
                  }}
                  onScope={(s) => {
                    setDiffScope(s);setDiffConsumer(null);
                    setDiffHits([]);setDiffNext(undefined);setDiffStatus("Update to apply scope.");
                    diffReq.current = ++reqId.current;setDiffCursor(0);
                  }}
                  onRelative={(v) => {
                    setDiffRelative(v);
                    setDiffHits([]);setDiffNext(undefined);setDiffStatus("Update to apply scale.");
                    diffReq.current = ++reqId.current;setDiffCursor(0);
                  }}
                  onRow={(v) => { setDiffRow(v); setDiffHits([]); setDiffNext(undefined); setDiffStatus("Update to apply filters."); diffReq.current = ++reqId.current; }}
                  onCol={(v) => { setDiffCol(v); setDiffHits([]); setDiffNext(undefined); setDiffStatus("Update to apply filters."); diffReq.current = ++reqId.current; }}
                  onRefresh={() => {
                    setDiffCursor(0);
                    refreshDiff(diffMetric, diffRow, diffCol, 0);
                  }}
                  onPrev={() => {
                    const next = Math.max(0, diffCursor - 50);
                    setDiffCursor(next);
                    refreshDiff(diffMetric, diffRow, diffCol, next);
                  }}
                  onNext={() => {
                    if (diffNext == null) return;
                    setDiffCursor(diffNext);
                    refreshDiff(diffMetric, diffRow, diffCol, diffNext);
                  }}
                  onCancel={() => workerRef.current?.postMessage({ type: "cancelAnalysis", requestId: diffReq.current })}
                  onOpen={openDiffHit}
                  onUsedBy={(hit) => {
                    const i = hit.target.outputIndex ?? hit.target.flat;
                    if (i == null) return;
                    const j = Number(diffRow);
                    const consumer = LINEAR_SPECS.find(s => s.stage === explorerSelected?.stage && s.inStage === hit.target.stage);
                    if (consumer && explorerSelected?.layer === hit.target.layer && diffRow.trim() && Number.isInteger(j) && j >= 0 && j < consumer.rows && i >= 0 && i < consumer.cols) {
                      explainPickedValue(j, i, explorerSelected);
                      return;
                    }
                    commitEntry(currentEntry());
                    const source = { layer: hit.target.layer, stage: hit.target.stage };
                    setDiffConsumer(source);
                    setDiffMetric("contribution");
                    setDiffRow("");
                    setDiffCol(String(i));
                    setDiffCursor(0);
                    refreshDiff("contribution", "", String(i), 0, source);
                  }}
                />
              ) : null}
              <div data-testid="address" data-owner={explorerNodeId} data-mode={explorerDetail?.mode??"structure"} data-frame-id={displayed?.frameId ?? ""}>
                {explorerDetail && <strong>{explorerDetail.matrixSource==="weight"?"Weights":"Activations"} · {explorerDetail.ownerId}</strong>}
                {pendingOperation && <p role="status">Updating component {pendingOperation.outputIndex}; showing previous component {op?.outputIndex}.</p>}
                {operationTrace && <p data-testid="nav-result">{(dataSide === "diff" && operationTraceB
                  ? operationTraceB.resultValue - operationTrace.resultValue : operationTrace.resultValue).toPrecision(9)}</p>}
                {explorerDetail?.tensor?.t != null && <span>H{explorerDetail.tensor.head} t{explorerDetail.tensor.t}
                  {displayed?.detail.status === "unavailable" && <>
                    {!displayed.detail.traceA && " · A N/A"}{!displayed.detail.traceB && " · B N/A"}
                  </>}
                </span>}
                {!result?.ok && shellMode === "compare" && <button onClick={runCompare} disabled={loading||running}>Run to inspect activations</button>}
                {explorerDetail?.mode==="matrix" && matrixPickedFlat!=null && <p>
                  [{Math.floor(matrixPickedFlat/explorerDetail.cols!)}, {matrixPickedFlat%explorerDetail.cols!}]
                  {matrixWeightA ? " "+matrixWeightA[matrixPickedFlat]?.toPrecision(6) : " "+pickedScalar}
                </p>}
              </div>
              {explorerNodeId==="output" && <button onClick={()=>openOutput("overview")}>Output head 3D</button>}
              {explorerNodeId==="output/final_rms" && <button onClick={()=>openOutput("rms",outputId,explorerDetail?.outputIndex??(explorerDetail?.mode==="matrix"?matrixPickedFlat:outputDim))}>Final RMSNorm 3D</button>}
              {explorerNodeId==="output/projection" && <button onClick={()=>{
                const flat=explorerDetail?.mode==="matrix"?matrixPickedFlat:null;
                openOutput("matrix",flat==null?outputId:Math.floor(flat/EMBED_DIM),flat==null?outputDim:flat%EMBED_DIM);
              }}>Shared projection 3D</button>}
              {op?.tensor?.stage===19 && op.outputIndex!=null &&
                <button onClick={()=>openOutput("dot",op.outputIndex,traceTermIndex??outputDim)}>Projection 3D · ID {op.outputIndex}</button>}
              {viewMode === "explorer" && explorerDetail?.mode !== "operation" && ["output", "output/logits", "output/softmax", "output/prediction"].includes(explorerNodeId ?? "") && <RankingPanel onProjection={id=>openOutput("dot",id)}
                vocabulary={vocabulary} onVocabulary={(id)=>{remember();setVocabularySelected(id);setVocabularyOpen(true);setVocabularyView(v=>({...v,surface:v.surface??"3d"}));setVocabularyFitToken(t=>t+1);}}
                stage={explorerNodeId === "output/logits" ? "logit" : "probability"} a={displayed?.A.snapshot ?? null} b={displayed?.B.snapshot ?? null} side={dataSide} deltaAvailable={displayed?.deltaAvailable ?? false}
                selected={rankingCandidate} onSelect={selectCandidate}
                limit={rankingLimit} onLimit={setRankingLimit}
                onExplain={(id, kind) => { setRankingCandidate(id); setMatrixPickedFlat(id); explainPickedValue(id, undefined, nodeById(model, kind === "logit" ? "output/logits" : "output/softmax")); }} />}
              <ComponentInspector
                nodeId={explorerNodeId}
                nodeLabel={explorerSelected?.label ?? "Model"}
                layer={explorerSelected?.layer??(stage!=null?-1:undefined)}
                stage={stage}
                head={explorerSelected?.stage === 8 && !explorerDetail ? explorerHead : -1}
                side={dataSide === "B" ? "B" : "A"}
                dataSide={dataSide}
                position={inspectPosA}
                positionOther={inspectPosB}
                snap={snapAView}
                snapOther={snapBView}
                onNavigateNode={(id) => {
                  const n = nodeById(buildModelGraph(), id);
                  if (n) onExplorerSelect(n);
                }}
                onPickToken={pickInspectToken}
                onHeadChange={(h) => {
                  setExplorerHead(h);
                  setAttHead(h);
                }}
                onExplainIndex={(i,col)=>explainPickedValue(stage===8&&!explorerDetail?explorerHead*(activePosition+1)+i:i,col)}
                onOpenMatrix={canOpenMatrix ? () => openMatrixDetail() : undefined}
                operationPickedIndex={requestedOp?.tensor && requestedOp.outputIndex != null ? (requestedOp.tensor.stage === 7 || requestedOp.tensor.stage === 8 ? (requestedOp.tensor.head ?? 0) * (visiblePosition + 1) + requestedOp.outputIndex : requestedOp.outputIndex) : null}
                onPickOperationIndex={op ? pickOperationOutput : undefined}
                matrixPickedFlat={matrixPickedFlat}
                activationMatrixCols={explorerDetail?.mode === "matrix" && explorerDetail.matrixSource === "activation" ? explorerDetail.cols : null}
                onPickActivationMatrix={setMatrixPickedFlat}
                matrixShape={(result?.ok || generateLive) && explorerDetail?.tensor?.layer!==-1?matrixWeightShape:null}
                matrix={matrix}
                matrixValues={matrixWeightA}
                operationTrace={operationTrace}
                operationTraceA={traceA}
                operationTraceB={operationTraceB}
                operationLoading={operationLoading}
                operationError={operationError}
                traceTermIndex={traceTermIndex}
                onTraceTermIndex={pickOperationTerm}
                selection={selection}
                deltaAvailable={displayed?.deltaAvailable ?? false}
              />
              </>
              ) : null}
              </div>
            </aside>
          </div>
      </main>

      <footer className="gc-footer">
        <div className="gc-footer-left">
          {viewMode === "fibers" ? (
            <>
              <button
                type="button"
                data-testid="compute-sensitivity"
                disabled={
                  running ||
                  inspectionState.computeBlocked ||
                  (generateLive
                    ? timelineSnap.playback !== "paused" || !displayed?.A.source
                    : !result?.ok)
                }
                onClick={() => {
                  if (!workerRef.current) return;
                  const frame = displayedRef.current;
                  if (!frame?.A.source) return;
                  fdRequest.current = {
                    run: frame.A.source.runId,
                    a: sourceCacheKey(frame.A.source) + ":fd:h=0.002:central-v1",
                    b: frame.B.source ? sourceCacheKey(frame.B.source) + ":fd:h=0.002:central-v1" : null,
                  };
                  if (generateLive) {
                    if (!frame?.A.source || timelineSnap.playback !== "paused") return;
                    const runId = timelineSnap.runId ?? 0;
                    analysisRunIdRef.current = runId;
                    workerRef.current.postMessage({
                      type: "computeFibers",
                      runId,
                      positionA: frame.A.source.p,
                      positionB: frame.B.source?.p ?? frame.A.source.p,
                      sourceA: frame.A.source,
                      sourceB: frame.B.source ?? undefined,
                      sides: frame.B.source ? "AB" : "A",
                    });
                    return;
                  }
                  if (!result?.ok) return;
                  analysisRunIdRef.current = result.runId;
                  workerRef.current.postMessage({
                    type: "computeFibers",
                    runId: result.runId,
                    positionA,
                    positionB,
                    sourceA: frame?.A.source ?? undefined,
                    sourceB: frame?.B.source ?? undefined,
                    sides: "AB",
                  });
                }}
              >
                Compute sensitivity
              </button>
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
                {Array.from({ length: 8 }, (_, h) => (
                  <option key={h} value={h}>
                    H{h}
                  </option>
                ))}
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
                  if (!Number.isNaN(d) && !Number.isNaN(l)) {
                    setOutputView(null);
                    setSelection({ layer: l, dim: d });
                    setExplorerNodeId(`block/${l}`);
                    setExplorerLod(1);
                    setExplorerDetail(null);
                  }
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
        <button type="button" className="ghost" onClick={inputActive?()=>inputPanel.fit():resetCamera}>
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
    <NavigationDebugOverlay />
    <NavigationCanvasRecorder />
    <NavigationRecorderHud />
    {navDiagSettings.boundingBoxes || navDiagSettings.raycastHit || navDiagSettings.semanticZoomCandidate ? (
      <NavigationDiagnosticCanvas />
    ) : null}
    </>
  );
}
