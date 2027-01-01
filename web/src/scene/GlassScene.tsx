import {explorerViewCamera} from "./explorerZoom";
import {IoGestures} from "./IoGestures";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import {
  Vector3,
  ACESFilmicToneMapping,
  NoToneMapping,
  OrthographicCamera,
  PerspectiveCamera,
  SRGBColorSpace,
  AmbientLight,
  Color,
  DirectionalLight,
} from "three";
import { InputScene, type InputSceneProps } from "../io/InputScene";
import { OutputScene, type OutputProps } from "../io/OutputScene";
import { CameraExportBridge } from "./CameraExport";
import type { RunResult } from "../worker/types";
import { buildFiberList, sensAt } from "../sensitivity";
import {
  computeGlobalStrengthMax,
  mapComponents,
  mapFibersToVisual,
} from "../visual/mapping";
import { sceneFocus } from "./layoutRuntime";
import { diagnosticView, frameOrtho, framePerspectiveCamera } from "./cameraFit";
import { FiberInstancedRenderer } from "./FiberInstancedRenderer";
import { GlassPanels } from "./GlassPanels";
import { ComponentField } from "./ComponentField";
import { GlassFloor } from "./GlassFloor";
import { SelectionRing } from "./SelectionRing";
import { ExplorerScene3D } from "./ExplorerScene3D";
import { type ModelNode } from "../inspection/modelGraph";
import type { PositionSnapshot } from "../inspection/types";
import type { ExplorerDetailPath } from "./explorerNavTypes";
import type { OperationTrace } from "../inspection/operationTrace";
import { NavigationRig, type SemanticCommand } from "./NavigationRig";
import { NavigationDiagnosticGraphics } from "../navigation/NavigationDiagnosticGraphics";
import { NavigationCameraRecorder } from "../navigation/NavigationCameraRecorder";
import type { DataSide, SceneSelection, ViewMode } from "./sceneTypes";
import { getRenderSettings, renderSettingsStore } from "../render/renderSettingsStore";
import { sceneStats } from "../render/sceneStats";
import { VocabularyGrid3D } from "../io/VocabularyGrid3D";
import { VocabularyNavigation } from "../io/VocabularyNavigation";
import { DistributionGrid3D } from "../io/DistributionGrid3D";
import { DistributionNavigation } from "../io/DistributionNavigation";
import { EmbeddingLookup3D } from "../io/EmbeddingLookup3D";
import { EmbeddingNavigation } from "../io/EmbeddingNavigation";
import type { EmbedSide } from "../io/embedding";
import type { EmbedStation, MatrixViewMode } from "../io/embeddingLayout";
import { vocabUserOrbit } from "../io/vocabularyCamera";
import type { VocabularyEntry } from "../io/vocabulary";
import type { Ranking } from "../io/ranking";
import type { DistSide, DistStage, DistView, DistVisualScale } from "../io/distributionField";
import {
  collectStaticGpuDiagnostics,
  gpuDiagnostics,
  updateGpuDiagnosticsPerf,
} from "../render/gpuDiagnostics";

export type { DataSide, SceneSelection, ViewMode } from "./sceneTypes";

export type VocabularySceneBinding = {
  active: boolean;
  surface: "3d" | "table";
  entries: VocabularyEntry[] | null;
  idsA: readonly number[] | null;
  idsB: readonly number[] | null;
  selected: number | null;
  onSelect: (id: number) => void;
  query: string;
  filter: string;
  fitToken: number;
  focusId: number | null;
  onFocusConsumed: () => void;
  onFocusToken: (id: number) => void;
};

export type DistributionSceneBinding = {
  active: boolean;
  stage: DistStage;
  side: DistSide;
  rankingA: Ranking | null;
  rankingB: Ranking | null;
  deltaAvailable: boolean;
  topN: number;
  entries: VocabularyEntry[] | null;
  selected: number | null;
  onSelect: (id: number) => void;
  fitToken: number;
  view: DistView;
  focusId: number | null;
  onFocusConsumed: () => void;
  onFocusToken: (id: number) => void;
  generateSelectedId: number | null;
  heights: Float32Array | null;
  visualScale: DistVisualScale;
  fitMinZ: number;
  fitMaxZ: number;
};

export type EmbeddingSceneBinding = {
  active: boolean;
  entries: VocabularyEntry[] | null;
  idsA: readonly number[] | null;
  idsB: readonly number[] | null;
  labelsA: readonly string[] | null;
  labelsB: readonly string[] | null;
  side: EmbedSide;
  selectedIdA: number | null;
  selectedIdB: number | null;
  positionA: number | null;
  positionB: number | null;
  dim: number | null;
  matrix: Float32Array | null;
  matrixMode: MatrixViewMode;
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  fitToken: number;
  resetToken: number;
  focusStation: EmbedStation | null;
  onFocusConsumed: () => void;
  onSelectPrompt: (side: "A" | "B", position: number) => void;
  onSelectVocab: (id: number) => void;
  onSelectCell: (row: number, col: number) => void;
  onSelectDim: (dim: number) => void;
};

type ExplorerOverlay = {
  preview?:import("./IoPreview").PreviewData;
  lod: 0 | 1 | 2;
  expandedLayer: number | null;
  onLodChange?: (lod: 0 | 1 | 2) => void;
  selectedNodeId: string | null;
  onSelectNode: (node: ModelNode | null) => void;
  onExpandNode: (node: ModelNode) => void;
  fitToken: number;
  detail: ExplorerDetailPath | null;
  operationTrace: OperationTrace | null;
  operationTraceB?: OperationTrace | null;
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  embeddingRow?:number;
  matrix: import("../inspection/matrixDisplay").MatrixDisplay | null;
  matrixPickedFlat: number | null;
  onMatrixPick: (flatIndex: number) => void;
  onPickTerm?: (index: number) => void;
  matrixWeightShape: { rows: number; cols: number } | null;
  linkMode?: import("./matrixLinks").MatrixLinkMode;
  encoding?: "structure" | "activations" | "weights";
  deltaAvailable?: boolean;
  frameId?: number | null;
  overlay?: "none" | "temporal";
  parentSnapA?: PositionSnapshot | null;
  parentSnapB?: PositionSnapshot | null;
  clock?: import("./liveGpu").LiveGpuClock;
};

type Props = {
  sourceCurrent?: () => boolean;
  presentationKey?: string;
  onPresented?: (key: string) => void;
  onPresentationError?: (message: string) => void;
  sideA: RunResult | null;
  sideB: RunResult | null;
  dataSide: DataSide;
  viewMode: ViewMode;
  explorer?: ExplorerOverlay;
  attentionLayer: number;
  attentionHead: number;
  selection: SceneSelection;
  onSelect: (sel: SceneSelection) => void;
  topK: number;
  adjacentOnly: boolean;
  minAbs: number;
  fiberAnimate: boolean;
  cameraResetToken: number;
  ioGestures?:{context:string;expand?:()=>void};
  onSemantic?: (cmd: SemanticCommand) => void;
  encoding?: "structure" | "activations" | "weights";
  snapA?: PositionSnapshot | null;
  snapB?: PositionSnapshot | null;
  deltaAvailable?: boolean;
  vocabulary?: VocabularySceneBinding;
  distribution?: DistributionSceneBinding;
  output?: OutputProps;
  input?: InputSceneProps;
  embedding?: EmbeddingSceneBinding;
};

function sensitivityFor(
  sideA: RunResult | null,
  sideB: RunResult | null,
  dataSide: DataSide,
): Float32Array | null {
  if (dataSide === "A") return sideA?.sensitivity ?? null;
  if (dataSide === "B") return sideB?.sensitivity ?? null;
  if (!sideA?.sensitivity || !sideB?.sensitivity) return null;
  const d = new Float32Array(sideA.sensitivity.length);
  for (let i = 0; i < d.length; i++) d[i] = sideB.sensitivity[i] - sideA.sensitivity[i];
  return d;
}

function Environment({ disableFog = false }: { disableFog?: boolean }) {
  const { scene } = useThree();
  const amb = useRef<AmbientLight>(null);
  const dir = useRef<DirectionalLight>(null);
  const e0 = getRenderSettings().environment;
  useFrame(() => {
    const e = getRenderSettings().environment;
    if (scene.background && "set" in scene.background) {
      (scene.background as Color).set(e.background);
    }
    if (disableFog) {
      scene.fog = null;
    } else if (scene.fog && "near" in scene.fog) {
      scene.fog.color.set(e.background);
      scene.fog.near = e.fogNear;
      scene.fog.far = e.fogFar;
    }
    if (amb.current) amb.current.intensity = e.ambient;
    if (dir.current) {
      dir.current.intensity = e.dirIntensity;
      dir.current.color.set(e.dirColor);
      dir.current.position.set(e.dirX, e.dirY, e.dirZ);
    }
  });
  return (
    <>
      <color attach="background" args={[e0.background]} />
      {!disableFog ? <fog attach="fog" args={[e0.background, e0.fogNear, e0.fogFar]} /> : null}
      <ambientLight ref={amb} intensity={e0.ambient} />
      <directionalLight
        ref={dir}
        position={[e0.dirX, e0.dirY, e0.dirZ]}
        intensity={e0.dirIntensity}
        color={e0.dirColor}
      />
    </>
  );
}

const ortho = diagnosticView(window.location.search);

function SceneContent(props: Props) {
  const {gl}=useThree();
  useEffect(()=>{
    if(!props.ioGestures)return;
    const canvas=gl.domElement;
    // Touch pinch shares the wheel path. OrbitControls zoom stays disabled.
    let distance=0;
    const move=(e:TouchEvent)=>{
      if(e.touches.length!==2){distance=0;return}
      const [a,b]=[e.touches[0],e.touches[1]];
      const next=Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY);
      if(distance>0&&next>0&&Math.abs(next-distance)>.25){
        canvas.dispatchEvent(new WheelEvent("wheel",{bubbles:true,cancelable:true,
          clientX:(a.clientX+b.clientX)/2,clientY:(a.clientY+b.clientY)/2,
          deltaY:Math.log(distance/next)/.0016}));
      }
      distance=next;
    };
    canvas.addEventListener("touchmove",move,{passive:true});
    canvas.addEventListener("touchend",move);
    return ()=>{canvas.removeEventListener("touchmove",move);canvas.removeEventListener("touchend",move)};
  },[gl,!!props.ioGestures]);
  const [vocabHover, setVocabHover] = useState<number | null>(null);
  const vocab3d = !!(props.vocabulary?.active && props.vocabulary.surface === "3d");
  const embed3d = !!(!vocab3d && props.embedding?.active);
  const dist3d = !!(!vocab3d && !embed3d && props.distribution?.active);
  const isolated3d = !!props.input || !!props.output || vocab3d || embed3d || dist3d;
  // The R3F root may commit later than the DOM. Retire the old run before
  // its next draw, even while the replacement scene is still being built.
  const dataGroup = useRef<import("three").Group>(null);
  // Preserve the last projected owner while the full Explorer unmounts.
  const entrance=useRef({active:false,wasModel:false,start:0,x:0,y:0,scale:1});
  const point=useMemo(()=>new Vector3(),[]);
  useFrame(({camera,controls,scene})=>{
    const group=dataGroup.current,m=entrance.current;
    if(!group||!controls)return;
    const target=(controls as unknown as {target:Vector3}).target;
    if(!isolated3d){
      group.position.set(0,0,0);group.scale.setScalar(1);
      m.wasModel=!!props.explorer&&!props.explorer.detail;
      m.active=false;
      const owner=props.explorer?.selectedNodeId;
      if(!m.wasModel||!owner){m.scale=1;return}
      const tile=scene.getObjectByName("preview/"+owner);
      if(!tile){m.scale=1;return}
      tile.getWorldPosition(point);
      const distance=point.distanceTo(camera.position);
      point.project(camera);
      m.x=point.x;m.y=point.y;
      m.scale=Math.abs(m.x)<1&&Math.abs(m.y)<1&&Math.abs(point.z)<1?
        Math.min(.9,Math.max(.09,(Number(tile.userData.span)*camera.projectionMatrix.elements[5])/(2*distance))):1;
      return;
    }
    if(m.wasModel){
      m.wasModel=false;
      m.active=!explorerViewCamera.skipEntrance&&m.scale<1&&!matchMedia("(prefers-reduced-motion: reduce)").matches;
      explorerViewCamera.skipEntrance=false;
      m.start=performance.now();
    }
    if(!m.active)return;
    const t=Math.min(1,(performance.now()-m.start)/380);
    const remaining=(1-t)**3;
    const scale=1-(1-m.scale)*remaining;
    point.copy(target).project(camera);
    point.x+=(m.x-point.x)*remaining;
    point.y+=(m.y-point.y)*remaining;
    group.position.copy(point.unproject(camera)).addScaledVector(target,-scale);
    group.scale.setScalar(scale);
    if(t===1){group.position.set(0,0,0);m.active=false}
  });
  useEffect(()=>{
    const interrupt=()=>{
      entrance.current.active=false;
      dataGroup.current?.scale.setScalar(1);
      dataGroup.current?.position.set(0,0,0);
    };
    const host=gl.domElement.parentElement!;
    host.addEventListener("pointerdown",interrupt,true);
    host.addEventListener("wheel",interrupt,true);
    return ()=>{host.removeEventListener("pointerdown",interrupt,true);host.removeEventListener("wheel",interrupt,true)};
  },[gl]);
  useFrame(() => {
    if (dataGroup.current) dataGroup.current.visible = props.sourceCurrent?.() ?? true;
  });

  const layoutRev = useSyncExternalStore(
    (fn) => renderSettingsStore.subscribe(fn),
    () => renderSettingsStore.layoutRevision,
  );

  const sens = sensitivityFor(props.sideA, props.sideB, props.dataSide);
  const diffSens = useMemo(() => {
    if (!props.sideA?.sensitivity || !props.sideB?.sensitivity) return null;
    const d = new Float32Array(props.sideA.sensitivity.length);
    for (let i = 0; i < d.length; i++) d[i] = props.sideB.sensitivity[i] - props.sideA.sensitivity[i];
    return d;
  }, [props.sideA, props.sideB]);

  const strengthMax = useMemo(
    () =>
      computeGlobalStrengthMax(
        props.sideA?.sensitivity ?? null,
        props.sideB?.sensitivity ?? null,
        diffSens,
      ),
    [props.sideA, props.sideB, diffSens],
  );

  const edges = useMemo(() => {
    if (props.viewMode !== "fibers" || !sens) return [];
    return buildFiberList(sens, {
      adjacentOnly: props.selection ? false : props.adjacentOnly,
      topK: props.topK,
      minAbs: props.minAbs,
      highlightLayer: props.selection?.layer,
      highlightDim: props.selection?.dim,
    });
  }, [
    sens,
    props.viewMode,
    props.adjacentOnly,
    props.topK,
    props.minAbs,
    props.selection,
    layoutRev,
  ]);

  const fibers = useMemo(
    () => mapFibersToVisual(edges, props.selection, strengthMax.global, props.dataSide),
    [edges, props.selection, strengthMax.global, props.dataSide, layoutRev],
  );

  const components = useMemo(
    () =>
      mapComponents(props.sideA, props.sideB, props.dataSide, props.selection, edges, {
        encoding: props.encoding ?? props.explorer?.encoding ?? "structure",
        snapA: props.snapA ?? props.explorer?.snapA ?? null,
        snapB: props.snapB ?? props.explorer?.snapB ?? null,
        deltaAvailable: props.deltaAvailable ?? props.explorer?.deltaAvailable ?? false,
      }),
    [
      props.sideA,
      props.sideB,
      props.dataSide,
      props.selection,
      edges,
      layoutRev,
      props.encoding,
      props.snapA,
      props.snapB,
      props.deltaAvailable,
      props.explorer?.encoding,
      props.explorer?.snapA,
      props.explorer?.snapB,
      props.explorer?.deltaAvailable,
    ],
  );

  return (
    <>
      <NavigationCameraRecorder />
      <Environment disableFog={isolated3d} />
      {!ortho && !isolated3d && <GlassFloor />}
      <group ref={dataGroup}>
      {props.input && <InputScene {...props.input} />}
      {props.output && <OutputScene {...props.output} />}
      {vocab3d && props.vocabulary ? (
        <VocabularyGrid3D
          entries={props.vocabulary.entries}
          idsA={props.vocabulary.idsA}
          idsB={props.vocabulary.idsB}
          query={props.vocabulary.query}
          filter={props.vocabulary.filter}
          selected={props.vocabulary.selected}
          onSelect={props.vocabulary.onSelect}
          hoverId={vocabHover}
          onHover={setVocabHover}
          onFocusToken={props.vocabulary.onFocusToken}
        />
      ) : null}
      {embed3d && props.embedding ? (
        <EmbeddingLookup3D
          entries={props.embedding.entries}
          idsA={props.embedding.idsA}
          idsB={props.embedding.idsB}
          labelsA={props.embedding.labelsA}
          labelsB={props.embedding.labelsB}
          side={props.embedding.side}
          selectedIdA={props.embedding.selectedIdA}
          selectedIdB={props.embedding.selectedIdB}
          positionA={props.embedding.positionA}
          positionB={props.embedding.positionB}
          dim={props.embedding.dim}
          matrix={props.embedding.matrix}
          matrixMode={props.embedding.matrixMode}
          snapA={props.embedding.snapA}
          snapB={props.embedding.snapB}
          onSelectPrompt={props.embedding.onSelectPrompt}
          onSelectVocab={props.embedding.onSelectVocab}
          onSelectCell={props.embedding.onSelectCell}
          onSelectDim={props.embedding.onSelectDim}
        />
      ) : null}
      {dist3d && props.distribution ? (
        <DistributionGrid3D
          stage={props.distribution.stage}
          side={props.distribution.side}
          rankingA={props.distribution.rankingA}
          rankingB={props.distribution.rankingB}
          deltaAvailable={props.distribution.deltaAvailable}
          topN={props.distribution.topN}
          entries={props.distribution.entries}
          selected={props.distribution.selected}
          hoverId={vocabHover}
          onSelect={props.distribution.onSelect}
          onHover={setVocabHover}
          onFocusToken={props.distribution.onFocusToken}
          generateSelectedId={props.distribution.generateSelectedId}
          visualScale={props.distribution.visualScale}
        />
      ) : null}
      {!isolated3d && props.explorer ? (
        <>
          <ExplorerScene3D preview={props.explorer.preview}
            lod={props.explorer.lod}
            expandedLayer={props.explorer.expandedLayer}
            selectedNodeId={props.explorer.selectedNodeId}
            onSelectNode={props.explorer.onSelectNode}
            onExpandNode={props.explorer.onExpandNode}
            highlightLayer={props.explorer.expandedLayer}
            sideA={props.sideA}
            sideB={props.sideB}
            dataSide={props.dataSide}
            detail={props.explorer.detail}
            operationTrace={props.explorer.operationTrace}
            operationTraceB={props.explorer.operationTraceB}
            snapA={props.explorer.snapA}
            snapB={props.explorer.snapB}
            matrix={props.explorer.matrix}
            matrixPickedFlat={props.explorer.matrixPickedFlat}
            onMatrixPick={props.explorer.onMatrixPick}
            onPickTerm={props.explorer.onPickTerm}
            matrixWeightShape={props.explorer.matrixWeightShape}
            sensitivityFibers={
              !ortho &&
              props.viewMode === "fibers" &&
              props.explorer.lod === 1 &&
              (!props.explorer.detail || props.explorer.detail.mode === "none")
                ? fibers
                : []
            }
            fiberAnimate={props.fiberAnimate}
            residualSelection={props.selection}
            onSelectResidual={props.onSelect}
            linkMode={props.explorer.linkMode}
            encoding={props.explorer.encoding}
            attentionHead={props.attentionHead}
            deltaAvailable={props.explorer.deltaAvailable ?? !!(props.explorer.snapA && props.explorer.snapB)}
            frameId={props.explorer.frameId}
            overlay={props.explorer.overlay}
            parentSnapA={props.explorer.parentSnapA}
            parentSnapB={props.explorer.parentSnapB}
            clock={props.explorer.clock}
          />
        </>
      ) : null}
      {!isolated3d && !props.explorer ? (
        <>
          <GlassPanels
            labels={!ortho}
            highlightLayer={props.selection?.layer ?? null}
            selection={props.selection}
          />
          {!ortho && props.viewMode === "fibers" ? (
            <FiberInstancedRenderer
              fibers={fibers}
              animate={props.fiberAnimate}
              onVisibleCount={(n) => {
                sceneStats.fibers = n;
              }}
            />
          ) : null}
          <ComponentField components={components} onSelect={props.onSelect} hoverEnabled={props.viewMode === "fibers"} />
          {props.selection ? (
            <SelectionRing layer={props.selection.layer} dim={props.selection.dim} />
          ) : null}
        </>
      ) : null}
      </group>
      {vocab3d && props.vocabulary ? (
        <VocabularyNavigation
          enabled
          fitToken={props.vocabulary.fitToken}
          focusId={props.vocabulary.focusId}
          selected={props.vocabulary.selected}
          onFocusDone={props.vocabulary.onFocusConsumed}
        />
      ) : null}
      {embed3d && props.embedding ? (
        <EmbeddingNavigation
          enabled
          fitToken={props.embedding.fitToken}
          resetToken={props.embedding.resetToken}
          focusStation={props.embedding.focusStation}
          matrixMode={props.embedding.matrixMode}
          onFocusDone={props.embedding.onFocusConsumed}
        />
      ) : null}
      {dist3d && props.distribution ? (
        <DistributionNavigation
          enabled
          fitToken={props.distribution.fitToken}
          view={props.distribution.view}
          heights={props.distribution.heights}
          fitMinZ={props.distribution.fitMinZ}
          fitMaxZ={props.distribution.fitMaxZ}
          visualScaleKey={`${props.distribution.stage}:${props.distribution.visualScale}`}
          focusId={props.distribution.focusId}
          selected={props.distribution.selected}
          onFocusDone={props.distribution.onFocusConsumed}
        />
      ) : null}
      {props.explorer && props.onSemantic && !ortho && !isolated3d ? (
        <>
          <NavigationRig
            lod={props.explorer.lod}
            expandedLayer={props.explorer.expandedLayer}
            detail={props.explorer.detail}
            fitToken={props.explorer.fitToken}
            embeddingRow={props.explorer.embeddingRow}
            resetToken={props.cameraResetToken}
            loaded={props.dataSide==="B"?!!props.explorer.snapB:!!props.explorer.snapA}
            selected={props.explorer.selectedNodeId}
            onSemantic={props.onSemantic}
          />
          <NavigationDiagnosticGraphics />
        </>
      ) : null}
      {isolated3d && props.ioGestures && <IoGestures {...props.ioGestures} up={()=>props.onSemantic?.({type:"up"})}/>}
      {!ortho && <OrbitControls
        makeDefault
        mouseButtons={{LEFT:0,MIDDLE:2,RIGHT:2}}
        minDistance={0.5}
        maxDistance={800}
        enableZoom={false}
        enableDamping={false}
        dampingFactor={0.06}
        onStart={() => {
          if (isolated3d) vocabUserOrbit.active = true;
        }}
      />}
    </>
  );
}

function CameraFraming({ resetToken, disabled }: { resetToken: number; disabled?: boolean }) {
  const { camera, size } = useThree();
  const controls = useThree((s) => s.controls);
  useEffect(() => {
    if (disabled) return;
    if (ortho && camera instanceof OrthographicCamera) {
      frameOrtho(camera, size.width / size.height, ortho);
      return;
    }
    if (!(camera instanceof PerspectiveCamera)) return;
    framePerspectiveCamera(camera, size.width / Math.max(size.height, 1));
    const t = sceneFocus();
    camera.lookAt(t);
    if (controls && "target" in controls) {
      (controls as { target: { set: (x: number, y: number, z: number) => void } }).target.set(
        t.x,
        t.y,
        t.z,
      );
    }
  }, [resetToken, disabled, camera, controls, size.width, size.height]);
  return null;
}

function RenderStatsCollector() {
  const { gl, size } = useThree();
  useFrame((_state, delta) => {
    const overlayStats = getRenderSettings().showStats;
    const gpuSample = gpuDiagnostics.sampling;
    sceneStats.fps = 1 / Math.max(delta, 1e-6);
    sceneStats.frameMs = delta * 1000;
    sceneStats.drawCalls = gl.info.render.calls;
    sceneStats.triangles = gl.info.render.triangles;
    sceneStats.pixelRatio = gl.getPixelRatio();
    sceneStats.width = size.width;
    sceneStats.height = size.height;
    if (!overlayStats && !gpuSample) return;

    if (gpuSample) {
      collectStaticGpuDiagnostics(gl);
      updateGpuDiagnosticsPerf(gl, delta);
      if (gpuDiagnostics.renderer !== "unavailable") {
        sceneStats.gpu = gpuDiagnostics.renderer;
      }
    } else if (!sceneStats.gpu && gl.getContext()) {
      const ext = gl.getContext().getExtension("WEBGL_debug_renderer_info");
      if (ext) {
        sceneStats.gpu = gl.getContext().getParameter(ext.UNMASKED_RENDERER_WEBGL) as string;
      }
    }
  });
  return null;
}

function ToneMappingSync() {
  const { gl } = useThree();
  useFrame(() => {
    const e = getRenderSettings().environment;
    gl.toneMapping = e.toneMapping === "aces" ? ACESFilmicToneMapping : NoToneMapping;
  });
  return null;
}

function PresentationDraw({ presentationKey, onPresented, onPresentationError, sourceCurrent }: Pick<Props, "presentationKey" | "onPresented" | "onPresentationError" | "sourceCurrent">) {
  const { gl } = useThree();
  const last = useRef<string | null>(null);
  useEffect(() => {
    const lost = (event: Event) => { event.preventDefault(); last.current = null; onPresentationError?.("WebGL context lost"); };
    const restored = () => { last.current = null; };
    gl.domElement.addEventListener("webglcontextlost", lost);
    gl.domElement.addEventListener("webglcontextrestored", restored);
    return () => { gl.domElement.removeEventListener("webglcontextlost", lost); gl.domElement.removeEventListener("webglcontextrestored", restored); };
  }, [gl, onPresentationError]);
  useFrame(({ scene, camera }) => {
    if (gl.getContext().isContextLost()) return;
    try {
      gl.render(scene, camera);
      if (presentationKey && last.current !== presentationKey && (sourceCurrent?.() ?? true)) {
        last.current = presentationKey;
        onPresented?.(presentationKey);
      }
    } catch (error) {
      last.current = null;
      onPresentationError?.(String(error));
    }
  }, 100);
  return null;
}

export function GlassScene(props: Props & { cameraResetToken: number }) {
  const vocab3d = !!(props.vocabulary?.active && props.vocabulary.surface === "3d");
  const embed3d = !!(!vocab3d && props.embedding?.active);
  const dist3d = !!(!vocab3d && !embed3d && props.distribution?.active);
  useEffect(() => {
    const w = window as Window & { __gcCanvasEpoch?: number };
    w.__gcCanvasEpoch = (w.__gcCanvasEpoch ?? 0) + 1;
  }, []);
  const [dpr, setDpr] = useState(() => {
    const rs = getRenderSettings();
    return Math.min(rs.pixelRatio || 1, rs.pixelRatioMax);
  });

  useEffect(() => {
    return renderSettingsStore.subscribe(() => {
      const rs = getRenderSettings();
      setDpr(Math.min(rs.pixelRatio, rs.pixelRatioMax, window.devicePixelRatio || 1));
    });
  }, []);

  if (!window.WebGL2RenderingContext) {
    return (
      <div className="scene-fallback">
        WebGL2 unavailable — use the 2D inspector below.
      </div>
    );
  }

  return (
    <Canvas
      className="glass-canvas"
      orthographic={!!ortho}
      camera={ortho ? { manual: true } : { position: [0, 1.5, 14], fov: 19 }}
      dpr={dpr}
      onPointerMissed={() => {
        if (!props.input && !props.output && !props.explorer && !vocab3d && !dist3d && !embed3d) props.onSelect(null);
      }}
      gl={{
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
        toneMapping: NoToneMapping,
        preserveDrawingBuffer: true,
      }}
      onCreated={({ gl }) => {
        gl.outputColorSpace = SRGBColorSpace;
        gl.toneMapping = NoToneMapping;
      }}
    >
      <CameraFraming
        resetToken={props.cameraResetToken}
        disabled={!!props.input || !!props.output || (!ortho && !!props.explorer) || vocab3d || dist3d || embed3d}
      />
      <CameraExportBridge />
      <ToneMappingSync />
      <RenderStatsCollector />
      <SceneContent {...props} />
      <PresentationDraw presentationKey={props.presentationKey} onPresented={props.onPresented} onPresentationError={props.onPresentationError} sourceCurrent={props.sourceCurrent} />
    </Canvas>
  );
}

export function selectionSensitivity(
  sens: Float32Array | null,
  sel: SceneSelection,
) {
  if (!sel || !sens) {
    return {
      incoming: [] as { L: number; i: number; s: number }[],
      outgoing: [] as { L: number; j: number; s: number }[],
    };
  }
  const incoming: { L: number; i: number; s: number }[] = [];
  const outgoing: { L: number; j: number; s: number }[] = [];
  for (let L = 0; L < sel.layer; L++) {
    for (let i = 0; i < 64; i++) {
      const v = sensAt(sens, L, sel.layer, i, sel.dim);
      if (Math.abs(v) > 1e-8) incoming.push({ L, i, s: v });
    }
  }
  for (let M = sel.layer + 1; M < 5; M++) {
    for (let j = 0; j < 64; j++) {
      const v = sensAt(sens, sel.layer, M, sel.dim, j);
      if (Math.abs(v) > 1e-8) outgoing.push({ L: M, j, s: v });
    }
  }
  incoming.sort((a, b) => Math.abs(b.s) - Math.abs(a.s));
  outgoing.sort((a, b) => Math.abs(b.s) - Math.abs(a.s));
  return { incoming, outgoing };
}