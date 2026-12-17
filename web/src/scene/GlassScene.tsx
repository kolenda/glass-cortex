import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import {
  ACESFilmicToneMapping,
  NoToneMapping,
  OrthographicCamera,
  PerspectiveCamera,
  SRGBColorSpace,
  AmbientLight,
  Color,
  DirectionalLight,
  Fog,
  Vector3,
} from "three";
import { CameraExportBridge } from "./CameraExport";
import type { RunResult } from "../worker/types";
import { buildFiberList, sensAt } from "../sensitivity";
import {
  computeGlobalStrengthMax,
  mapComponents,
  mapFibersToVisual,
} from "../visual/mapping";
import { sceneFocus } from "./layoutRuntime";
import { diagnosticView, frameOrtho, framePerspectiveCamera, frameSubjectPerspective } from "./cameraFit";
import { FiberInstancedRenderer } from "./FiberInstancedRenderer";
import { GlassPanels } from "./GlassPanels";
import { ComponentField } from "./ComponentField";
import { GlassFloor } from "./GlassFloor";
import { SelectionRing } from "./SelectionRing";
import { ExplorerScene3D, explorerCameraTarget } from "./ExplorerScene3D";
import { useExplorerSemanticZoom } from "./useExplorerNavigation";
import { aabbCorners, buildExplorerLayout, explorerPanelCorners } from "./explorerLayout3d";
import { buildModelGraph, type ModelNode } from "../inspection/modelGraph";
import type { PositionSnapshot } from "../inspection/types";
import type { ExplorerDetailPath } from "./explorerNavTypes";
import type { OperationTrace } from "../inspection/operationTrace";
import { explorerViewCamera, markExplorerCameraFit, releaseExplorerCameraFit } from "./explorerZoom";
import type { DataSide, SceneSelection, ViewMode } from "./sceneTypes";
import { getRenderSettings, renderSettingsStore } from "../render/renderSettingsStore";
import { sceneStats } from "../render/sceneStats";

export type { DataSide, SceneSelection, ViewMode } from "./sceneTypes";

type ExplorerOverlay = {
  lod: 0 | 1 | 2;
  expandedLayer: number | null;
  onLodChange?: (lod: 0 | 1 | 2) => void;
  selectedNodeId: string | null;
  onSelectNode: (node: ModelNode | null) => void;
  onExpandNode: (node: ModelNode) => void;
  fitToken: number;
  detail: ExplorerDetailPath | null;
  operationTrace: OperationTrace | null;
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  inspectPositionA: number;
  inspectPositionB: number;
  matrixPickedFlat: number | null;
  onMatrixPick: (flatIndex: number) => void;
  onPickTerm?: (index: number) => void;
  matrixWeightA: Float32Array | null;
  matrixWeightB: Float32Array | null;
  matrixWeightShape: { rows: number; cols: number } | null;
};

type Props = {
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

function Environment() {
  const { scene } = useThree();
  const amb = useRef<AmbientLight>(null);
  const dir = useRef<DirectionalLight>(null);
  const e0 = getRenderSettings().environment;
  useFrame(() => {
    const e = getRenderSettings().environment;
    if (scene.background && "set" in scene.background) {
      (scene.background as Color).set(e.background);
    }
    if (scene.fog && "near" in scene.fog) {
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
      <fog attach="fog" args={[e0.background, e0.fogNear, e0.fogFar]} />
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

function ExplorerZoomBridge({ explorer }: { explorer: ExplorerOverlay }) {
  useExplorerSemanticZoom(
    true,
    explorer.expandedLayer,
    explorer.lod,
    explorer.onLodChange ?? (() => {}),
    explorer.detail?.mode === "matrix" || explorer.detail?.mode === "operation",
  );
  return null;
}

function ExplorerCameraFit({
  explorer,
  fitToken,
}: {
  explorer: ExplorerOverlay;
  fitToken: number;
}) {
  const { camera, controls, size } = useThree();
  useFrame(() => {
    const tgt = controls && "target" in controls ? (controls as { target: { x: number; y: number; z: number } }).target : null;
    explorerViewCamera.current = {
      position: [camera.position.x, camera.position.y, camera.position.z],
      target: tgt ? [tgt.x, tgt.y, tgt.z] : [0, 0, 0],
    };
  });
  useEffect(() => {
    if (!(camera instanceof PerspectiveCamera)) return;
    const restore = explorerViewCamera.restore;
    if (restore) {
      explorerViewCamera.restore = null;
      markExplorerCameraFit();
      camera.position.set(restore.position[0], restore.position[1], restore.position[2]);
      const ctl = controls as
        | { target: { set: (x: number, y: number, z: number) => void }; update?: () => void }
        | null;
      if (ctl && "target" in ctl) {
        ctl.target.set(restore.target[0], restore.target[1], restore.target[2]);
        ctl.update?.();
      }
      camera.lookAt(restore.target[0], restore.target[1], restore.target[2]);
      const frame = requestAnimationFrame(() => releaseExplorerCameraFit());
      return () => cancelAnimationFrame(frame);
    }
    markExplorerCameraFit();
    const nav = {
      lod: explorer.lod,
      expandedLayer: explorer.expandedLayer,
      detail: explorer.detail,
      operationTrace: explorer.operationTrace,
    };
    const layout = buildExplorerLayout(buildModelGraph(), nav);
    const target = new Vector3(layout.focusCenter.x, layout.focusCenter.y, layout.focusCenter.z);
    const corners =
      explorer.lod === 1
        ? explorerPanelCorners(nav)
        : aabbCorners(layout.sceneBounds.min, layout.sceneBounds.max);
    const padding = explorer.detail && explorer.detail.mode !== "none"
      ? 0.96
      : explorer.lod === 2
        ? 0.78
        : explorer.lod === 0
          ? 0.9
          : getRenderSettings().camera.autoFitPadding;
    frameSubjectPerspective(camera, size.width / Math.max(size.height, 1), target, corners, padding);
    const ctl = controls as
      | { target: { set: (x: number, y: number, z: number) => void }; update?: () => void }
      | null;
    if (ctl && "target" in ctl) {
      ctl.target.set(target.x, target.y, target.z);
      ctl.update?.();
    }
    const frame = requestAnimationFrame(() => releaseExplorerCameraFit());
    return () => cancelAnimationFrame(frame);
  }, [fitToken, explorer.lod, explorer.expandedLayer, explorer.detail, explorer.operationTrace, camera, controls, size.width, size.height]);
  return null;
}

function SceneContent(props: Props) {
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
      mapComponents(props.sideA, props.sideB, props.dataSide, props.selection, edges),
    [props.sideA, props.sideB, props.dataSide, props.selection, edges, layoutRev],
  );

  const target = useMemo(() => {
    if (props.explorer) {
      const t = explorerCameraTarget(
        props.explorer.lod,
        props.explorer.expandedLayer,
        props.explorer.selectedNodeId,
        props.explorer.detail,
        props.explorer.operationTrace,
      );
      return { x: t[0], y: t[1], z: t[2] };
    }
    return sceneFocus();
  }, [layoutRev, props.explorer]);

  return (
    <>
      <Environment />
      {!ortho && <GlassFloor />}
      {props.explorer ? (
        <>
          <ExplorerZoomBridge explorer={props.explorer} />
          <ExplorerCameraFit explorer={props.explorer} fitToken={props.explorer.fitToken} />
          <ExplorerScene3D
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
            snapA={props.explorer.snapA}
            snapB={props.explorer.snapB}
            inspectPositionA={props.explorer.inspectPositionA}
            inspectPositionB={props.explorer.inspectPositionB}
            matrixPickedFlat={props.explorer.matrixPickedFlat}
            onMatrixPick={props.explorer.onMatrixPick}
            onPickTerm={props.explorer.onPickTerm}
            matrixWeightA={props.explorer.matrixWeightA}
            matrixWeightB={props.explorer.matrixWeightB}
            matrixWeightShape={props.explorer.matrixWeightShape}
          />
        </>
      ) : (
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
          <ComponentField components={components} onSelect={props.onSelect} />
          {props.selection ? (
            <SelectionRing layer={props.selection.layer} dim={props.selection.dim} />
          ) : null}
        </>
      )}
      {!ortho && <OrbitControls
        makeDefault
        target={[target.x, target.y, target.z]}
        minDistance={3}
        maxDistance={200}
        enableDamping
        dampingFactor={0.06}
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
  useFrame((state, delta) => {
    sceneStats.fps = 1 / Math.max(delta, 1e-6);
    sceneStats.frameMs = delta * 1000;
    sceneStats.drawCalls = gl.info.render.calls;
    sceneStats.triangles = gl.info.render.triangles;
    sceneStats.pixelRatio = gl.getPixelRatio();
    sceneStats.width = size.width;
    sceneStats.height = size.height;
    if (!sceneStats.gpu && gl.getContext()) {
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

export function GlassScene(props: Props & { cameraResetToken: number }) {
  const gcProbe = new URLSearchParams(window.location.search).has("gcProbe");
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
      onPointerMissed={() => props.onSelect(null)}
      gl={{
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
        toneMapping: NoToneMapping,
        preserveDrawingBuffer: gcProbe,
      }}
      onCreated={({ gl }) => {
        gl.outputColorSpace = SRGBColorSpace;
        gl.toneMapping = NoToneMapping;
      }}
    >
      <CameraFraming resetToken={props.cameraResetToken} disabled={!!props.explorer} />
      <CameraExportBridge />
      <ToneMappingSync />
      <RenderStatsCollector />
      <SceneContent {...props} />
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