import { Billboard, Line } from "@react-three/drei";
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  AdditiveBlending,
  BufferAttribute,
  BoxGeometry,
  BufferGeometry,
  Color,
  DataTexture,
  DoubleSide,
  FloatType,
  InstancedMesh,
  Matrix4,
  MeshBasicMaterial,
  NearestFilter,
  Quaternion,
  RedFormat,
  ShaderMaterial,
  SphereGeometry,
  Vector3,
} from "three";
import { VocabularyGrid3D } from "./VocabularyGrid3D";
import type { VocabularyEntry } from "./vocabulary";
import {
  capturedL0,
  copyEmbedRow,
  deltaVectors,
  EMBED_DIM,
  EMBED_VOCAB,
  maxAbsOf,
  promptTokensFromIds,
  promptWindow,
  type EmbedSide,
  type L0Status,
  type PromptToken,
} from "./embedding";
import {
  matrixRowWindow,
  matrixSize,
  matrixStationWorld,
  matrixUvToCell,
  promptStationWorld,
  promptTileLocal,
  PROMPT_TILE,
  STATION_ORIGIN,
  VECTOR_PANEL,
  vectorLocalPosition,
  vectorStationWorld,
  vocabStationWorld,
  VOCAB_STATION_SCALE,
  type MatrixViewMode,
} from "./embeddingLayout";
import { EMBED_HEATMAP_FRAG, EMBED_HEATMAP_VERT, componentRadius, paintSignedWeight } from "./embeddingVisual";
import { projectToCanvas } from "./vocabularyCamera";
import {
  overlayReserved,
  placeVocabularyLabels,
  setVocabularyLabels,
  type LabelCandidate,
} from "./vocabularyLabels";
import type { PositionSnapshot } from "../inspection/types";

const _mat = new Matrix4();
const _pos = new Vector3();
const _scale = new Vector3();
const _q = new Quaternion();
const _world = new Vector3();
const _color = new Color();

export type EmbeddingLookup3DProps = {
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
  onSelectPrompt: (side: "A" | "B", position: number) => void;
  onSelectVocab: (id: number) => void;
  onSelectCell: (row: number, col: number) => void;
  onSelectDim: (dim: number) => void;
};

export function GlassPlate({
  width,
  height,
  position,
}: {
  width: number;
  height: number;
  position: [number, number, number];
}) {
  return (
    <group position={position}>
      <mesh position={[0, 0, -0.06]} renderOrder={-2} raycast={() => {}}>
        <planeGeometry args={[width + 0.22, height + 0.18]} />
        <meshBasicMaterial color="#0b1220" transparent opacity={0.5} depthWrite={false} toneMapped={false} />
      </mesh>
      <mesh position={[0, 0, -0.05]} renderOrder={-1} raycast={() => {}}>
        <planeGeometry args={[width + 0.22, height + 0.18]} />
        <meshBasicMaterial color="#88ccff" transparent opacity={0.2} depthWrite={false} side={DoubleSide} toneMapped={false} wireframe />
      </mesh>
    </group>
  );
}

type Point = [number, number, number];

export function FiberLines({ pairs, values, scaleM = 1, selected = null, color, source = false }: {
  pairs: { a: Point; b: Point }[];
  values?: Float32Array | null;
  scaleM?: number;
  selected?: number | null;
  color?: string;
  source?: boolean;
}) {
  const geom = useMemo(() => {
    const g = new BufferGeometry();
    const positions = new Float32Array(pairs.length * 6);
    const colors = new Float32Array(positions.length);
    const base = new Color(color);
    pairs.forEach(({ a, b }, j) => {
      positions.set(a, j * 6);
      positions.set(b, j * 6 + 3);
      const c = values ? paintSignedWeight(values[j], scaleM) : base;
      c.toArray(colors, j * 6);
      c.toArray(colors, j * 6 + 3);
    });
    g.setAttribute("position", new BufferAttribute(positions, 3));
    g.setAttribute("color", new BufferAttribute(colors, 3));
    return g;
  }, [pairs, values, scaleM, color]);
  useEffect(() => () => geom.dispose(), [geom]);
  if (!pairs.length || (!color && !values)) return null;
  const path = selected == null ? null : pairs[selected];
  const ink = selected != null && values ? paintSignedWeight(values[selected], scaleM).clone() : null;
  return (
    <>
      <lineSegments geometry={geom} frustumCulled={false} renderOrder={6} raycast={() => {}}>
        <lineBasicMaterial vertexColors transparent opacity={path ? 0.1 : 0.84} toneMapped={false} depthWrite={false} />
      </lineSegments>
      {path && ink && (
        <group renderOrder={10}>
          <Line points={[path.a, path.b]} color="#ffffff" lineWidth={5} transparent depthTest={false} depthWrite={false} toneMapped={false} raycast={() => {}} />
          <Line points={[path.a, path.b]} color={ink} lineWidth={3} renderOrder={1} transparent depthTest={false} depthWrite={false} toneMapped={false} raycast={() => {}} />
          {source && <TraceMarker point={path.a} radius={0.078} color={ink} />}
        </group>
      )}
    </>
  );
}

export function TraceMarker({ point, radius, color }: { point: Point; radius: number; color: Color }) {
  return (
    <Billboard position={point}>
      <group renderOrder={20}>
        <mesh raycast={() => {}}>
          <circleGeometry args={[radius, 40]} />
          <meshBasicMaterial transparent color={color} depthTest={false} depthWrite={false} toneMapped={false} />
        </mesh>
        <mesh raycast={() => {}}>
          <ringGeometry args={[radius, radius * 1.38, 40]} />
          <meshBasicMaterial transparent color="white" depthTest={false} depthWrite={false} toneMapped={false} />
        </mesh>
      </group>
    </Billboard>
  );
}

export function ComponentPanel({
  values,
  scaleM,
  selected,
  hover,
  unavailable,
  onSelect,
  onHover,
}: {
  values: Float32Array | null;
  scaleM: number;
  selected: number | null;
  hover: number | null;
  unavailable: boolean;
  onSelect: (dim: number) => void;
  onHover: (dim: number | null) => void;
}) {
  const coreRef = useRef<InstancedMesh>(null);
  const glowRef = useRef<InstancedMesh>(null);
  const coreGeo = useMemo(() => new SphereGeometry(1, 12, 10), []);
  const glowGeo = useMemo(() => new SphereGeometry(1, 8, 6), []);
  const coreMat = useMemo(
    () => new MeshBasicMaterial({ transparent: true, toneMapped: false, depthWrite: true, color: "#ffffff" }),
    [],
  );
  const glowMat = useMemo(
    () =>
      new MeshBasicMaterial({
        transparent: true,
        toneMapped: false,
        depthWrite: false,
        blending: AdditiveBlending,
        color: "#ffffff",
      }),
    [],
  );
  useEffect(
    () => () => {
      coreGeo.dispose();
      glowGeo.dispose();
      coreMat.dispose();
      glowMat.dispose();
    },
    [coreGeo, glowGeo, coreMat, glowMat],
  );
  useEffect(() => {
    const core = coreRef.current;
    const glow = glowRef.current;
    if (!core || !glow) return;
    core.count = EMBED_DIM;
    glow.count = EMBED_DIM;
    for (let j = 0; j < EMBED_DIM; j++) {
      const v = values?.[j] ?? 0;
      const r = unavailable ? 0.04 : componentRadius(v, scaleM, selected === j, hover === j);
      const [x, y, z] = vectorLocalPosition(j);
      _pos.set(x, y, z);
      _scale.set(r, r, r);
      _mat.compose(_pos, _q, _scale);
      core.setMatrixAt(j, _mat);
      const glowR = r * 1.7;
      _scale.set(glowR, glowR, glowR);
      _mat.compose(_pos, _q, _scale);
      glow.setMatrixAt(j, _mat);
      if (unavailable) {
        core.setColorAt(j, _color.set("#334155"));
        glow.setColorAt(j, _color.set("#1e293b"));
      } else {
        core.setColorAt(j, paintSignedWeight(v, scaleM));
        glow.setColorAt(j, paintSignedWeight(v, scaleM).multiplyScalar(v === 0 ? 0 : selected == null ? 0.24 : 0.04));
      }
    }
    core.instanceMatrix.needsUpdate = true;
    glow.instanceMatrix.needsUpdate = true;
    if (core.instanceColor) core.instanceColor.needsUpdate = true;
    if (glow.instanceColor) glow.instanceColor.needsUpdate = true;
  }, [values, scaleM, selected, hover, unavailable]);
  const selectedR = selected != null && !unavailable ? componentRadius(values?.[selected] ?? 0, scaleM, true, false) : 0.06;
  return (
    <group>
      <instancedMesh ref={glowRef} args={[glowGeo, glowMat, EMBED_DIM]} frustumCulled={false} renderOrder={4} raycast={() => {}} />
      <instancedMesh
        ref={coreRef}
        args={[coreGeo, coreMat, EMBED_DIM]}
        frustumCulled={false}
        renderOrder={5}
        onClick={(ev: ThreeEvent<MouseEvent>) => {
          ev.stopPropagation();
          if (ev.delta >= 5 || ev.button !== 0) return;
          if (ev.instanceId == null) return;
          onSelect(ev.instanceId);
        }}
        onPointerMove={(ev) => onHover(ev.instanceId ?? null)}
        onPointerOut={() => onHover(null)}
      />
      {selected != null && !unavailable ? (
        <TraceMarker point={vectorLocalPosition(selected)} radius={selectedR} color={paintSignedWeight(values![selected], scaleM).clone()} />
      ) : null}
    </group>
  );
}

function PromptRow({
  tokens,
  windowStart,
  windowEnd,
  selectedPosition,
  yOff,
  onSelect,
}: {
  tokens: PromptToken[];
  windowStart: number;
  windowEnd: number;
  selectedPosition: number | null;
  yOff: number;
  onSelect: (position: number) => void;
}) {
  const visible = tokens.slice(windowStart, windowEnd);
  const meshRef = useRef<InstancedMesh>(null);
  const geo = useMemo(() => new BoxGeometry(1, 1, 1), []);
  const mat = useMemo(
    () => new MeshBasicMaterial({ transparent: true, toneMapped: false, color: "#ffffff" }),
    [],
  );
  useEffect(() => () => {
    geo.dispose();
    mat.dispose();
  }, [geo, mat]);
  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    mesh.count = visible.length;
    for (let i = 0; i < visible.length; i++) {
      const tok = visible[i];
      const [x, y, z] = promptTileLocal(i, visible.length);
      const sel = selectedPosition === tok.position;
      _pos.set(x, y + yOff, z);
      _scale.set(PROMPT_TILE.width * (sel ? 0.96 : 0.88), PROMPT_TILE.height * (sel ? 1.05 : 0.92), PROMPT_TILE.depth);
      _mat.compose(_pos, _q, _scale);
      mesh.setMatrixAt(i, _mat);
      const hex = sel ? "#f6cc66" : tok.special ? "#c4b5fd" : tok.tokenClass === "byte" ? "#fb923c" : "#38bdf8";
      mesh.setColorAt(i, _color.set(hex));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [visible, selectedPosition, yOff]);
  if (visible.length === 0) return null;
  return (
    <instancedMesh
      ref={meshRef}
      args={[geo, mat, Math.max(visible.length, 1)]}
      frustumCulled={false}
      renderOrder={5}
      onClick={(ev: ThreeEvent<MouseEvent>) => {
        ev.stopPropagation();
        if (ev.delta >= 5 || ev.button !== 0) return;
        const i = ev.instanceId;
        if (i == null || !visible[i]) return;
        onSelect(visible[i].position);
      }}
    />
  );
}

export function EmbeddingLookup3D(props: EmbeddingLookup3DProps) {
  const {
    entries,
    idsA,
    idsB,
    labelsA,
    labelsB,
    side,
    selectedIdA,
    selectedIdB,
    positionA,
    positionB,
    dim,
    matrix,
    matrixMode,
    snapA,
    snapB,
    onSelectPrompt,
    onSelectVocab,
    onSelectCell,
    onSelectDim,
  } = props;
  const [hoverVocab, setHoverVocab] = useState<number | null>(null);
  const [hoverDim, setHoverDim] = useState<number | null>(null);
  const [hoverCell, setHoverCell] = useState<{ row: number; col: number } | null>(null);
  const tokensA = useMemo(() => promptTokensFromIds(idsA, labelsA, entries), [idsA, labelsA, entries]);
  const tokensB = useMemo(() => promptTokensFromIds(idsB, labelsB, entries), [idsB, labelsB, entries]);
  const promptSide: "A" | "B" = side === "B" ? "B" : "A";
  const selectedPos = promptSide === "B" ? positionB : positionA;
  const win = promptWindow((promptSide === "B" ? tokensB : tokensA).length, selectedPos, 12);
  const selectedId = side === "B" ? selectedIdB : selectedIdA;
  const windowRowB = side === "diff" ? selectedIdB : null;
  const rowA = useMemo(() => matrix && selectedIdA != null ? copyEmbedRow(matrix, selectedIdA) : null, [matrix, selectedIdA]);
  const rowB = useMemo(() => matrix && selectedIdB != null ? copyEmbedRow(matrix, selectedIdB) : null, [matrix, selectedIdB]);
  const embedDelta = useMemo(() => deltaVectors(rowB, rowA), [rowB, rowA]);
  const embedView = side === "diff" ? embedDelta : side === "B" ? rowB : rowA;
  const l0A = useMemo(() => capturedL0(snapA, positionA), [snapA, positionA]);
  const l0B = useMemo(() => capturedL0(snapB, positionB), [snapB, positionB]);
  const l0Delta = useMemo(() => deltaVectors(l0B.values, l0A.values), [l0A, l0B]);
  const l0View = side === "diff" ? l0Delta : side === "B" ? l0B.values : l0A.values;
  const l0Status: L0Status = side === "diff" ? (l0Delta ? "captured" : "unavailable") : side === "B" ? l0B.status : l0A.status;
  const scaleM = useMemo(() => Math.max(maxAbsOf(matrix), 1e-6), [matrix]);

  const heatMat = useSharedHeatmap(matrix,matrixMode,selectedId,dim,scaleM,windowRowB,selectedIdB);
  const size = matrixSize(matrixMode);
  const promptToVocab = useMemo(() => {
    const pairs: { a: [number, number, number]; b: [number, number, number] }[] = [];
    if (selectedId != null && selectedPos != null) {
      const visible = Math.max(1, win.end - win.start);
      const idx = selectedPos - win.start;
      if (idx >= 0 && idx < visible) {
        const a = promptStationWorld(idx, visible);
        pairs.push({ a: [a[0], a[1] + (side === "diff" ? 0.22 : 0), a[2]], b: vocabStationWorld(selectedId) });
      }
    }
    if (side === "diff" && selectedIdB != null && positionB != null) {
      const winB = promptWindow(tokensB.length, positionB, 12);
      const visibleB = Math.max(1, winB.end - winB.start);
      const idxB = positionB - winB.start;
      if (idxB >= 0 && idxB < visibleB) {
        const a = promptStationWorld(idxB, visibleB);
        pairs.push({ a: [a[0], a[1] - 0.22, a[2]], b: vocabStationWorld(selectedIdB) });
      }
    }
    return pairs;
  }, [selectedId, selectedIdB, selectedPos, positionB, win.start, win.end, side, tokensB.length]);
  const vocabToRow = useMemo(() => {
    if (selectedId == null) return [];
    const pairs = [{ a: vocabStationWorld(selectedId), b: matrixStationWorld(selectedId, dim ?? 0, matrixMode, selectedId, windowRowB) }];
    if (side === "diff" && selectedIdB != null && selectedIdB !== selectedId) {
      pairs.push({ a: vocabStationWorld(selectedIdB), b: matrixStationWorld(selectedIdB, dim ?? 0, matrixMode, selectedId, windowRowB) });
    }
    return pairs;
  }, [selectedId, selectedIdB, dim, matrixMode, side, windowRowB]);
  const rowToVec = useMemo(() => {
    if (selectedId == null) return [];
    const pairs = Array.from({ length: EMBED_DIM }, (_, j) => ({
      a: matrixStationWorld(selectedId, j, matrixMode, selectedId, windowRowB),
      b: vectorStationWorld(j, "vector"),
    }));
    if (side === "diff" && selectedIdB != null && selectedIdB !== selectedId) {
      for (let j = 0; j < EMBED_DIM; j++) {
        pairs.push({
          a: matrixStationWorld(selectedIdB, j, matrixMode, selectedId, windowRowB),
          b: vectorStationWorld(j, "vector"),
        });
      }
    }
    return pairs;
  }, [selectedId, selectedIdB, matrixMode, side, windowRowB]);
  const rowToVecA = useMemo(() => rowToVec.slice(0, EMBED_DIM), [rowToVec]);
  const rowToVecB = useMemo(() => (rowToVec.length > EMBED_DIM ? rowToVec.slice(EMBED_DIM) : []), [rowToVec]);
  const vecToL0 = useMemo(() => {
    if (l0Status !== "captured") return [];
    return Array.from({ length: EMBED_DIM }, (_, j) => ({
      a: vectorStationWorld(j, "vector"),
      b: vectorStationWorld(j, "l0"),
    }));
  }, [l0Status]);

  const cellFromEvent = (ev: ThreeEvent<MouseEvent>) => {
    const uv = ev.uv;
    if (!uv) return null;
    return matrixUvToCell(uv.x, uv.y, matrixMode, selectedId, EMBED_VOCAB, EMBED_DIM, windowRowB);
  };
  const hoverMatrix = (ev: ThreeEvent<MouseEvent>) => {
    ev.stopPropagation();
    setHoverCell(cellFromEvent(ev));
  };
  const pickMatrix = (ev: ThreeEvent<MouseEvent>) => {
    ev.stopPropagation();
    if (ev.delta >= 5 || ev.button !== 0) return;
    const cell = cellFromEvent(ev);
    if (!cell) return;
    onSelectCell(cell.row, cell.col);
  };
  const rowHighlightY = selectedId != null ? matrixStationWorld(selectedId, 32, matrixMode, selectedId, windowRowB)[1] : null;
  const rowHighlightYB =
    side === "diff" && selectedIdB != null && selectedIdB !== selectedId
      ? matrixStationWorld(selectedIdB, 32, matrixMode, selectedId, windowRowB)[1]
      : null;
  const rowHighlightH = matrixMode === "detail" ? 0.07 : 0.035;

  return (
    <group name="nav-embedding" userData={{ gcNav: { kind: "embedding", id: "embedding/lookup" } }}>
      <GlassPlate width={6.9} height={side === "diff" ? 1.28 : 0.88} position={STATION_ORIGIN.prompt} />
      <group position={STATION_ORIGIN.prompt}>
        {side !== "B" && <PromptRow
          tokens={tokensA}
          windowStart={promptWindow(tokensA.length, positionA, 12).start}
          windowEnd={promptWindow(tokensA.length, positionA, 12).end}
          selectedPosition={positionA}
          yOff={side === "diff" ? 0.22 : 0}
          onSelect={(p) => onSelectPrompt("A", p)}
        />}
        {side === "diff" ? (
          <PromptRow
            tokens={tokensB}
            windowStart={promptWindow(tokensB.length, positionB, 12).start}
            windowEnd={promptWindow(tokensB.length, positionB, 12).end}
            selectedPosition={positionB}
            yOff={-0.22}
            onSelect={(p) => onSelectPrompt("B", p)}
          />
        ) : promptSide === "B" ? (
          <PromptRow
            tokens={tokensB}
            windowStart={win.start}
            windowEnd={win.end}
            selectedPosition={positionB}
            yOff={0}
            onSelect={(p) => onSelectPrompt("B", p)}
          />
        ) : null}
      </group>

      <group position={STATION_ORIGIN.vocab} scale={VOCAB_STATION_SCALE}>
        <VocabularyGrid3D
          entries={entries}
          idsA={idsA}
          idsB={idsB}
          query=""
          filter="all"
          selected={selectedId}
          selectedB={side === "diff" ? selectedIdB : null}
          onSelect={onSelectVocab}
          hoverId={hoverVocab}
          onHover={setHoverVocab}
          showLabels={false}
        />
      </group>

      <GlassPlate width={size.width} height={size.height} position={STATION_ORIGIN.matrix} />
      {heatMat ? (
        <mesh
          position={[STATION_ORIGIN.matrix[0], STATION_ORIGIN.matrix[1], STATION_ORIGIN.matrix[2] + 0.02]}
          material={heatMat}
          renderOrder={3}
          onClick={pickMatrix}
          onPointerMove={hoverMatrix}
          onPointerOut={() => setHoverCell(null)}
        >
          <planeGeometry args={[size.width, size.height]} />
        </mesh>
      ) : (
        <mesh position={STATION_ORIGIN.matrix}>
          <planeGeometry args={[size.width, size.height]} />
          <meshBasicMaterial color="#1e293b" toneMapped={false} />
        </mesh>
      )}
      {rowHighlightY != null ? (
        <mesh
          position={[STATION_ORIGIN.matrix[0], rowHighlightY, STATION_ORIGIN.matrix[2] + 0.05]}
          renderOrder={7}
          raycast={() => {}}
        >
          <planeGeometry args={[size.width + 0.04, rowHighlightH]} />
          <meshBasicMaterial color="#f6cc66" transparent opacity={0.92} toneMapped={false} depthWrite={false} />
        </mesh>
      ) : null}
      {rowHighlightYB != null ? (
        <mesh
          position={[STATION_ORIGIN.matrix[0], rowHighlightYB, STATION_ORIGIN.matrix[2] + 0.05]}
          renderOrder={7}
          raycast={() => {}}
        >
          <planeGeometry args={[size.width + 0.06, rowHighlightH * 1.35]} />
          <meshBasicMaterial color="#fb923c" transparent opacity={0.95} toneMapped={false} depthWrite={false} />
        </mesh>
      ) : null}
      {hoverCell ? (
        <mesh
          position={matrixStationWorld(hoverCell.row, hoverCell.col, matrixMode, selectedId, windowRowB)}
          renderOrder={8}
          raycast={() => {}}
        >
          <planeGeometry args={[size.width / 64, matrixMode === "detail" ? 0.08 : 0.03]} />
          <meshBasicMaterial color="#f8fafc" transparent opacity={0.55} toneMapped={false} depthWrite={false} />
        </mesh>
      ) : null}

      <GlassPlate width={VECTOR_PANEL.width} height={VECTOR_PANEL.height} position={STATION_ORIGIN.vector} />
      <group position={STATION_ORIGIN.vector}>
        <ComponentPanel
          values={embedView}
          scaleM={scaleM}
          selected={dim}
          hover={hoverDim}
          unavailable={!embedView}
          onSelect={onSelectDim}
          onHover={setHoverDim}
        />
      </group>

      <GlassPlate width={VECTOR_PANEL.width} height={VECTOR_PANEL.height} position={STATION_ORIGIN.l0} />
      <group position={STATION_ORIGIN.l0}>
        <ComponentPanel
          values={l0View}
          scaleM={scaleM}
          selected={dim}
          hover={hoverDim}
          unavailable={l0Status !== "captured"}
          onSelect={onSelectDim}
          onHover={setHoverDim}
        />
      </group>

      <FiberLines pairs={promptToVocab} color="#f8fafc" />
      <FiberLines pairs={vocabToRow} color="#fde68a" />
      <FiberLines pairs={rowToVecA} selected={dim} values={side === "B" ? rowB : rowA} scaleM={scaleM} source />
      <FiberLines pairs={rowToVecB} selected={dim} values={rowB} scaleM={scaleM} source />
      <FiberLines pairs={vecToL0} selected={dim} values={l0View} scaleM={scaleM} />

      <EmbeddingLabels
        entries={entries}
        tokensA={tokensA}
        tokensB={tokensB}
        side={side}
        positionA={positionA}
        positionB={positionB}
        selectedId={selectedId}
        selectedIdB={selectedIdB}
        hoverVocab={hoverVocab}
        dim={dim}
        hoverDim={hoverDim}
        matrixMode={matrixMode}
        l0Status={l0Status}
        winStart={win.start}
        winEnd={win.end}
        windowRowB={windowRowB}
      />
    </group>
  );
}

function EmbeddingLabels({
  entries,
  tokensA,
  tokensB,
  side,
  positionA,
  positionB,
  selectedId,
  selectedIdB,
  hoverVocab,
  dim,
  hoverDim,
  matrixMode,
  l0Status,
  winStart,
  winEnd,
  windowRowB,
}: {
  entries: VocabularyEntry[] | null;
  tokensA: PromptToken[];
  tokensB: PromptToken[];
  side: EmbedSide;
  positionA: number | null;
  positionB: number | null;
  selectedId: number | null;
  selectedIdB: number | null;
  hoverVocab: number | null;
  dim: number | null;
  hoverDim: number | null;
  matrixMode: MatrixViewMode;
  l0Status: L0Status;
  winStart: number;
  winEnd: number;
  windowRowB: number | null;
}) {
  const { camera, size, scene } = useThree();
  const lastKey = useRef("");
  useFrame(() => {
    const cam = camera as import("three").PerspectiveCamera;
    const candidates: LabelCandidate[] = [];
    const push = (id: number, text: string, sub: string, priority: number, world: [number, number, number]) => {
      _world.set(...world);
      const p = projectToCanvas(_world, cam, size.width, size.height);
      if (!p.visible) return;
      candidates.push({ id, text, sub, priority, sx: p.x - (id === 1400 || id === 1401 ? 48 : 0), sy: p.y + (id === 1400 || id === 1401 ? 36 : 0) });
    };
    push(1000, "Prompt tokens", "position · text · ID", 2, [STATION_ORIGIN.prompt[0], STATION_ORIGIN.prompt[1] + (side === "diff" ? 0.92 : 0.72), STATION_ORIGIN.prompt[2]]);
    push(1001, "Vocabulary", "32 × 16 IDs", 2, [STATION_ORIGIN.vocab[0], STATION_ORIGIN.vocab[1] + 1.28, STATION_ORIGIN.vocab[2]]);
    push(1002, "W_embed", "row = ID · col = dim", 2, [STATION_ORIGIN.matrix[0], STATION_ORIGIN.matrix[1] + matrixSize(matrixMode).height / 2 + 0.28, STATION_ORIGIN.matrix[2]]);
    push(1003, side === "diff" ? "Δ embedding" : "Embedding x", dim == null ? "8 × 8 reshape" : "j = " + dim, 2, [STATION_ORIGIN.vector[0], STATION_ORIGIN.vector[1] + 1.02, STATION_ORIGIN.vector[2]]);
    push(
      1004,
      side === "diff" ? "Δ L0 input" : "L0 input",
      l0Status === "captured" ? dim == null ? "captured residual" : "captured · j = " + dim : "unavailable",
      2,
      [STATION_ORIGIN.l0[0], STATION_ORIGIN.l0[1] + 1.02, STATION_ORIGIN.l0[2]],
    );
    const promptSideTokens = side === "B" ? tokensB : tokensA;
    const promptPos = side === "B" ? positionB : positionA;
    const vis = promptSideTokens.slice(winStart, winEnd);
    const promptYOff = side === "diff" ? 0.22 : 0;
    vis.forEach((tok, i) => {
      const selected = promptPos === tok.position;
      const w = promptStationWorld(i, vis.length);
      push(
        1100 + tok.position,
        tok.text,
        selected ? `p${tok.position} · ${tok.tokenId}` : `p${tok.position}`,
        selected ? 0 : 1,
        [w[0], w[1] + promptYOff + PROMPT_TILE.height * 0.62 + 0.14, w[2]],
      );
    });
    if (side === "diff") {
      const visB = tokensB.slice(promptWindow(tokensB.length, positionB, 12).start, promptWindow(tokensB.length, positionB, 12).end);
      visB.forEach((tok, i) => {
        const w = promptStationWorld(i, visB.length);
        const selectedBTok = positionB === tok.position;
        push(
          1200 + tok.position,
          tok.text,
          selectedBTok ? `B p${tok.position} · ${tok.tokenId}` : `B p${tok.position}`,
          selectedBTok ? 0 : 3,
          [w[0], w[1] - 0.22 - PROMPT_TILE.height * 0.62 - 0.14, w[2]],
        );
      });
    }
    if (selectedId != null && entries?.[selectedId]) {
      push(1300, entries[selectedId].display || "∅", `ID ${selectedId}`, 0, vocabStationWorld(selectedId));
    }
    if (side === "diff" && selectedIdB != null && selectedIdB !== selectedId && entries?.[selectedIdB]) {
      push(1302, entries[selectedIdB].display || "∅", `B ID ${selectedIdB}`, 0, vocabStationWorld(selectedIdB));
    }
    if (hoverVocab != null && hoverVocab !== selectedId && hoverVocab !== selectedIdB && entries?.[hoverVocab]) {
      push(1301, entries[hoverVocab].display || "∅", `ID ${hoverVocab}`, 1, vocabStationWorld(hoverVocab));
    }
    if (selectedId != null) {
      push(1400, (side === "diff" ? selectedId === selectedIdB ? "A=B " : "A " : "") + `row ${selectedId}`, dim != null ? `col ${dim}` : "selected row", 1, matrixStationWorld(selectedId, 0, matrixMode, selectedId, windowRowB));
    }
    if (side === "diff" && selectedIdB != null && selectedIdB !== selectedId) {
      push(1401, `B row ${selectedIdB}`, dim == null ? "selected row" : "col " + dim, 0, matrixStationWorld(selectedIdB, 0, matrixMode, selectedId, windowRowB));
    }
    if (dim == null && hoverDim != null) {
      push(1500, `j=${hoverDim}`, "embedding", 1, vectorStationWorld(hoverDim, "vector"));
    }
    const reserved = overlayReserved(size.width, size.height);
    const next = placeVocabularyLabels(candidates, reserved, { width: size.width, height: size.height }, 32);
    const key = next.map((l) => `${l.id}:${l.x | 0}:${l.y | 0}:${l.text}:${l.sub}`).join("|");
    if (key !== lastKey.current) {
      lastKey.current = key;
      setVocabularyLabels(next);
    }
    let transformer = false;
    scene.traverse((o) => {
      if (o.userData?.vocabularyTiles) return;
      if (o.userData?.navPoints || o.userData?.gcNav?.kind === "node") transformer = true;
      if (o.name === "nav-operation" || o.name === "nav-tensor" || o.name === "nav-distribution") transformer = true;
    });
    const w = window as Window & {
      __gcEmbedDebug?: {
        transformer: boolean;
        labels: number;
        selectedId: number | null;
        dim: number | null;
        l0: L0Status;
        matrix: boolean;
      };
      __gcEmbedPainted?: number;
    };
    w.__gcEmbedPainted = matrixMode ? 1 : 0;
    w.__gcEmbedDebug = {
      transformer,
      labels: next.length,
      selectedId,
      dim,
      l0: l0Status,
      matrix: true,
    };
  });
  useEffect(() => () => setVocabularyLabels([]), []);
  return null;
}

export function useSharedHeatmap(matrix: Float32Array|null, matrixMode: MatrixViewMode, selectedId:number|null,
  dim:number|null, scaleM:number, windowRowB:number|null=null, selectedIdB:number|null=null) {
  const tex = useMemo(() => {
    if (!matrix) return null;
    const t = new DataTexture(matrix, EMBED_DIM, EMBED_VOCAB, RedFormat, FloatType);
    t.magFilter = NearestFilter;
    t.minFilter = NearestFilter;
    t.needsUpdate = true;
    t.flipY = false;
    t.generateMipmaps = false;
    return t;
  }, [matrix]);
  useEffect(() => () => tex?.dispose(), [tex]);

  const heatMat = useMemo(() => {
    if (!tex) return null;
    return new ShaderMaterial({
      uniforms: {
        uMap: { value: tex },
        uMax: { value: 1 },
        uRow0: { value: 0 },
        uRow1: { value: EMBED_VOCAB },
        uRows: { value: EMBED_VOCAB },
        uCols: { value: EMBED_DIM },
        uSelRowA: { value: -1 },
        uSelRowB: { value: -1 },
        uSelCol: { value: -1 },
        uHasB: { value: 0 },
      },
      vertexShader: EMBED_HEATMAP_VERT,
      fragmentShader: EMBED_HEATMAP_FRAG,
      transparent: true,
      toneMapped: false,
      side: DoubleSide,
    });
  }, [tex]);
  useEffect(() => () => heatMat?.dispose(), [heatMat]);
  useEffect(() => {
    if (!heatMat) return;
    const { r0, r1 } = matrixRowWindow(matrixMode, selectedId, EMBED_VOCAB, windowRowB);
    heatMat.uniforms.uMax.value = scaleM;
    heatMat.uniforms.uRow0.value = r0;
    heatMat.uniforms.uRow1.value = r1;
    heatMat.uniforms.uSelRowA.value = selectedId ?? -1;
    heatMat.uniforms.uSelRowB.value = selectedIdB ?? -1;
    heatMat.uniforms.uSelCol.value = dim ?? -1;
    heatMat.uniforms.uHasB.value = windowRowB != null ? 1 : 0;

  }, [heatMat, matrixMode, selectedId, selectedIdB, dim, scaleM, tex, windowRowB]);

  return heatMat;
}
