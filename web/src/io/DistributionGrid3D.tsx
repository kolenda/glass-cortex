import { Billboard } from "@react-three/drei";
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import {
  AdditiveBlending,
  CylinderGeometry,
  DoubleSide,
  InstancedMesh,
  Matrix4,
  MeshBasicMaterial,
  Quaternion,
  SphereGeometry,
  Vector3,
} from "three";
import type { VocabularyEntry } from "./vocabulary";
import type { Ranking } from "./ranking";
import {
  vocabGridExtent,
  VOCAB_TOKEN_COUNT,
} from "./vocabularyGridLayout";
import { projectedCellSizePx, projectToCanvas } from "./vocabularyCamera";
import {
  labelLodFromCellPx,
  overlayReserved,
  placeVocabularyLabels,
  setVocabularyLabels,
  type LabelCandidate,
} from "./vocabularyLabels";
import {
  buildDistributionField,
  distributionFitCorners,
  distributionRadius,
  distributionStemRadius,
  distributionWorldPosition,
  formatDistValue,
  largestAbsDeltaIds,
  paintDistributionColor,
  vocabBasePosition,
  type DistSide,
  type DistStage,
  type DistVisualScale,
} from "./distributionField";

const _mat = new Matrix4();
const _pos = new Vector3();
const _scale = new Vector3();
const _q = new Quaternion();
const _qStem = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 2);
const _world = new Vector3();

export type DistributionGrid3DProps = {
  stage: DistStage;
  side: DistSide;
  rankingA: Ranking | null;
  rankingB: Ranking | null;
  deltaAvailable: boolean;
  topN: number;
  entries: VocabularyEntry[] | null;
  selected: number | null;
  hoverId: number | null;
  onSelect: (id: number) => void;
  onHover: (id: number | null) => void;
  onFocusToken?: (id: number) => void;
  generateSelectedId: number | null;
  overview?: boolean;
  visualScale: DistVisualScale;
};

export function DistributionGrid3D({
  stage,
  side,
  rankingA,
  rankingB,
  deltaAvailable,
  topN,
  entries,
  selected,
  hoverId,
  onSelect,
  onHover,
  onFocusToken,
  generateSelectedId,
  overview = false, visualScale,
}: DistributionGrid3DProps) {
  const field = useMemo(
    () => buildDistributionField(stage, side, rankingA, rankingB, deltaAvailable, topN, visualScale),
    [stage, side, rankingA, rankingB, deltaAvailable, topN, visualScale],
  );
  const emphasize = useMemo(() => {
    const s = new Uint8Array(VOCAB_TOKEN_COUNT);
    for (const id of field.topIds) s[id] = 1;
    return s;
  }, [field]);

  const coreRef = useRef<InstancedMesh>(null);
  const glowRef = useRef<InstancedMesh>(null);
  const stemRef = useRef<InstancedMesh>(null);
  const coreGeo = useMemo(() => new SphereGeometry(1, overview ? 7 : 14, overview ? 6 : 12), [overview]);
  const glowGeo = useMemo(() => new SphereGeometry(1, overview ? 6 : 10, overview ? 4 : 8), [overview]);
  const stemGeo = useMemo(() => new CylinderGeometry(1, 1, 1, 6, 1, true), []);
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
  const stemMat = useMemo(
    () => new MeshBasicMaterial({ transparent: true, toneMapped: false, depthWrite: false, color: "#ffffff", opacity: 0.92 }),
    [],
  );
  const ringMat = useMemo(
    () =>
      new MeshBasicMaterial({
        color: "#38bdf8",
        transparent: true,
        opacity: 1,
        depthWrite: false,
        depthTest: false,
        side: DoubleSide,
        toneMapped: false,
      }),
    [],
  );
  const argmaxMat = useMemo(
    () =>
      new MeshBasicMaterial({
        color: "#facc15",
        transparent: true,
        opacity: 1,
        depthWrite: false,
        depthTest: false,
        side: DoubleSide,
        toneMapped: false,
      }),
    [],
  );
  const sampledMat = useMemo(
    () =>
      new MeshBasicMaterial({
        color: "#e879f9",
        transparent: true,
        opacity: 0.95,
        depthWrite: false,
        depthTest: false,
        side: DoubleSide,
        toneMapped: false,
      }),
    [],
  );

  const extent = vocabGridExtent;
  const selectedR = selected != null
    ? distributionRadius(emphasize[selected] === 1, true, hoverId === selected, field.argmax === selected)
    : 0.06;
  const argmaxR = field.argmax != null
    ? distributionRadius(emphasize[field.argmax] === 1, selected === field.argmax, hoverId === field.argmax, true)
    : 0.06;

  useEffect(() => {
    const core = coreRef.current;
    const glow = glowRef.current;
    const stem = stemRef.current;
    if (!core || !glow || !stem) return;
    const ready = !field.unavailable;
    core.count = ready ? VOCAB_TOKEN_COUNT : 0;
    glow.count = ready ? VOCAB_TOKEN_COUNT : 0;
    stem.count = ready ? VOCAB_TOKEN_COUNT : 0;
    if (!ready) {
      core.instanceMatrix.needsUpdate = true;
      glow.instanceMatrix.needsUpdate = true;
      stem.instanceMatrix.needsUpdate = true;
      return;
    }
    for (let id = 0; id < VOCAB_TOKEN_COUNT; id++) {
      const [x, y] = vocabBasePosition(id);
      const h = field.heights[id];
      const emp = emphasize[id] === 1;
      const sel = selected === id;
      const hov = hoverId === id;
      const r = distributionRadius(emp, sel, hov, field.argmax === id);
      _pos.set(x, y, h);
      _scale.set(r, r, r);
      _mat.compose(_pos, _q, _scale);
      core.setMatrixAt(id, _mat);
      const glowR = r * (sel ? 1.7 : 1.85);
      _scale.set(glowR, glowR, glowR);
      _mat.compose(_pos, _q, _scale);
      glow.setMatrixAt(id, _mat);
      const col = paintDistributionColor(field, id, emp, sel);
      core.setColorAt(id, col);
      glow.setColorAt(id, col.clone().multiplyScalar(sel ? 0.7 : 0.45));
      const len = Math.max(Math.abs(h), 0.002);
      _pos.set(x, y, h * 0.5);
      const stemR = distributionStemRadius(emp, sel);
      _scale.set(stemR, len, stemR);
      _mat.compose(_pos, _qStem, _scale);
      stem.setMatrixAt(id, _mat);
      stem.setColorAt(id, col.clone().multiplyScalar(emp || sel ? 0.9 : 0.32));
    }
    core.instanceMatrix.needsUpdate = true;
    glow.instanceMatrix.needsUpdate = true;
    stem.instanceMatrix.needsUpdate = true;
    if (core.instanceColor) core.instanceColor.needsUpdate = true;
    if (glow.instanceColor) glow.instanceColor.needsUpdate = true;
    if (stem.instanceColor) stem.instanceColor.needsUpdate = true;
    const w = window as Window & { __gcDistPainted?: number };
    w.__gcDistPainted = VOCAB_TOKEN_COUNT;
  }, [field, emphasize, selected, hoverId]);

  useEffect(() => {
    return () => {
      coreGeo.dispose();
      glowGeo.dispose();
      stemGeo.dispose();
      coreMat.dispose();
      glowMat.dispose();
      stemMat.dispose();
      ringMat.dispose();
      argmaxMat.dispose();
      sampledMat.dispose();
      setVocabularyLabels([]);
    };
  }, [coreGeo, glowGeo, stemGeo, coreMat, glowMat, stemMat, ringMat, argmaxMat, sampledMat]);

  const handleClick = (ev: ThreeEvent<MouseEvent>) => {
    ev.stopPropagation();
    if (ev.delta >= 5 || ev.button !== 0) return;
    const id = ev.instanceId;
    if (id == null || id < 0) return;
    onSelect(id);
  };

  const argmaxPos = field.argmax != null ? distributionWorldPosition(field.argmax, field.heights[field.argmax]) : null;
  const sampledPos =
    generateSelectedId != null && generateSelectedId !== field.argmax
      ? distributionWorldPosition(generateSelectedId, field.heights[generateSelectedId])
      : null;
  const selectedPos = selected != null ? distributionWorldPosition(selected, field.heights[selected]) : null;

  return (
    <group name="nav-distribution" userData={{ gcNav: { kind: "distribution", id: "output/distribution" } }}>
      <mesh position={[0, 0, 0]} renderOrder={-2} raycast={() => {}}>
        <planeGeometry args={[extent.width + 0.28, extent.height + 0.22]} />
        <meshBasicMaterial color="#152033" transparent opacity={0.32} depthWrite={false} side={DoubleSide} toneMapped={false} />
      </mesh>
      <mesh position={[0, 0, 0]} renderOrder={-1} raycast={() => {}}>
        <planeGeometry args={[extent.width + 0.28, extent.height + 0.22]} />
        <meshBasicMaterial color="#88ccff" transparent opacity={0.22} depthWrite={false} side={DoubleSide} toneMapped={false} wireframe />
      </mesh>
      <instancedMesh
        ref={stemRef}
        args={[stemGeo, stemMat, VOCAB_TOKEN_COUNT]}
        frustumCulled={false}
        renderOrder={3}
        onClick={handleClick}
        onPointerMove={(ev) => {
          const id = ev.instanceId;
          onHover(id == null ? null : id);
        }}
        onPointerOut={() => onHover(null)}
        onDoubleClick={(ev) => {
          ev.stopPropagation();
          const id = ev.instanceId;
          if (id == null || id < 0) return;
          onSelect(id);
          onFocusToken?.(id);
        }}
      />
      <instancedMesh ref={glowRef} args={[glowGeo, glowMat, VOCAB_TOKEN_COUNT]} frustumCulled={false} renderOrder={4} raycast={() => {}} />
      <instancedMesh
        ref={coreRef}
        args={[coreGeo, coreMat, VOCAB_TOKEN_COUNT]}
        frustumCulled={false}
        renderOrder={5}
        onClick={handleClick}
        onPointerMove={(ev) => {
          const id = ev.instanceId;
          onHover(id == null ? null : id);
        }}
        onPointerOut={() => onHover(null)}
        onDoubleClick={(ev) => {
          ev.stopPropagation();
          const id = ev.instanceId;
          if (id == null || id < 0) return;
          onSelect(id);
          onFocusToken?.(id);
        }}
        userData={{ distributionTiles: VOCAB_TOKEN_COUNT }}
      />
      {selectedPos ? (
        <Billboard position={selectedPos} renderOrder={20}>
          <mesh material={ringMat} raycast={() => {}}>
            <ringGeometry args={[selectedR * 1.32, selectedR * 1.58, 64]} />
          </mesh>
        </Billboard>
      ) : null}
      {stage === "prediction" && side !== "diff" && argmaxPos ? (
        <Billboard position={argmaxPos} renderOrder={18}>
          <mesh material={argmaxMat} raycast={() => {}}>
            <ringGeometry args={[argmaxR * 1.38, argmaxR * 1.72, 64]} />
          </mesh>
        </Billboard>
      ) : null}
      {stage === "prediction" && sampledPos ? (
        <Billboard position={sampledPos} renderOrder={19}>
          <mesh material={sampledMat} raycast={() => {}}>
            <ringGeometry args={[0.042, 0.056, 48]} />
          </mesh>
        </Billboard>
      ) : null}
      {!overview && <DistributionLabels
        field={field}
        entries={entries}
        selected={selected}
        hoverId={hoverId}
        emphasize={emphasize}
        stage={stage}
        side={side}
      />}
    </group>
  );
}

function DistributionLabels({
  field,
  entries,
  selected,
  hoverId,
  emphasize,
  stage,
  side,
}: {
  field: ReturnType<typeof buildDistributionField>;
  entries: VocabularyEntry[] | null;
  selected: number | null;
  hoverId: number | null;
  emphasize: Uint8Array;
  stage: DistStage;
  side: DistSide;
}) {
  const { camera, size, scene } = useThree();
  const lastKey = useRef("");
  useFrame(() => {
    if (field.unavailable) {
      setVocabularyLabels([]);
      return;
    }
    const cam = camera as import("three").PerspectiveCamera;
    const cellPx = projectedCellSizePx(cam, size.width, size.height);
    const lod = labelLodFromCellPx(cellPx);
    const candidates: LabelCandidate[] = [];
    const seen = new Set<number>();
    const push = (id: number, priority: number) => {
      if (seen.has(id)) return;
      seen.add(id);
      const [x, y, z] = distributionWorldPosition(id, field.heights[id]);
      _world.set(x, y, z);
      const p = projectToCanvas(_world, cam, size.width, size.height);
      if (!p.visible) return;
      const name = entries?.[id]?.display || (entries ? "∅" : `ID ${id}`);
      const rank = stage === "prediction" && side !== "diff" ? field.rankById?.[id] : null;
      candidates.push({
        id,
        text: rank != null ? `#${rank} ${name}` : name,
        sub: formatDistValue(field.unit, field.values[id]),
        priority,
        sx: p.x,
        sy: p.y,
      });
    };
    if (selected != null) push(selected, 0);
    if (hoverId != null) push(hoverId, 1);
    if (field.argmax != null) push(field.argmax, 1.5);
    const ranked = field.topIds.slice(0, lod === "far" ? 5 : 8);
    ranked.forEach((id, i) => push(id, 2 + i * 0.01));
    if (side === "diff") {
      largestAbsDeltaIds(field.values, 6).forEach((id, i) => push(id, 3 + i * 0.01));
    }
    if (lod === "close") {
      for (let id = 0; id < VOCAB_TOKEN_COUNT; id++) {
        if (id === selected || id === hoverId || emphasize[id]) continue;
        _world.set(...distributionWorldPosition(id, field.heights[id]));
        const p = projectToCanvas(_world, cam, size.width, size.height);
        if (Math.hypot(p.x - size.width / 2, p.y - size.height / 2) < size.height * 0.28) push(id, 4);
      }
    }
    const reserved = overlayReserved(size.width, size.height);
    const next = placeVocabularyLabels(candidates, reserved, { width: size.width, height: size.height });
    const key = next.map((l) => `${l.id}:${l.x | 0}:${l.y | 0}:${l.sub}`).join("|");
    if (key !== lastKey.current) {
      lastKey.current = key;
      setVocabularyLabels(next);
    }
    let transformer = false;
    scene.traverse((o) => {
      if (o.userData?.distributionTiles || o.userData?.vocabularyTiles) return;
      if (o.userData?.navPoints || o.name === "nav-operation" || o.name === "nav-tensor") transformer = true;
    });
    const w = window as Window & {
      __gcDistDebug?: {
        cellPx: number;
        labels: number;
        transformer: boolean;
        stage: string;
        side: string;
        scaleM: number;
        argmax: number | null;
        value269: number;
        unit: string;
        corners: Vector3[];
      };
    };
    w.__gcDistDebug = {
      cellPx,
      labels: next.length,
      transformer,
      stage,
      side,
      scaleM: field.scaleM,
      argmax: field.argmax,
      value269: field.values[269],
      unit: field.unit,
      corners: distributionFitCorners(field.heights),
    };
  });
  return null;
}
