import { Billboard } from "@react-three/drei";
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import {
  AdditiveBlending,
  DoubleSide,
  Group,
  InstancedMesh,
  Matrix4,
  MeshBasicMaterial,
  Quaternion,
  SphereGeometry,
  Vector3,
} from "three";
import type { VocabularyEntry } from "./vocabulary";
import { buildVocabularyUsage, vocabularyEntryMatches, type VocabularyUsageMaps } from "./vocabularyFilter";
import {
  vocabGridExtent,
  vocabLocalPosition,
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
  paintTokenCore,
  paintTokenGlow,
  tokenMembership,
  tokenRadius,
} from "./vocabularyVisual";

const _mat = new Matrix4();
const _pos = new Vector3();
const _scale = new Vector3();
const _q = new Quaternion();
const _world = new Vector3();


export type VocabularyGrid3DProps = {
  entries: VocabularyEntry[] | null;
  idsA: readonly number[] | null;
  idsB: readonly number[] | null;
  query: string;
  filter: string;
  selected: number | null;
  selectedB?: number | null;
  onSelect: (id: number) => void;
  onHover: (id: number | null) => void;
  hoverId: number | null;
  onFocusToken?: (id: number) => void;
  showLabels?: boolean;
  compactLabels?: boolean;
};

export function VocabularyGrid3D({
  entries,
  idsA,
  idsB,
  query,
  filter,
  selected,
  selectedB = null,
  onSelect,
  onHover,
  hoverId,
  onFocusToken,
  showLabels = true,
  compactLabels = false,
}: VocabularyGrid3DProps) {
  const groupRef = useRef<Group>(null);
  const usage = useMemo(() => buildVocabularyUsage(idsA, idsB), [idsA, idsB]);
  const matchMask = useMemo(() => {
    if (!entries) return new Uint8Array(0);
    const m = new Uint8Array(VOCAB_TOKEN_COUNT);
    for (let i = 0; i < entries.length; i++) {
      m[i] = vocabularyEntryMatches(entries[i], query, filter, usage) ? 1 : 0;
    }
    return m;
  }, [entries, query, filter, usage]);
  const searching = query.trim().length > 0 || filter !== "all";

  const coreRef = useRef<InstancedMesh>(null);
  const glowRef = useRef<InstancedMesh>(null);
  const coreGeo = useMemo(() => new SphereGeometry(1, 14, 12), []);
  const glowGeo = useMemo(() => new SphereGeometry(1, 10, 8), []);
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
  const ringMat = useMemo(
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

  const extent = vocabGridExtent;
  const selectedMem = selected != null ? tokenMembership(selected, usage, idsA, idsB) : "none";
  const selectedMatch = selected != null && matchMask[selected] === 1;
  const selectedRadius =
    selected != null
      ? tokenRadius(selectedMem, selectedMatch, true, hoverId === selected, searching && selectedMatch)
      : 0.06;

  useEffect(() => {
    const core = coreRef.current;
    const glow = glowRef.current;
    if (!core || !glow || !entries) return;
    core.count = VOCAB_TOKEN_COUNT;
    glow.count = VOCAB_TOKEN_COUNT;
    for (let id = 0; id < VOCAB_TOKEN_COUNT; id++) {
      const entry = entries[id];
      const match = matchMask[id] === 1;
      const sel = selected === id || selectedB === id;
      const hov = hoverId === id;
      const [x, y, z] = vocabLocalPosition(id);
      const mem = tokenMembership(id, usage, idsA, idsB);
      const r = tokenRadius(mem, match, sel, hov, searching && match);
      _pos.set(x, y, z);
      _scale.set(r, r, r);
      _mat.compose(_pos, _q, _scale);
      core.setMatrixAt(id, _mat);
      const glowR = r * (sel ? 1.72 : 1.85);
      _scale.set(glowR, glowR, glowR);
      _mat.compose(_pos, _q, _scale);
      glow.setMatrixAt(id, _mat);
      core.setColorAt(id, paintTokenCore(entry, mem, match, sel, hov, searching && match));
      glow.setColorAt(id, paintTokenGlow(mem, match, sel));
    }
    core.instanceMatrix.needsUpdate = true;
    glow.instanceMatrix.needsUpdate = true;
    if (core.instanceColor) core.instanceColor.needsUpdate = true;
    if (glow.instanceColor) glow.instanceColor.needsUpdate = true;
    const w = window as Window & { __gcVocabPainted?: number; __gcVocabTiles?: number };
    w.__gcVocabPainted = VOCAB_TOKEN_COUNT;
    w.__gcVocabTiles = VOCAB_TOKEN_COUNT;
  }, [entries, matchMask, selected, selectedB, hoverId, usage, idsA, idsB, searching]);

  useEffect(() => {
    return () => {
      coreGeo.dispose();
      glowGeo.dispose();
      coreMat.dispose();
      glowMat.dispose();
      ringMat.dispose();
      if (showLabels) setVocabularyLabels([]);
    };
  }, [coreGeo, glowGeo, coreMat, glowMat, ringMat, showLabels]);

  const handleClick = (ev: ThreeEvent<MouseEvent>) => {
    ev.stopPropagation();
    if (ev.delta >= 5 || ev.button !== 0) return;
    const id = ev.instanceId;
    if (id == null || id < 0 || !entries?.[id]) return;
    onSelect(id);
  };

  return (
    <group ref={groupRef} name="nav-vocabulary" userData={{ gcNav: { kind: "vocabulary", id: "vocabulary/grid" } }}>
      <mesh position={[0, 0, -0.08]} renderOrder={-2} raycast={() => {}}>
        <planeGeometry args={[extent.width + 0.35, extent.height + 0.28]} />
        <meshBasicMaterial color="#0b1220" transparent opacity={0.45} depthWrite={false} toneMapped={false} />
      </mesh>
      <instancedMesh
        ref={glowRef}
        args={[glowGeo, glowMat, VOCAB_TOKEN_COUNT]}
        frustumCulled={false}
        renderOrder={4}
        raycast={() => {}}
      />
      <instancedMesh
        ref={coreRef}
        args={[coreGeo, coreMat, VOCAB_TOKEN_COUNT]}
        frustumCulled={false}
        renderOrder={5}
        onClick={handleClick}
        onPointerMove={(ev) => {
          const id = ev.instanceId;
          if (id == null || !entries?.[id]) {
            onHover(null);
            return;
          }
          onHover(id);
        }}
        onPointerOut={() => onHover(null)}
        onDoubleClick={(ev) => {
          ev.stopPropagation();
          const id = ev.instanceId;
          if (id == null || id < 0 || !entries?.[id]) return;
          onSelect(id);
          onFocusToken?.(id);
        }}
        userData={{ vocabularyTiles: VOCAB_TOKEN_COUNT }}
      />
      {selected != null && entries?.[selected] ? (
        <Billboard position={[...vocabLocalPosition(selected)]} renderOrder={20}>
          <mesh material={ringMat} raycast={() => {}}>
            <ringGeometry args={[selectedRadius * 1.32, selectedRadius * 1.58, 64]} />
          </mesh>
        </Billboard>
      ) : null}
      {selectedB != null && selectedB !== selected && entries?.[selectedB] ? (
        <Billboard position={[...vocabLocalPosition(selectedB)]} renderOrder={20}>
          <mesh material={ringMat} raycast={() => {}}>
            <ringGeometry args={[selectedRadius * 1.32, selectedRadius * 1.58, 64]} />
          </mesh>
        </Billboard>
      ) : null}
      {showLabels ? (
        <VocabularyGridLabels
          groupRef={groupRef}
          entries={entries}
          selected={selected}
          hoverId={hoverId}
          matchMask={matchMask}
          usage={usage}
          idsA={idsA}
          idsB={idsB}
          query={query}
          compact={compactLabels}
        />
      ) : null}
    </group>
  );
}

function worldVocabPosition(id: number, group: Group | null, out: Vector3): Vector3 {
  out.set(...vocabLocalPosition(id));
  if (group) group.localToWorld(out);
  return out;
}

function VocabularyGridLabels({
  groupRef,
  entries,
  selected,
  hoverId,
  matchMask,
  usage,
  idsA,
  idsB,
  query,
  compact,
}: {
  groupRef: { current: Group | null };
  entries: VocabularyEntry[] | null;
  selected: number | null;
  hoverId: number | null;
  matchMask: Uint8Array;
  usage: VocabularyUsageMaps;
  idsA: readonly number[] | null;
  idsB: readonly number[] | null;
  query: string;
  compact: boolean;
}) {
  const { camera, size, scene } = useThree();
  const lastKey = useRef("");
  useFrame(() => {
    if (!entries) {
      setVocabularyLabels([]);
      return;
    }
    const cam = camera as import("three").PerspectiveCamera;
    const group = groupRef.current;
    worldVocabPosition(0, group, _world);
    const a = projectToCanvas(_world, cam, size.width, size.height);
    worldVocabPosition(1, group, _world);
    const b = projectToCanvas(_world, cam, size.width, size.height);
    const cellPx = group ? Math.hypot(b.x - a.x, b.y - a.y) : projectedCellSizePx(cam, size.width, size.height);
    const lod = labelLodFromCellPx(cellPx);
    const searching = query.trim().length > 0;
    const candidates: LabelCandidate[] = [];
    const push = (id: number, priority: number, withId: boolean) => {
      const e = entries[id];
      if (!e) return;
      worldVocabPosition(id, group, _world);
      const p = projectToCanvas(_world, cam, size.width, size.height);
      if (!p.visible) return;
      candidates.push({
        id,
        text: e.display || "∅",
        sub: withId ? `ID ${id}` : "",
        priority,
        sx: p.x,
        sy: p.y,
      });
    };
    if (selected != null) push(selected, 0, true);
    if (hoverId != null && hoverId !== selected) push(hoverId, 1, lod === "close");
    if (lod === "far") {
      if (searching) {
        let n = 0;
        for (let id = 0; id < VOCAB_TOKEN_COUNT && n < 6; id++) {
          if (id === selected || id === hoverId) continue;
          if (matchMask[id] !== 1) continue;
          push(id, 2, false);
          n++;
        }
      }
    } else {
      for (let id = 0; id < VOCAB_TOKEN_COUNT; id++) {
        if (id === selected || id === hoverId) continue;
        const match = matchMask[id] === 1;
        const mem = tokenMembership(id, usage, idsA, idsB);
        if (searching && match) {
          push(id, 2, lod === "close");
          continue;
        }
        if (mem !== "none" && match) {
          push(id, 3, lod === "close");
          continue;
        }
        if (!compact && lod === "close" && match && cellPx > 52) {
          worldVocabPosition(id, group, _world);
          const p = projectToCanvas(_world, cam, size.width, size.height);
          const near = Math.hypot(p.x - size.width / 2, p.y - size.height / 2) < size.height * 0.42;
          if (near) push(id, 4, true);
        }
      }
    }
    const reserved = overlayReserved(size.width, size.height);
    const next = placeVocabularyLabels(candidates, reserved, { width: size.width, height: size.height });
    const key = next.map((l) => `${l.id}:${l.x | 0}:${l.y | 0}:${l.text}`).join("|");
    if (key !== lastKey.current) {
      lastKey.current = key;
      setVocabularyLabels(next);
    }
    const w = window as Window & {
      __gcVocabDebug?: {
        cellPx: number;
        lod: string;
        labels: number;
        corners: { id: number; x: number; y: number; visible: boolean }[];
        transformer: boolean;
      };
    };
    const corners = [0, 31, 480, 511].map((id) => {
      worldVocabPosition(id, group, _world);
      const p = projectToCanvas(_world, cam, size.width, size.height);
      return { id, x: p.x, y: p.y, visible: p.visible };
    });
    let transformer = false;
    scene.traverse((o) => {
      if (o.userData?.vocabularyTiles) return;
      if (o.userData?.navPoints || o.userData?.gcNav?.kind === "node") transformer = true;
      if (o.name === "nav-operation" || o.name === "nav-tensor") transformer = true;
    });
    w.__gcVocabDebug = {
      cellPx,
      lod,
      labels: next.length,
      corners,
      transformer,
    };
  });
  return null;
}
