import { Line, Text } from "@react-three/drei";
import { BufferGeometry, Float32BufferAttribute } from "three";
import { matrixLinkCount, type MatrixLinkMode } from "./matrixLinks";
import { useFrame, useThree } from "@react-three/fiber";
import { useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ThreeEvent } from "@react-three/fiber";
import { DoubleSide, Color, InstancedMesh, Matrix4, Quaternion, Vector3 } from "three";
import { tilesAtBlockSize, tilesForViewport, type TensorTile } from "../inspection/tensorTiles";
import { detailCenterY, matrixExtent, MATRIX_GAP } from "./detailLayout";
import { detailViewProbe } from "./detailProbe";

type Props = {
  position: [number, number, number];
  values: Float32Array;
  valuesB?: Float32Array | null;
  mode: "A" | "B" | "diff";
  rows: number;
  cols: number;
  inputValues?: Float32Array | null;
  outputValues?: Float32Array | null;
  pickedFlat?: number | null;
  linkMode?: MatrixLinkMode;
  ownerLayer?: number;
  ownerStage?: number;
  ownerId?: string;
  onPickCell?: (r: number, c: number, flatIndex: number) => void;
};

const _mat = new Matrix4();
const _q = new Quaternion();
const _s = new Vector3();
const _p = new Vector3();
const _c = new Color();
const CAP = 8192;

function tone(v: number, span: number, hot: boolean): Color {
  const t = Math.max(-1, Math.min(1, v / span));
  const mag = Math.abs(t);
  if (t >= 0) _c.setRGB(0.55 + 0.45 * mag, 0.42 + 0.2 * mag, 0.28);
  else _c.setRGB(0.2, 0.55 + 0.25 * mag, 0.75 + 0.2 * mag);
  if (hot) _c.lerp(new Color("#f8fafc"), 0.55);
  return _c;
}

function spanOf(values: Float32Array): number {
  let m = 1e-6;
  for (let i = 0; i < values.length; i++) m = Math.max(m, Math.abs(values[i]));
  return m;
}

function capTiles(values: Float32Array, rows: number, cols: number, tiles: TensorTile[]): TensorTile[] {
  if (tiles.length <= CAP) return tiles;
  let block = 2;
  let out = tiles;
  while (out.length > CAP && block <= Math.max(rows, cols)) {
    out = tilesAtBlockSize(values, rows, cols, block, block);
    block *= 2;
  }
  return out;
}

export function TensorField({
  position,
  values,
  valuesB,
  mode,
  rows,
  cols,
  inputValues,
  outputValues,
  pickedFlat,
  linkMode = "selected",
  ownerLayer = 0,
  ownerStage = 10,
  ownerId = "",
  onPickCell,
}: Props) {
  const meshRef = useRef<InstancedMesh>(null);
  const inRef = useRef<InstancedMesh>(null);
  const outRef = useRef<InstancedMesh>(null);
  const { camera, size } = useThree();
  const [spanPx, setSpanPx] = useState(520);
  const display = useMemo(() => {
    if (mode === "diff" && valuesB && valuesB.length === values.length) {
      const d = new Float32Array(values.length);
      for (let i = 0; i < d.length; i++) d[i] = valuesB[i] - values[i];
      return d;
    }
    return mode === "B" && valuesB ? valuesB : values;
  }, [values, valuesB, mode]);
  const extent = matrixExtent(rows, cols);
  const centerY = detailCenterY(position[1], extent.height);
  const center: [number, number, number] = [position[0], centerY, position[2]];
  const tiles = useMemo(() => {
    const gridH = Math.max(64, spanPx);
    const gridW = gridH * (extent.width / extent.height);
    return capTiles(display, rows, cols, tilesForViewport(display, rows, cols, gridW, gridH, 8));
  }, [display, rows, cols, spanPx, extent.width, extent.height]);

  const globalSpan = useMemo(() => spanOf(display), [display]);
  const inSpan = useMemo(() => (inputValues ? spanOf(inputValues) : 1), [inputValues]);
  const outSpan = useMemo(() => (outputValues ? spanOf(outputValues) : 1), [outputValues]);
  const picked = pickedFlat != null && pickedFlat >= 0 ? pickedFlat : null;
  const pickedRow = picked != null ? Math.floor(picked / cols) : null;
  const pickedCol = picked != null ? picked % cols : null;

  useFrame(() => {
    const top = _p.set(center[0], center[1] + extent.height / 2, center[2]).project(camera);
    const bot = new Vector3(center[0], center[1] - extent.height / 2, center[2]).project(camera);
    const px = Math.abs(top.y - bot.y) * size.height * 0.5;
    setSpanPx((prev) => (Math.abs(prev - px) > 16 ? px : prev));
    const sampleCol = Math.min(cols - 1, 3);
    const sampleRow = Math.min(rows - 1, 28);
    const sy = center[1] + (0.5 - (sampleRow + 0.5) / rows) * extent.height;
    const sz = center[2] + ((sampleCol + 0.5) / cols - 0.5) * extent.width;
    const ndc = new Vector3(center[0], sy, sz).project(camera);
    detailViewProbe.mode = "matrix";
    detailViewProbe.rows = rows;
    detailViewProbe.cols = cols;
    detailViewProbe.spanPx = px;
    detailViewProbe.cellPx = px / rows;
    detailViewProbe.tiles = tiles.length;
    detailViewProbe.pickFlat = sampleRow * cols + sampleCol;
    detailViewProbe.pickSx = (ndc.x * 0.5 + 0.5) * size.width;
    detailViewProbe.pickSy = (1 - (ndc.y * 0.5 + 0.5)) * size.height;
  });

  useLayoutEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    mesh.count = tiles.length;
    const cw = extent.width / cols;
    const ch = extent.height / rows;
    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const rr = (t.r0 + t.r1) / 2;
      const cc = (t.c0 + t.c1) / 2;
      const lh = (t.r1 - t.r0) * ch * 0.9;
      const lw = (t.c1 - t.c0) * cw * 0.9;
      const y = center[1] + (0.5 - rr / rows) * extent.height;
      const z = center[2] + (cc / cols - 0.5) * extent.width;
      const hot =
        pickedRow != null &&
        pickedCol != null &&
        pickedRow >= t.r0 &&
        pickedRow < t.r1 &&
        pickedCol >= t.c0 &&
        pickedCol < t.c1;
      const rowHot = pickedRow != null && pickedRow >= t.r0 && pickedRow < t.r1;
      const colHot = pickedCol != null && pickedCol >= t.c0 && pickedCol < t.c1;
      _p.set(center[0], y, z);
      _s.set(hot ? 0.09 : 0.05, lh, lw);
      _mat.compose(_p, _q, _s);
      mesh.setMatrixAt(i, _mat);
      tone(t.mean, globalSpan, hot);
      if (rowHot && !hot) _c.lerp(new Color("#fde68a"), 0.55);
      if (colHot && !hot) _c.lerp(new Color("#67e8f9"), rowHot ? 0.45 : 0.55);
      mesh.setColorAt(i, _c);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [tiles, center, extent, cols, rows, globalSpan, pickedRow, pickedCol]);

  useLayoutEffect(() => {
    const paint = (
      mesh: InstancedMesh | null,
      data: Float32Array | null | undefined,
      along: "z" | "y",
      x: number,
      span: number,
    ) => {
      if (!mesh) return;
      if(!data){mesh.count=0;return;}
      const n = Math.min(data.length, along === "z" ? cols : rows);
      mesh.count = n;
      const step = along === "z" ? extent.width / cols : extent.height / rows;
      for (let i = 0; i < n; i++) {
        const y =
          along === "y"
            ? center[1] + (0.5 - (i + 0.5) / rows) * extent.height
            : center[1];
        const z =
          along === "z"
            ? center[2] + ((i + 0.5) / cols - 0.5) * extent.width
            : center[2] + extent.width / 2 + 0.42;
        const hot = along === "y" ? pickedRow === i : pickedCol === i;
        _p.set(x, y, z);
        const sy = along === "y" ? step * (hot ? 1.35 : 0.82) : hot ? 0.28 : 0.12;
        const sz = along === "z" ? step * (hot ? 1.35 : 0.82) : hot ? 0.28 : 0.12;
        _s.set(hot ? 0.16 : 0.07, sy, sz);
        _mat.compose(_p, _q, _s);
        mesh.setMatrixAt(i, _mat);
        tone(data[i] ?? 0, span, hot);
        mesh.setColorAt(i, _c);
      }
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    };
    paint(inRef.current, inputValues, "z", center[0] - MATRIX_GAP, inSpan);
    paint(outRef.current, outputValues, "y", center[0] + MATRIX_GAP, outSpan);
  }, [inputValues, outputValues, center, extent, cols, rows, inSpan, outSpan, pickedRow, pickedCol]);

  const onMatrixClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if(!onPickCell)return;
    const p=e.object.parent!.worldToLocal(e.point.clone());
    const r=Math.floor((.5-(p.y-center[1])/extent.height)*rows);
    const c=Math.floor((.5+(p.z-center[2])/extent.width)*cols);
    if(r>=0&&c>=0&&r<rows&&c<cols&&r*cols+c<values.length)onPickCell(r,c,r*cols+c);
  };
  const onOutClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const row = e.instanceId;
    if (row == null || !onPickCell) return;
    const c = pickedCol ?? 0;
    onPickCell(row, c, row * cols + c);
  };
  const onInClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const col = e.instanceId;
    if (col == null || !onPickCell) return;
    const r = pickedRow ?? 0;
    onPickCell(r, col, r * cols + col);
  };

  const linkGeometry = useMemo(() => {
    const count = matrixLinkCount(linkMode, rows, cols, pickedRow, pickedCol);
    if (linkMode === "selected" || count <= 0 || count > rows * cols) return null;
    const pairs: [number, number][] = [];
    if (linkMode === "row" && pickedRow != null) {
      for (let c = 0; c < cols; c++) pairs.push([pickedRow, c]);
    } else if (linkMode === "column" && pickedCol != null) {
      for (let r = 0; r < rows; r++) pairs.push([r, pickedCol]);
    } else if (linkMode === "filtered") {
      if (pickedRow != null) for (let c = 0; c < cols; c++) pairs.push([pickedRow, c]);
      else if (pickedCol != null) for (let r = 0; r < rows; r++) pairs.push([r, pickedCol]);
    } else if (linkMode === "all") {
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) pairs.push([r, c]);
    }
    const pos = new Float32Array(pairs.length * 4 * 3);
    let o = 0;
    const put = (x: number, y: number, z: number) => {
      pos[o++] = x;
      pos[o++] = y;
      pos[o++] = z;
    };
    for (const [r, c] of pairs) {
      const y = center[1] + (0.5 - (r + 0.5) / rows) * extent.height;
      const zIn = center[2] + ((c + 0.5) / cols - 0.5) * extent.width;
      const zOut = center[2] + extent.width / 2 + 0.42;
      put(center[0] - MATRIX_GAP, center[1], zIn);
      put(center[0], y, zIn);
      put(center[0], y, zIn);
      put(center[0] + MATRIX_GAP, y, zOut);
    }
    const geo = new BufferGeometry();
    geo.setAttribute("position", new Float32BufferAttribute(pos, 3));
    return geo;
  }, [linkMode, rows, cols, pickedRow, pickedCol, center, extent]);

  const link = useMemo(() => {
    if (pickedRow == null || pickedCol == null) return null;
    const y = center[1] + (0.5 - (pickedRow + 0.5) / rows) * extent.height;
    const zIn = center[2] + ((pickedCol + 0.5) / cols - 0.5) * extent.width;
    const zOut = center[2] + extent.width / 2 + 0.42;
    return [
      [center[0] - MATRIX_GAP, center[1], zIn],
      [center[0], y, zIn],
      [center[0] + MATRIX_GAP, y, zOut],
    ] as [number, number, number][];
  }, [pickedRow, pickedCol, center, rows, cols, extent]);

  return (
    <group>
      <mesh name="nav-pick-surface" position={center} rotation={[0,Math.PI/2,0]} onClick={onMatrixClick}
      userData={{
        gcNav: {
          kind: "matrix", count:values.length,
          id: `matrix/${rows}x${cols}`,
          rows,
          cols,
          center,
          width: extent.width,
          height: extent.height,
          layer: ownerLayer,
          stage: ownerStage,
          ownerId,
        },
      }}
    >
        <planeGeometry args={[extent.width,extent.height]} />
        <meshBasicMaterial side={DoubleSide} colorWrite={false} depthWrite={false} />
      </mesh>
      <instancedMesh
        ref={meshRef}
        args={[undefined, undefined, CAP]}
        raycast={()=>{}}
        frustumCulled={false}
        renderOrder={6}
      >
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh ref={inRef} args={[undefined, undefined, 512]} onClick={onInClick} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh ref={outRef} args={[undefined, undefined, 512]} onClick={onOutClick} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      {linkGeometry ? (
        <lineSegments geometry={linkGeometry} frustumCulled={false} renderOrder={7}>
          <lineBasicMaterial color="#e0f2fe" transparent opacity={0.9} />
        </lineSegments>
      ) : null}
      {linkMode === "selected" && link ? <Line points={link} color="#f8fafc" lineWidth={2} transparent opacity={0.95} /> : null}
      <Text position={[center[0] - MATRIX_GAP, center[1] - extent.height / 2 - 0.22, center[2]]} fontSize={0.15} color="#e8eef6" anchorX="center">
        {`Input [${cols}]`}
      </Text>
      <Text position={[center[0], center[1] + extent.height / 2 + 0.22, center[2]]} fontSize={0.17} color="#f8fafc" anchorX="center">
        {`Weights ${rows}×${cols}`}
      </Text>
      <Text position={[center[0] + MATRIX_GAP, center[1] - extent.height / 2 - 0.22, center[2] + extent.width / 2 + 0.42]} fontSize={0.15} color="#e8eef6" anchorX="center">
        {`Output [${rows}]`}
      </Text>
    </group>
  );
}
