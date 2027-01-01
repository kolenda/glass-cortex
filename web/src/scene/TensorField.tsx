import { matrixHex, matrixIntensity, type MatrixScale } from "../inspection/matrixDisplay";
import { Line, Text } from "@react-three/drei";
import { BufferGeometry, Float32BufferAttribute } from "three";
import { matrixLinkCount, type MatrixLinkMode } from "./matrixLinks";
import { useFrame, useThree } from "@react-three/fiber";
import { useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ThreeEvent } from "@react-three/fiber";
import { BackSide, Color, DoubleSide, InstancedMesh, Matrix4, Quaternion, Vector3 } from "three";
import { tilesAtBlockSize, tilesForViewport, type TensorTile } from "../inspection/tensorTiles";
import { detailCenterY, matrixExtent, MATRIX_GAP } from "./detailLayout";
import { detailViewProbe } from "./detailProbe";
import { linearTerm } from "../inspection/fp32";
import { scaleIntensity, signedRgb } from "../inspection/scaleMap";
import { scaleM } from "../inspection/scaleProfile";
import {
  gpuUploadFrozen,
  mixIntensity,
  noteClock,
  publishLod34Probe,
  shouldInterpolate,
  transitionMs,
  type LiveGpuClock,
  ATTENTION_CAPACITY,
  MATRIX_CELL_CAP,
} from "./liveGpu";

type Props = {
  position: [number, number, number];
  values: Float32Array;
  display: Float32Array;
  scale: MatrixScale;
  mode: "A" | "B" | "diff";
  rows: number;
  cols: number;
  inputValues?: Float32Array | null;
  outputValues?: Float32Array | null;
  inputB?: Float32Array | null;
  outputB?: Float32Array | null;
  parentInput?: Float32Array | null;
  parentOutput?: Float32Array | null;
  pickedFlat?: number | null;
  linkMode?: MatrixLinkMode;
  ownerLayer?: number;
  ownerStage?: number;
  ownerId?: string;
  onPickCell?: (r: number, c: number, flatIndex: number) => void;
  matrixSource?: "weight" | "activation";
  showOperands: boolean;
  inputM?: number;
  outputM?: number;
  visibleCols?: number | null;
  frameId?: number | null;
  clock?: LiveGpuClock;
  overlay?: "none" | "temporal";
  temporalAvailable?: boolean;
};

const _mat = new Matrix4();
const _q = new Quaternion();
const _s = new Vector3();
const _p = new Vector3();
const _c = new Color();
const CAP = MATRIX_CELL_CAP;

function paintSigned(value: number, _M: number, intensity: number, hot: boolean): Color {
  const rgb = signedRgb(value, intensity);
  _c.setRGB(rgb[0], rgb[1], rgb[2]);
  if (hot) _c.lerp(new Color("#f8fafc"), 0.35);
  return _c;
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

function mixSide(
  a: ArrayLike<number> | null | undefined,
  b: ArrayLike<number> | null | undefined,
  mode: "A" | "B" | "diff",
  i: number,
): number | null {
  const va = a && i < a.length ? Number(a[i]) : null;
  const vb = b && i < b.length ? Number(b[i]) : null;
  if (mode === "B") return vb != null && Number.isFinite(vb) ? vb : null;
  if (mode === "diff") {
    if (va == null || vb == null || !Number.isFinite(va) || !Number.isFinite(vb)) return null;
    return vb - va;
  }
  return va != null && Number.isFinite(va) ? va : null;
}

export function TensorField({
  position,
  values,
  display,
  scale,
  mode,
  rows,
  cols,
  inputValues,
  outputValues,
  inputB,
  outputB,
  parentInput,
  parentOutput,
  pickedFlat,
  linkMode = "selected",
  ownerLayer = 0,
  ownerStage = 10,
  ownerId = "",
  onPickCell,
  matrixSource = "weight",
  showOperands,
  inputM,
  outputM,
  visibleCols = null,
  frameId = null,
  clock = { playback: "paused", rate: 2, k: null },
  overlay = "none",
  temporalAvailable = false,
}: Props) {
  const meshRef = useRef<InstancedMesh>(null);
  const inRef = useRef<InstancedMesh>(null);
  const outRef = useRef<InstancedMesh>(null);
  const outlineX = useRef<InstancedMesh>(null);
  const outlineY = useRef<InstancedMesh>(null);
  const glowInRef = useRef<InstancedMesh>(null);
  const glowOutRef = useRef<InstancedMesh>(null);
  const { camera, size, gl } = useThree();
  const [spanPx, setSpanPx] = useState(520);
  const attention = ownerStage === 7 || ownerStage === 8;
  const gridCols = cols;
  const liveCols = visibleCols ?? (attention ? Math.min(cols, ATTENTION_CAPACITY) : cols);

  const layoutRef = useRef("");
  const animRef = useRef({
    t0: 0,
    duration: 0,
    fromX: new Float32Array(ATTENTION_CAPACITY),
    toX: new Float32Array(ATTENTION_CAPACITY),
    fromY: new Float32Array(LINEAR_Y_CAP()),
    toY: new Float32Array(LINEAR_Y_CAP()),
    signX: new Int8Array(ATTENTION_CAPACITY),
    signY: new Int8Array(LINEAR_Y_CAP()),
    mix: 1,
  });

  const extent = matrixExtent(rows, gridCols);
  const centerY = detailCenterY(position[1], extent.height);
  const center: [number, number, number] = [position[0], centerY, position[2]];
  const tiles = useMemo(() => {
    const gridH = Math.max(64, spanPx);
    const gridW = gridH * (extent.width / extent.height);
    return capTiles(display, rows, gridCols, tilesForViewport(display, rows, gridCols, gridW, gridH, 8));
  }, [display, rows, gridCols, spanPx, extent.width, extent.height]);

  const layoutKey = `${rows}x${cols}:${center.join(",")}:${tiles.length}:${pickedFlat}`;
  const inputY = centerY - extent.height / 2 - MATRIX_GAP;
  const outputX = center[0] + extent.width / 2 + MATRIX_GAP;
  const wM = scale.M;
  const xM = inputM ?? scaleM("stageRms", 9).M;
  const yM = outputM ?? scaleM("stageRms", 10).M;
  const cM = scaleM("contrib").M;
  const picked = pickedFlat != null && pickedFlat >= 0 ? pickedFlat : null;
  const pickedRow = picked != null ? Math.floor(picked / cols) : null;
  const pickedCol = picked != null ? picked % cols : null;
  const selectionOutline = useMemo(() => {
    if (pickedRow == null || pickedCol == null || pickedRow >= rows || pickedCol >= cols) return null;
    const x = center[0] + ((pickedCol + 0.5) / gridCols - 0.5) * extent.width;
    const y = center[1] + (0.5 - (pickedRow + 0.5) / rows) * extent.height;
    const halfWidth = extent.width / gridCols * 0.48;
    const halfHeight = extent.height / rows * 0.48;
    const z = center[2] + 0.0451;
    return [
      [x - halfWidth, y - halfHeight, z],
      [x + halfWidth, y - halfHeight, z],
      [x + halfWidth, y + halfHeight, z],
      [x - halfWidth, y + halfHeight, z],
      [x - halfWidth, y - halfHeight, z],
    ] as [number, number, number][];
  }, [pickedRow, pickedCol, rows, cols, gridCols, center[0], center[1], center[2], extent.width, extent.height]);

  const stripX = useMemo(() => {
    const n = matrixSource === "weight" ? cols : liveCols;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = mixSide(inputValues, inputB, mode, i) ?? Number.NaN;
    }
    return out;
  }, [inputValues, inputB, parentInput, mode, overlay, temporalAvailable, cols, liveCols, matrixSource]);

  const stripY = useMemo(() => {
    const n = rows;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = mixSide(outputValues, outputB, mode, i) ?? Number.NaN;
    }
    return out;
  }, [outputValues, outputB, parentOutput, mode, overlay, temporalAvailable, rows]);

  useFrame(() => {
    const top = _p.set(center[0], center[1] + extent.height / 2, center[2]).project(camera);
    const bot = new Vector3(center[0], center[1] - extent.height / 2, center[2]).project(camera);
    const px = Math.abs(top.y - bot.y) * size.height * 0.5;
    setSpanPx((prev) => (Math.abs(prev - px) > 16 ? px : prev));
    const sampleCol = Math.min(Math.max(liveCols, 1) - 1, 3);
    const sampleRow = Math.min(rows - 1, 28);
    const sy = center[1] + (0.5 - (sampleRow + 0.5) / rows) * extent.height;
    const sx = center[0] + ((sampleCol + 0.5) / gridCols - 0.5) * extent.width;
    const ndc = new Vector3(sx, sy, center[2]).project(camera);
    detailViewProbe.mode = "matrix";
    detailViewProbe.rows = rows;
    detailViewProbe.cols = cols;
    detailViewProbe.spanPx = px;
    detailViewProbe.cellPx = px / rows;
    detailViewProbe.tiles = tiles.length;
    detailViewProbe.pickFlat = sampleRow * cols + sampleCol;
    detailViewProbe.pickSx = (ndc.x * 0.5 + 0.5) * size.width;
    detailViewProbe.pickSy = (1 - (ndc.y * 0.5 + 0.5)) * size.height;

    const anim = animRef.current;
    const now = performance.now();
    const mix = anim.duration > 0 ? Math.min(1, (now - anim.t0) / anim.duration) : 1;
    anim.mix = mix;
    if (!gpuUploadFrozen()) {
      paintStrip(inRef.current, glowInRef.current, stripX, "x", xM, anim.fromX, anim.toX, anim.signX, mix, pickedCol);
      paintStrip(outRef.current, glowOutRef.current, stripY, "y", yM, anim.fromY, anim.toY, anim.signY, mix, pickedRow);
    }
    publishAfterDraw(meshRef.current, sampleRow, sampleCol, wM, xM, yM, cM, mix);
    gl.domElement.dataset.gcFrameId = frameId != null ? String(frameId) : "";
  });

  useLayoutEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    mesh.count = tiles.length;
    const rewrite = layoutRef.current !== layoutKey;
    layoutRef.current = layoutKey;
    const cw = extent.width / gridCols;
    const ch = extent.height / rows;
    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const rr = (t.r0 + t.r1) / 2;
      const cc = (t.c0 + t.c1) / 2;
      const masked = attention && t.c0 >= liveCols;
      const lh = (t.r1 - t.r0) * ch * 0.9;
      const lw = (t.c1 - t.c0) * cw * 0.9;
      const y = center[1] + (0.5 - rr / rows) * extent.height;
      const x = center[0] + (cc / gridCols - 0.5) * extent.width;
      const hot =
        pickedRow != null &&
        pickedCol != null &&
        pickedRow >= t.r0 &&
        pickedRow < t.r1 &&
        pickedCol >= t.c0 &&
        pickedCol < t.c1;
      if (rewrite || mesh.userData.gcLayout !== layoutKey) {
        _p.set(x, y, center[2]);
        _s.set(lw, lh, hot ? 0.09 : 0.05);
        _mat.compose(_p, _q, _s);
        mesh.setMatrixAt(i, _mat);
      }
      if (!gpuUploadFrozen()) {
        _c.setHex(matrixHex(masked ? NaN : t.mean, scale));
        mesh.setColorAt(i, _c);
      }
    }
    mesh.userData.gcLayout = layoutKey;
    mesh.userData.gcFrameId = frameId;
    mesh.userData.gcValues = display;
    if (rewrite) mesh.instanceMatrix.needsUpdate = true;
    if (!gpuUploadFrozen() && mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [tiles, center, extent, gridCols, rows, scale, pickedRow, pickedCol, layoutKey, attention, liveCols, matrixSource, mode, overlay, display, frameId]);

  useLayoutEffect(() => {
    const anim = animRef.current;
    const interpolate = shouldInterpolate(clock, clock.k);
    const duration = interpolate ? transitionMs(clock.rate) : 0;
    for (let i = 0; i < stripX.length && i < anim.toX.length; i++) {
      const v = stripX[i];
      const inten = Number.isFinite(v) ? scaleIntensity(v, xM) : 0;
      anim.fromX[i] = interpolate ? mixIntensity(anim.fromX[i], anim.toX[i], anim.mix) : inten;
      anim.toX[i] = inten;
      anim.signX[i] = !Number.isFinite(v) || v === 0 ? 0 : v > 0 ? 1 : -1;
    }
    for (let i = 0; i < stripY.length && i < anim.toY.length; i++) {
      const v = stripY[i];
      const inten = Number.isFinite(v) ? scaleIntensity(v, yM) : 0;
      anim.fromY[i] = interpolate ? mixIntensity(anim.fromY[i], anim.toY[i], anim.mix) : inten;
      anim.toY[i] = inten;
      anim.signY[i] = !Number.isFinite(v) || v === 0 ? 0 : v > 0 ? 1 : -1;
    }
    anim.t0 = performance.now();
    anim.duration = duration;
    anim.mix = duration > 0 ? 0 : 1;
    noteClock(clock, clock.k);
  }, [stripX, stripY, xM, yM, clock.playback, clock.rate, clock.k, frameId]);

  const onMatrixClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (!onPickCell) return;
    const p = e.object.parent!.worldToLocal(e.point.clone());
    const r = Math.floor((0.5 - (p.y - center[1]) / extent.height) * rows);
    const c = Math.floor((0.5 + (p.x - center[0]) / extent.width) * gridCols);
    if (r >= 0 && c >= 0 && r < rows && c < cols && r * cols + c < Math.max(values.length, rows * cols)) onPickCell(r, c, r * cols + c);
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

  const linkPairs = useMemo(() => {
    const count = matrixLinkCount(linkMode, rows, cols, pickedRow, pickedCol);
    if (linkMode === "selected" || count <= 0 || count > rows * cols) return [] as [number, number][];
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
    return pairs;
  }, [linkMode, rows, cols, pickedRow, pickedCol]);

  const linkGeometry = useMemo(() => {
    if (linkPairs.length === 0) return null;
    const pos = new Float32Array(linkPairs.length * 4 * 3);
    let o = 0;
    const put = (x: number, y: number, z: number) => {
      pos[o++] = x;
      pos[o++] = y;
      pos[o++] = z;
    };
    for (const [r, c] of linkPairs) {
      const y = center[1] + (0.5 - (r + 0.5) / rows) * extent.height;
      const xIn = center[0] + ((c + 0.5) / gridCols - 0.5) * extent.width;
      const z = center[2] + 0.06;
      put(xIn, inputY, z);
      put(xIn, y, z);
      put(xIn, y, z);
      put(outputX, y, z);
    }
    const geo = new BufferGeometry();
    geo.setAttribute("position", new Float32BufferAttribute(pos, 3));
    return geo;
  }, [linkPairs, center, extent, rows, gridCols]);

  const linkColors = useMemo(() => {
    if (linkPairs.length === 0) return null;
    const col = new Float32Array(linkPairs.length * 4 * 3);
    let o = 0;
    for (const [r, c] of linkPairs) {
      const x = mixSide(inputValues, inputB, overlay === "temporal" ? (mode === "B" ? "B" : "A") : mode === "diff" ? "A" : mode, c);
      const w = values[r * cols + c];
      let contrib = x != null && Number.isFinite(w) ? linearTerm(x, w) : 0;
      if (overlay === "temporal") {
        const px = parentInput && c < parentInput.length ? parentInput[c] : null;
        contrib = temporalAvailable && x != null && px != null && Number.isFinite(w) ? linearTerm(x, w) - linearTerm(px, w) : 0;
      } else if (mode === "diff") {
        const xb = inputB && c < inputB.length ? inputB[c] : null;
        contrib = x != null && xb != null && Number.isFinite(w) ? linearTerm(xb, w) - linearTerm(x, w) : 0;
      }
      const rgb = signedRgb(contrib, scaleIntensity(contrib, cM));
      for (let k = 0; k < 4; k++) {
        col[o++] = rgb[0];
        col[o++] = rgb[1];
        col[o++] = rgb[2];
      }
    }
    return col;
  }, [linkPairs, inputValues, inputB, parentInput, values, cols, mode, overlay, temporalAvailable, cM]);

  useLayoutEffect(() => {
    if (!linkGeometry || !linkColors || gpuUploadFrozen()) return;
    linkGeometry.setAttribute("color", new Float32BufferAttribute(linkColors, 3));
  }, [linkGeometry, linkColors]);

  const link = useMemo(() => {
    if (pickedRow == null || pickedCol == null) return null;
    const y = center[1] + (0.5 - (pickedRow + 0.5) / rows) * extent.height;
    const xIn = center[0] + ((pickedCol + 0.5) / gridCols - 0.5) * extent.width;
    const z = center[2] + 0.06;
    return [
      [xIn, inputY, z],
      [xIn, y, z],
      [outputX, y, z],
    ] as [number, number, number][];
  }, [pickedRow, pickedCol, center, rows, gridCols, extent]);

  const selectedC = useMemo(() => {
    if (pickedRow == null || pickedCol == null) return null;
    const x = mixSide(inputValues, inputB, overlay === "temporal" ? (mode === "B" ? "B" : "A") : mode === "diff" ? "A" : mode, pickedCol);
    const w = values[pickedRow * cols + pickedCol];
    if (x == null || !Number.isFinite(w)) return null;
    if (overlay === "temporal") {
      const px = parentInput && pickedCol < parentInput.length ? parentInput[pickedCol] : null;
      if (!temporalAvailable || px == null) return null;
      return linearTerm(x, w) - linearTerm(px, w);
    }
    if (mode === "diff") {
      const xb = inputB && pickedCol < inputB.length ? inputB[pickedCol] : null;
      if (xb == null) return null;
      return linearTerm(xb, w) - linearTerm(x, w);
    }
    return linearTerm(x, w);
  }, [pickedRow, pickedCol, inputValues, inputB, parentInput, values, cols, mode, overlay, temporalAvailable]);

  function paintStrip(
    mesh: InstancedMesh | null,
    glow: InstancedMesh | null,
    data: Float32Array,
    along: "x" | "y",
    span: number,
    from: Float32Array,
    to: Float32Array,
    signs: Int8Array,
    mix: number,
    hotIndex: number | null,
  ) {
    if (!mesh) return;
    const n = Math.min(data.length, along === "x" ? cols : rows);
    mesh.count = n;
    if (glow) glow.count = n;
    const outline = along === "x" ? outlineX.current : outlineY.current;
    const parent = along === "x" ? parentInput : parentOutput;
    if (outline) outline.count = 0;
    const step = along === "x" ? extent.width / gridCols : extent.height / rows;
    const rewrite = layoutRef.current === layoutKey;
    for (let i = 0; i < n; i++) {
      const y = along === "y" ? center[1] + (0.5 - (i + 0.5) / rows) * extent.height : inputY;
      const x = along === "x" ? center[0] + ((i + 0.5) / gridCols - 0.5) * extent.width : outputX;
      const hot = hotIndex === i;
      const masked = attention && along === "x" && i >= liveCols;
      if (rewrite) {
        _p.set(x, y, center[2]);
        const sy = along === "y" ? step * (hot ? 1.35 : 0.82) : hot ? 0.28 : 0.12;
        const sx = along === "x" ? step * (hot ? 1.35 : 0.82) : hot ? 0.28 : 0.12;
        _s.set(sx, sy, hot ? 0.16 : 0.07);
        _mat.compose(_p, _q, _s);
        mesh.setMatrixAt(i, _mat);
        if (outline && parent && !masked && Number.isFinite(data[i] - parent[i])) {
          const delta = data[i] - parent[i];
          _s.multiplyScalar(1.22);
          outline.setMatrixAt(outline.count, _mat.compose(_p, _q, _s));
          outline.setColorAt(outline.count++, _c.set(delta < 0 ? "#fbbf24" : "#2dd4bf"));
        }
        if (glow) {
          _s.set(sx * 1.4, sy * 1.4, hot ? 0.22 : 0.12);
          _mat.compose(_p, _q, _s);
          glow.setMatrixAt(i, _mat);
        }
      }
      const inten = mixIntensity(from[i] ?? 0, to[i] ?? 0, mix);
      const signed = (signs[i] ?? 0) * (Math.abs(data[i]) || 0);
      if (masked || !Number.isFinite(data[i])) _c.setRGB(0.28, 0.3, 0.34);
      else paintSigned(signed === 0 ? data[i] : signed, span, inten, hot);
      mesh.setColorAt(i, _c);
      if (glow) {
        glow.setColorAt(i, _c.clone().multiplyScalar(0.45 + 0.55 * inten));
      }
    }
    if (rewrite) {
      mesh.instanceMatrix.needsUpdate = true;
      if (glow) glow.instanceMatrix.needsUpdate = true;
    }
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    if (glow?.instanceColor) glow.instanceColor.needsUpdate = true;
    mesh.userData.gcFrameId = frameId;
    if (outline) {
      outline.instanceMatrix.needsUpdate = true;
      if (outline.instanceColor) outline.instanceColor.needsUpdate = true;
    }
    mesh.userData.gcStrip = Float32Array.from(data);
  }

  function publishAfterDraw(
    mesh: InstancedMesh | null,
    sampleRow: number,
    sampleCol: number,
    Mw: number,
    Mx: number,
    My: number,
    Mc: number,
    mix: number,
  ) {
    const readColor = (m: InstancedMesh | null, i: number) => {
      if (!m?.instanceColor || i < 0 || i >= m.count) return null;
      const arr = m.instanceColor.array as Float32Array;
      return [arr[i * 3], arr[i * 3 + 1], arr[i * 3 + 2]] as const;
    };
    const uploadedX = inRef.current?.userData.gcStrip as Float32Array | undefined;
    const uploadedY = outRef.current?.userData.gcStrip as Float32Array | undefined;
    if (!uploadedX || !uploadedY) return;
    const uploadedFrame = (mesh?.userData.gcFrameId as number | null | undefined) ?? frameId;
    const wVal = display[sampleRow * cols + sampleCol] ?? null;
    const xVal = Number.isFinite(uploadedX[sampleCol]) ? uploadedX[sampleCol] : null;
    const yVal = Number.isFinite(uploadedY[sampleRow]) ? uploadedY[sampleRow] : null;
    publishLod34Probe({
      frameId: uploadedFrame,
      lod: 3,
      weight: wVal,
      x: xVal,
      y: yVal,
      c: selectedC,
      prefix: null,
      result: yVal,
      weightIntensity: wVal == null ? null : matrixIntensity(wVal, scale),
      xIntensity: xVal == null ? null : scaleIntensity(xVal, Mx),
      yIntensity: yVal == null ? null : scaleIntensity(yVal, My),
      cIntensity: selectedC == null ? null : scaleIntensity(selectedC, Mc),
      weightSign: wVal == null ? null : Math.sign(wVal),
      xSign: xVal == null ? null : Math.sign(xVal),
      ySign: yVal == null ? null : Math.sign(yVal),
      cSign: selectedC == null ? null : Math.sign(selectedC),
      instance: sampleRow * cols + sampleCol,
      scaleM: Mw,
      mix,
    });
    if (mesh) {
      mesh.userData.gcGpuColor = readColor(mesh, 0);
      mesh.userData.gcUploaded = !gpuUploadFrozen();
    }
  }

  return (
    <group>
      <mesh
        name="nav-pick-surface"
        position={center}
        onClick={onMatrixClick}
        userData={{
          gcNav: {
            kind: "matrix",
            count: values.length,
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
        <planeGeometry args={[extent.width, extent.height]} />
        <meshBasicMaterial side={DoubleSide} colorWrite={false} depthWrite={false} />
      </mesh>
      <instancedMesh ref={meshRef} args={[undefined, undefined, CAP]} raycast={() => {}} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      {selectionOutline && (
        <group name="matrix-selection-outline">
          <Line points={selectionOutline} color="#101827" lineWidth={5} depthTest={false} renderOrder={9} raycast={() => {}} />
          <Line points={selectionOutline} color="#ffffff" lineWidth={2.5} depthTest={false} renderOrder={10} raycast={() => {}} />
        </group>
      )}
      {showOperands && overlay === "temporal" && temporalAvailable && [outlineX, outlineY].map((ref, i) => (
        <instancedMesh key={i} ref={ref} args={[undefined, undefined, 512]} raycast={() => {}} frustumCulled={false} renderOrder={7}>
          <boxGeometry args={[1, 1, 1]} />
          <meshBasicMaterial side={BackSide} toneMapped={false} fog={false} />
        </instancedMesh>
      ))}
      <instancedMesh visible={showOperands} ref={glowInRef} args={[undefined, undefined, 512]} frustumCulled={false} renderOrder={5}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} transparent opacity={0.35} />
      </instancedMesh>
      <instancedMesh visible={showOperands} ref={glowOutRef} args={[undefined, undefined, 512]} frustumCulled={false} renderOrder={5}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} transparent opacity={0.35} />
      </instancedMesh>
      <instancedMesh visible={showOperands} ref={inRef} args={[undefined, undefined, 512]} onClick={showOperands ? onInClick : undefined} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh visible={showOperands} ref={outRef} args={[undefined, undefined, 512]} onClick={showOperands ? onOutClick : undefined} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      {showOperands && linkGeometry ? (
        <lineSegments geometry={linkGeometry} frustumCulled={false} renderOrder={7}>
          <lineBasicMaterial vertexColors transparent opacity={0.9} />
        </lineSegments>
      ) : null}
      {showOperands && linkMode === "selected" && link ? (
        <Line
          points={link}
          color={selectedC != null && selectedC < 0 ? "#fbbf24" : "#2dd4bf"}
          lineWidth={2}
          transparent
          opacity={0.95}
        />
      ) : null}
      {showOperands && <Text position={[center[0], inputY - 0.22, center[2]]} fontSize={0.15} color="#e8eef6" anchorX="center">
        {`Input [${cols}]`}
      </Text>}
      <Text position={[center[0], center[1] + extent.height / 2 + 0.22, center[2]]} fontSize={0.17} color="#f8fafc" anchorX="center">
        {matrixSource === "weight" ? `Weights ${rows}×${cols}` : `Tensor ${rows}×${liveCols}`}
      </Text>
      {showOperands && <Text
        position={[outputX, inputY - 0.22, center[2]]}
        fontSize={0.15}
        color="#e8eef6"
        anchorX="left"
      >
        {`Output [${rows}]`}
      </Text>}
      {overlay === "temporal" && !temporalAvailable ? (
        <Text position={[center[0], inputY - 0.42, center[2]]} fontSize={0.13} color="#fbbf24" anchorX="center">
          Δt N/A
        </Text>
      ) : null}
    </group>
  );
}

function LINEAR_Y_CAP() {
  return 512;
}
