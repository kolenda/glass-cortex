import { probTrace } from "../inspection/operationTraceOps";
import { Line, Text } from "@react-three/drei";
import { FiberInstancedRenderer } from "./FiberInstancedRenderer";
import { contributionRibbons } from "./contributionRibbons";
import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import type { ThreeEvent } from "@react-three/fiber";
import { Color, InstancedMesh, Matrix4, Quaternion, Vector3 } from "three";
import type { OperationTrace } from "../inspection/operationTrace";
import { detailCenterY, MATRIX_LONG } from "./detailLayout";
import { detailViewProbe } from "./detailProbe";
import { scaleIntensity, signedRgb } from "../inspection/scaleMap";
import { scaleM } from "../inspection/scaleProfile";
import { activationSlice, readScalar } from "../inspection/tensorResolver";
import { linearTerm } from "../inspection/fp32";
import {
  gpuUploadFrozen,
  LINEAR_TERM_CAPACITY,
  mixIntensity,
  noteClock,
  publishLod34Probe,
  shouldInterpolate,
  transitionMs,
  type LiveGpuClock,
} from "./liveGpu";

type Props = {
  anchor: [number, number, number];
  trace: OperationTrace;
  traceB?: OperationTrace | null;
  termIndex?: number;
  termDeltas?: (number | "N/A")[] | null;
  fiberValues?: ArrayLike<number> | null;
  onPickTerm?: (i: number) => void;
  dataSide?: "A" | "B" | "diff";
  frameId?: number | null;
  clock?: LiveGpuClock;
  overlay?: "none" | "temporal";
  temporalAvailable?: boolean;
  head?: number;
  probability?: boolean;
  parentTrace?: OperationTrace | null;
  parentSnap?: import("../inspection/types").PositionSnapshot | null;
  layer?: number;
  inputStage?: number;
  outputStage?: number;
  outputIndex?: number;
};

const _mat = new Matrix4();
const _q = new Quaternion();
const _s = new Vector3();
const _p = new Vector3();
const _c = new Color();
const CAP = LINEAR_TERM_CAPACITY;

function paintSigned(value: number, intensity: number, hot: boolean): Color {
  const rgb = signedRgb(value, intensity);
  _c.setRGB(rgb[0], rgb[1], rgb[2]);
  if (hot) _c.lerp(new Color("#ffffff"), 0.35);
  return _c;
}

function termsOf(trace: OperationTrace | null | undefined): number[] {
  if (!trace) return [];
  if (trace.terms?.length) return trace.terms;
  return trace.operands.map((o) => o.value);
}

export function OperationField({
  anchor,
  trace,
  traceB = null,
  termIndex,
  termDeltas,
  fiberValues,
  onPickTerm,
  dataSide = "A",
  frameId = null,
  clock = { playback: "paused", rate: 2, k: null },
  overlay = "none",
  temporalAvailable = false,
  head,
  probability = false,
  parentTrace = null,
  parentSnap = null,
  layer = 2,
  inputStage = 9,
  outputStage = 10,
  outputIndex = 28,
}: Props) {
  const { gl } = useThree();
  const xRef = useRef<InstancedMesh>(null);
  const wRef = useRef<InstancedMesh>(null);
  const cRef = useRef<InstancedMesh>(null);
  const sRef = useRef<InstancedMesh>(null);
  const glowRef = useRef<InstancedMesh>(null);
  const { camera, size } = useThree();
  const activeTrace = dataSide === "B" && traceB ? traceB : trace;
  const termsA = termsOf(trace);
  const termsB = termsOf(traceB);
  const terms = dataSide === "B" ? (termsB.length ? termsB : termsA) : termsA;
  const n = Math.min(CAP, Math.max(terms.length, activeTrace.operands.length, 1));
  const [hover, setHover] = useState<number | null>(null);
  const active = termIndex ?? hover;
  const xs = activeTrace.series?.x ?? trace.series?.x;
  const ws = trace.series?.w ?? activeTrace.series?.w;
  const linear = !!xs && !!ws && xs.length > 0 && ws.length > 0;
  const prefixes = activeTrace.prefixes ?? trace.prefixes ?? [];
  const height = Math.min(MATRIX_LONG, Math.max(2.6, Math.min(Math.max(n, 8), CAP) * 0.072));
  const y0 = detailCenterY(anchor[1], height);
  const layoutKey = `${linear ? "lin" : "op"}:${n}:${anchor.join(",")}`;
  const layoutRef = useRef("");
  const animRef = useRef({
    t0: 0,
    duration: 0,
    mix: 1,
    fromC: new Float32Array(CAP),
    toC: new Float32Array(CAP),
    fromX: new Float32Array(CAP),
    toX: new Float32Array(CAP),
    fromS: new Float32Array(CAP),
    toS: new Float32Array(CAP),
    signC: new Int8Array(CAP),
    signX: new Int8Array(CAP),
    signS: new Int8Array(CAP),
  });

  const xM = scaleM("stageRms", 9).M;
  const wM = scaleM("weight").M;
  const cM = scaleM("contrib").M;
  const sM = scaleM("prefix").M;

  const parentSeries = useMemo(() => {
    if (parentTrace?.series?.x && parentTrace.terms) return parentTrace;
    if (!parentSnap) return parentTrace;
    if (!ws) {
      const t = activeTrace.resultRef.t;
      const attention = outputStage === 7 || outputStage === 8;
      if (attention && (t == null || t > parentSnap.position)) return null;
      const index = attention ? (head ?? 0) * (parentSnap.position + 1) + t! : outputIndex;
      const y = probability ? probTrace(parentSnap, index).resultValue : readScalar(parentSnap, layer, outputStage, index);
      return y == null ? null : { captured: y, resultValue: y };
    }
    const x = activationSlice(parentSnap, layer, inputStage);
    if (!x) return parentTrace;
    const termsP: number[] = [];
    const prefixesP: number[] = [0];
    let sum = 0;
    const nP = Math.min(x.length, ws.length);
    const xCopy = new Float32Array(nP);
    for (let i = 0; i < nP; i++) {
      xCopy[i] = x[i];
      const prod = linearTerm(x[i], ws[i] ?? 0);
      termsP.push(prod);
      sum = Math.fround(sum + prod);
      prefixesP.push(sum);
    }
    const y = readScalar(parentSnap, layer, outputStage, outputIndex);
    return {
      ...(parentTrace ?? activeTrace),
      series: { x: xCopy, w: ws },
      terms: termsP,
      prefixes: prefixesP,
      resultValue: y ?? sum,
      captured: y ?? undefined,
    } as OperationTrace;
  }, [head, probability, parentTrace, parentSnap, ws, layer, inputStage, outputStage, outputIndex, activeTrace]);

  const displayTerms = useMemo(() => {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (dataSide === "diff") {
        const a = termsA[i];
        const b = termsB[i];
        out[i] = a == null || b == null ? Number.NaN : b - a;
      } else if (termDeltas && termDeltas[i] !== "N/A") {
        out[i] = termDeltas[i] as number;
      } else {
        out[i] = terms[i] ?? Number.NaN;
      }
    }
    return out;
  }, [n, dataSide, terms, termsA, termsB, termDeltas]);

  const displayX = useMemo(() => {
    const src = dataSide === "B" && traceB?.series?.x ? traceB.series.x : xs;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (dataSide === "diff" && trace.series?.x && traceB?.series?.x) {
        out[i] = (traceB.series.x[i] ?? 0) - (trace.series.x[i] ?? 0);
      } else {
        out[i] = src?.[i] ?? Number.NaN;
      }
    }
    return out;
  }, [n, dataSide, trace, traceB, xs]);

  const displayW = useMemo(() => {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = ws?.[i] ?? Number.NaN;
    return out;
  }, [n, ws]);

  const displayS = useMemo(() => {
    const out = new Float32Array(n);
    const src = dataSide === "B" && traceB?.prefixes ? traceB.prefixes : prefixes;
    for (let i = 0; i < n; i++) {
      const cur = src[i + 1] ?? src[src.length - 1] ?? Number.NaN;
      if (dataSide === "diff" && trace.prefixes && traceB?.prefixes) {
        const a = trace.prefixes[i + 1];
        const b = traceB.prefixes[i + 1];
        out[i] = a == null || b == null ? Number.NaN : b - a;
      } else {
        out[i] = cur;
      }
    }
    return out;
  }, [n, prefixes, dataSide, trace, traceB]);

  const currentY = (() => {
    if (dataSide === "diff" && traceB) {
      const a = trace.captured ?? trace.resultValue;
      const b = traceB.captured ?? traceB.resultValue;
      return Number.isFinite(a) && Number.isFinite(b) ? b - a : Number.NaN;
    }
    return activeTrace.captured ?? activeTrace.resultValue;
  })();
  const temporalDelta = (() => {
    if (overlay !== "temporal") return null;
    const captured = activeTrace.captured ?? activeTrace.resultValue;
    const prev = parentSeries?.captured ?? parentSeries?.resultValue;
    if (!temporalAvailable || prev == null || !Number.isFinite(captured) || !Number.isFinite(prev)) return Number.NaN;
    return captured - prev;
  })();
  const result = currentY;

  useFrame(() => {
    const top = new Vector3(anchor[0], y0 + height / 2, anchor[2]).project(camera);
    const bot = new Vector3(anchor[0], y0 - height / 2, anchor[2]).project(camera);
    detailViewProbe.mode = "operation";
    detailViewProbe.rows = n;
    detailViewProbe.cols = linear ? 4 : 1;
    detailViewProbe.opBars = n;
    detailViewProbe.tiles = ribbons?.fibers.length ?? 0;
    detailViewProbe.opSpanPx = Math.abs(top.y - bot.y) * size.height * 0.5;
    detailViewProbe.spanPx = detailViewProbe.opSpanPx;
    detailViewProbe.cellPx = n > 0 ? detailViewProbe.opSpanPx / n : 0;

    const anim = animRef.current;
    const mix = anim.duration > 0 ? Math.min(1, (performance.now() - anim.t0) / anim.duration) : 1;
    anim.mix = mix;
    if (!gpuUploadFrozen()) {
      if (linear) {
        paint(xRef.current, displayX, anchor[0] - 1.35, xM, anim.fromX, anim.toX, anim.signX, mix, false);
        paint(wRef.current, displayW, anchor[0] - 0.45, wM, null, null, null, 1, true);
        paint(cRef.current, displayTerms, anchor[0] + 0.45, cM, anim.fromC, anim.toC, anim.signC, mix, false);
        paint(sRef.current, displayS, anchor[0] + 1.35, sM, anim.fromS, anim.toS, anim.signS, mix, false);
      } else {
        paint(cRef.current, displayTerms, anchor[0], cM, anim.fromC, anim.toC, anim.signC, mix, false);
        if (xRef.current) xRef.current.count = 0;
        if (wRef.current) wRef.current.count = 0;
        if (sRef.current) sRef.current.count = 0;
      }
      layoutRef.current = layoutKey;
    }
    const ti = active ?? 3;
    const uploadedX = xRef.current?.userData.gcValues as Float32Array | undefined;
    const uploadedW = wRef.current?.userData.gcValues as Float32Array | undefined;
    const uploadedC = cRef.current?.userData.gcValues as Float32Array | undefined;
    const uploadedS = sRef.current?.userData.gcValues as Float32Array | undefined;
    const uploadedFrame = (cRef.current?.userData.gcFrameId as number | null | undefined) ?? null;
    if (!uploadedX || !uploadedW || !uploadedC || !uploadedS) return;
    publishLod34Probe({
      frameId: uploadedFrame,
      lod: 4,
      weight: Number.isFinite(uploadedW[ti]) ? uploadedW[ti] : uploadedW[0] ?? null,
      x: Number.isFinite(uploadedX[ti]) ? uploadedX[ti] : null,
      y: Number.isFinite(result) ? result : null,
      c: Number.isFinite(uploadedC[ti]) ? uploadedC[ti] : null,
      prefix: Number.isFinite(uploadedS[ti]) ? uploadedS[ti] : null,
      result: Number.isFinite(result) ? result : null,
      weightIntensity: Number.isFinite(displayW[ti]) ? scaleIntensity(displayW[ti], wM) : null,
      xIntensity: Number.isFinite(displayX[ti]) ? scaleIntensity(displayX[ti], xM) : null,
      yIntensity: Number.isFinite(result) ? scaleIntensity(result, sM) : null,
      cIntensity: Number.isFinite(displayTerms[ti]) ? scaleIntensity(displayTerms[ti], cM) : null,
      weightSign: Number.isFinite(displayW[ti]) ? Math.sign(displayW[ti]) : null,
      xSign: Number.isFinite(displayX[ti]) ? Math.sign(displayX[ti]) : null,
      ySign: Number.isFinite(result) ? Math.sign(result) : null,
      cSign: Number.isFinite(displayTerms[ti]) ? Math.sign(displayTerms[ti]) : null,
      instance: ti,
      scaleM: cM,
      mix,
    });
    if (Number.isFinite(result)) {
      gl.domElement.dataset.gcOutputLabel = result.toFixed(3);
    } else {
      delete gl.domElement.dataset.gcOutputLabel;
    }
    if (overlay === "temporal" && temporalDelta != null && Number.isFinite(temporalDelta)) {
      gl.domElement.dataset.gcTemporalLabel = temporalDelta.toFixed(3);
    } else {
      delete gl.domElement.dataset.gcTemporalLabel;
    }
    gl.domElement.dataset.gcFrameId = frameId != null ? String(frameId) : "";
  });

  useLayoutEffect(() => {
    const anim = animRef.current;
    const interpolate = shouldInterpolate(clock, clock.k);
    const duration = interpolate ? transitionMs(clock.rate) : 0;
    const fill = (data: Float32Array, from: Float32Array, to: Float32Array, signs: Int8Array, M: number) => {
      for (let i = 0; i < n; i++) {
        const v = data[i];
        const inten = Number.isFinite(v) ? scaleIntensity(v, M) : 0;
        from[i] = interpolate ? mixIntensity(from[i], to[i], anim.mix) : inten;
        to[i] = inten;
        signs[i] = !Number.isFinite(v) || v === 0 ? 0 : v > 0 ? 1 : -1;
      }
    };
    fill(displayX, anim.fromX, anim.toX, anim.signX, xM);
    fill(displayTerms, anim.fromC, anim.toC, anim.signC, cM);
    fill(displayS, anim.fromS, anim.toS, anim.signS, sM);
    anim.t0 = performance.now();
    anim.duration = duration;
    anim.mix = duration > 0 ? 0 : 1;
    noteClock(clock, clock.k);
  }, [displayX, displayTerms, displayS, n, clock.playback, clock.rate, clock.k, frameId, xM, cM, sM]);

  function paint(
    mesh: InstancedMesh | null,
    data: Float32Array,
    x: number,
    M: number,
    from: Float32Array | null,
    to: Float32Array | null,
    _signs: Int8Array | null,
    mix: number,
    weights: boolean,
  ) {
    if (!mesh) return;
    mesh.count = n;
    const step = height / Math.max(1, n);
    const rewrite = layoutRef.current !== layoutKey;
    for (let i = 0; i < n; i++) {
      const raw = data[i];
      const y = y0 + height / 2 - (i + 0.5) * step;
      const hot = active === i;
      if (rewrite) {
        _p.set(x, y, anchor[2]);
        _s.set(hot ? 0.16 : 0.11, step * 0.78, hot ? 0.16 : 0.1);
        _mat.compose(_p, _q, _s);
        mesh.setMatrixAt(i, _mat);
      }
      const inten = weights || !from || !to ? (Number.isFinite(raw) ? scaleIntensity(raw, M) : 0) : mixIntensity(from[i], to[i], mix);
      if (!Number.isFinite(raw)) _c.setRGB(0.28, 0.3, 0.34);
      else paintSigned(raw, inten, hot);
      mesh.setColorAt(i, _c);
    }
    if (rewrite) mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.userData.gcFrameId = frameId;
    mesh.userData.gcValues = Float32Array.from(data);
    mesh.userData.gcUploaded = true;
    if (mesh.userData.gcNav?.id === "term/x") gl.domElement.dataset.gcGpuX = String(data[3] ?? data[0] ?? "");
    if (mesh.userData.gcNav?.id === "term/c") gl.domElement.dataset.gcGpuC = String(data[3] ?? data[0] ?? "");
  }

  const onClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (e.instanceId == null) return;
    onPickTerm?.(e.instanceId);
  };
  const onMove = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    if (e.instanceId != null) setHover(e.instanceId);
  };
  const ribbons = useMemo(() => {
    if (!linear || n < 1) return null;
    const step = height / n;
    const ys = Array.from({ length: n }, (_, i) => y0 + height / 2 - (i + 0.5) * step);
    const values = fiberValues ?? displayTerms;
    return contributionRibbons({
      xInput: anchor[0] - 1.35,
      xWeight: anchor[0] - 0.45,
      xProduct: anchor[0] + 0.45,
      ys,
      z: anchor[2],
      values,
      selected: active,
      M: cM,
    });
  }, [linear, n, height, y0, anchor, fiberValues, displayTerms, active, cM]);
  const path = useMemo(() => {
    if (active == null || n < 1) return null;
    const step = height / n;
    const y = y0 + height / 2 - (active + 0.5) * step;
    const xsPath = linear
      ? [anchor[0] - 1.35, anchor[0] - 0.45, anchor[0] + 0.45, anchor[0] + 1.35, anchor[0] + 2.15]
      : [anchor[0], anchor[0] + 1.15];
    return xsPath.map((x) => [x, y, anchor[2]] as [number, number, number]);
  }, [active, n, height, y0, anchor, linear]);
  const resultColor = Number.isFinite(result) && result < 0 ? "#fbbf24" : "#2dd4bf";
  const temporalOutline = temporalDelta != null && Number.isFinite(temporalDelta) && temporalDelta < 0 ? "#fbbf24" : "#2dd4bf";
  useLayoutEffect(() => {
    if (xRef.current) xRef.current.userData.gcNav = { kind: "term", id: "term/x" };
    if (wRef.current) wRef.current.userData.gcNav = { kind: "term", id: "term/w" };
    if (cRef.current) cRef.current.userData.gcNav = { kind: "term", id: "term/c" };
    if (sRef.current) sRef.current.userData.gcNav = { kind: "term", id: "term/s" };
  });
  useLayoutEffect(() => {
    const canvas = gl.domElement;
    if (Number.isFinite(result)) canvas.dataset.gcOutputLabel = result.toFixed(3);
    else delete canvas.dataset.gcOutputLabel;
    if (overlay === "temporal" && temporalDelta != null && Number.isFinite(temporalDelta)) canvas.dataset.gcTemporalLabel = temporalDelta.toFixed(3);
    else delete canvas.dataset.gcTemporalLabel;
    canvas.dataset.gcFrameId = frameId != null ? String(frameId) : "";
    return () => {
      delete canvas.dataset.gcOutputLabel;
      delete canvas.dataset.gcTemporalLabel;
    };
  }, [gl, result, temporalDelta, overlay, frameId]);

  const operandLabels = !linear
    ? activeTrace.operands.slice(0, 6).map((op) => `${op.label}=${Number.isFinite(op.value) ? op.value.toPrecision(5) : "N/A"}`)
    : [];

  return (
    <group>
      <instancedMesh ref={xRef} args={[undefined, undefined, CAP]} onClick={onClick} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh ref={wRef} args={[undefined, undefined, CAP]} onClick={onClick} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh
        ref={cRef}
        args={[undefined, undefined, CAP]}
        onClick={onClick}
        onPointerMove={onMove}
        onPointerOut={() => setHover(null)}
        frustumCulled={false}
        renderOrder={6}
      >
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh ref={sRef} args={[undefined, undefined, CAP]} onClick={onClick} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh ref={glowRef} args={[undefined, undefined, CAP]} frustumCulled={false} renderOrder={5} visible={false}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} transparent opacity={0.3} />
      </instancedMesh>
      <mesh userData={{ gcNav: { kind: "result", id: "result" } }} position={[anchor[0] + (linear ? 2.15 : 1.15), y0, anchor[2]]} renderOrder={7} frustumCulled={false}>
        <sphereGeometry args={[0.22, 18, 18]} />
        <meshBasicMaterial color={resultColor} toneMapped={false} fog={false} />
      </mesh>
      {overlay === "temporal" && temporalDelta != null && Number.isFinite(temporalDelta) ? (
        <mesh position={[anchor[0] + (linear ? 2.15 : 1.15), y0, anchor[2]]} renderOrder={8} frustumCulled={false}>
          <sphereGeometry args={[0.28, 18, 18]} />
          <meshBasicMaterial color={temporalOutline} toneMapped={false} fog={false} wireframe />
        </mesh>
      ) : null}
      {ribbons && ribbons.fibers.length > 0 ? (
        <FiberInstancedRenderer fibers={ribbons.fibers} animate={false} segmentCount={4} capacity={CAP * 2} palette="residual" preMapped />
      ) : null}
      {linear ? (
        <Line
          points={
            active != null
              ? [
                  [anchor[0] + 1.35, y0 + height / 2 - (active + 0.5) * (height / n), anchor[2]],
                  [anchor[0] + 1.35, y0, anchor[2]],
                  [anchor[0] + 2.15, y0, anchor[2]],
                ]
              : [
                  [anchor[0] + 1.35, y0, anchor[2]],
                  [anchor[0] + 2.15, y0, anchor[2]],
                ]
          }
          color="#f8fafc"
          lineWidth={2.5}
        />
      ) : null}
      {path ? <Line points={path} color="#ffffff" lineWidth={2.5} /> : null}
      {linear ? (
        <>
          <Text position={[anchor[0] - 1.35, y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.14} color="#e8eef6" anchorX="center">Input</Text>
          <Text position={[anchor[0] - 0.9, y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.2} color="#f8fafc" anchorX="center">×</Text>
          <Text position={[anchor[0] - 0.45, y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.14} color="#e8eef6" anchorX="center">Weight</Text>
          <Text position={[anchor[0], y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.18} color="#f8fafc" anchorX="center">=</Text>
          <Text position={[anchor[0] + 0.45, y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.14} color="#e8eef6" anchorX="center">Product</Text>
          <Text position={[anchor[0] + 0.9, y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.18} color="#f8fafc" anchorX="center">Σ</Text>
          <Text position={[anchor[0] + 1.35, y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.13} color="#e8eef6" anchorX="center">Running sum</Text>
          <Text position={[anchor[0] + 1.75, y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.18} color="#f8fafc" anchorX="center">→</Text>
          <Text position={[anchor[0] + 2.15, y0 + height / 2 + 0.32, anchor[2]]} fontSize={0.14} color="#e8eef6" anchorX="center">Output</Text>
        </>
      ) : (
        operandLabels.map((label, i) => (
          <Text key={label} position={[anchor[0], y0 + height / 2 + 0.28 - i * 0.16, anchor[2]]} fontSize={0.11} color="#e8eef6" anchorX="center">
            {label}
          </Text>
        ))
      )}
      {Number.isFinite(result) ? (
        <Text
          position={[anchor[0] + (linear ? 2.15 : 1.15), y0 + 0.38, anchor[2]]}
          fontSize={0.16}
          color="#f8fafc"
          anchorX="center"
          outlineWidth={0.008}
          outlineColor="#020617"
        >
          {result.toFixed(3)}
        </Text>
      ) : null}
      {overlay === "temporal" ? (
        <Text
          position={[anchor[0] + (linear ? 2.15 : 1.15), y0 + 0.58, anchor[2]]}
          fontSize={0.13}
          color="#f8fafc"
          anchorX="center"
          outlineWidth={0.008}
          outlineColor="#020617"
        >
          {temporalDelta != null && Number.isFinite(temporalDelta) ? `Δt ${temporalDelta.toFixed(3)}` : "Δt N/A"}
        </Text>
      ) : null}
    </group>
  );
}
