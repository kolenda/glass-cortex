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

type Props = {
  anchor: [number, number, number];
  trace: OperationTrace;
  termIndex?: number;
  /** When set, product bars use B−A instead of the active side. */
  termDeltas?: (number | "N/A")[] | null;
  /** Values drawn by the fibers when the side is not A. Delta mode passes cB−cA. */
  fiberValues?: ArrayLike<number> | null;
  onPickTerm?: (i: number) => void;
};

const _mat = new Matrix4();
const _q = new Quaternion();
const _s = new Vector3();
const _p = new Vector3();
const _c = new Color();

function tone(v: number, span: number, hot: boolean): Color {
  const t = Math.max(-1, Math.min(1, v / Math.max(1e-8, span)));
  const mag = Math.min(1, Math.abs(t));
  if (t >= 0) _c.setRGB(0.55 + 0.45 * mag, 0.4 + 0.25 * mag, 0.22);
  else _c.setRGB(0.18, 0.55 + 0.3 * mag, 0.78 + 0.15 * mag);
  if (hot) _c.lerp(new Color("#ffffff"), 0.62);
  return _c;
}

function absSpan(data: ArrayLike<number>): number {
  let m = 1e-6;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (typeof v === "number" && Number.isFinite(v)) m = Math.max(m, Math.abs(v));
  }
  return m;
}

export function OperationField({ anchor, trace, termIndex, termDeltas, fiberValues, onPickTerm }: Props) {
  const { gl } = useThree();
  const xRef = useRef<InstancedMesh>(null);
  const wRef = useRef<InstancedMesh>(null);
  const cRef = useRef<InstancedMesh>(null);
  const sRef = useRef<InstancedMesh>(null);
  const { camera, size } = useThree();
  const terms = trace.terms?.length ? trace.terms : trace.operands.map(o=>o.value);
  const n = terms.length;
  const [hover, setHover] = useState<number | null>(null);
  const active = termIndex ?? hover;
  const xs = trace.series?.x;
  const ws = trace.series?.w;
  const linear = !!xs && !!ws && xs.length === n && ws.length === n && n > 0;
  const prefixes = trace.prefixes ?? [];
  const height = Math.min(MATRIX_LONG, Math.max(2.6, Math.min(n, 172) * 0.072));
  const y0 = detailCenterY(anchor[1], height);
  const columns = linear
    ? [
        { id: "x", x: anchor[0] - 1.35, data: xs!, span: absSpan(xs!) },
        { id: "w", x: anchor[0] - 0.45, data: ws!, span: absSpan(ws!) },
        { id: "c", x: anchor[0] + 0.45, data: terms, span: absSpan(terms) },
        {
          id: "s",
          x: anchor[0] + 1.35,
          data: terms.map((_, i) => prefixes[i + 1] ?? prefixes[prefixes.length - 1] ?? 0),
          span: absSpan(prefixes),
        },
      ]
    : [{ id: "c", x: anchor[0], data: terms, span: absSpan(terms) }];
  const deltaSpan = useMemo(() => {
    if (!termDeltas) return 1;
    const nums = termDeltas.filter((v): v is number => v !== "N/A");
    return absSpan(nums);
  }, [termDeltas]);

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
  });

  useLayoutEffect(() => {
    const paint = (mesh: InstancedMesh | null, data: ArrayLike<number>, x: number, span: number, kind: string) => {
      if (!mesh) return;
      mesh.count = n;
      const step = height / Math.max(1, n);
      for (let i = 0; i < n; i++) {
        const raw = kind === "c" && termDeltas && termDeltas[i] !== "N/A" ? (termDeltas[i] as number) : data[i];
        const y = y0 + height / 2 - (i + 0.5) * step;
        const hot = active === i;
        _p.set(x, y, anchor[2]);
        _s.set(hot ? 0.16 : 0.11, step * 0.78, hot ? 0.16 : 0.1);
        _mat.compose(_p, _q, _s);
        mesh.setMatrixAt(i, _mat);
        tone(typeof raw === "number" ? raw : 0, kind === "c" && termDeltas ? deltaSpan : span, hot);
        mesh.setColorAt(i, _c);
      }
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    };
    if (linear) {
      paint(xRef.current, columns[0].data, columns[0].x, columns[0].span, "x");
      paint(wRef.current, columns[1].data, columns[1].x, columns[1].span, "w");
      paint(cRef.current, columns[2].data, columns[2].x, columns[2].span, "c");
      paint(sRef.current, columns[3].data, columns[3].x, columns[3].span, "s");
    } else {
      paint(cRef.current, terms, anchor[0], absSpan(terms), "c");
      if (xRef.current) xRef.current.count = 0;
      if (wRef.current) wRef.current.count = 0;
      if (sRef.current) sRef.current.count = 0;
    }
  }, [linear, n, height, y0, anchor, active, termDeltas, columns, terms, deltaSpan]);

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
    const values = fiberValues ?? terms;
    return contributionRibbons({
      xInput: anchor[0] - 1.35,
      xWeight: anchor[0] - 0.45,
      xProduct: anchor[0] + 0.45,
      ys,
      z: anchor[2],
      values,
      selected: active,
    });
  }, [linear, n, height, y0, anchor, fiberValues, terms, active]);
  const path = useMemo(() => {
    if (active == null || n < 1) return null;
    const step = height / n;
    const y = y0 + height / 2 - (active + 0.5) * step;
    const xs = linear
      ? [anchor[0] - 1.35, anchor[0] - 0.45, anchor[0] + 0.45, anchor[0] + 1.35, anchor[0] + 2.15]
      : [anchor[0], anchor[0] + 1.15];
    return xs.map((x) => [x, y, anchor[2]] as [number, number, number]);
  }, [active, n, height, y0, anchor, linear]);
  const result = trace.captured ?? trace.resultValue;
  const resultColor = Number.isFinite(result) && result < 0 ? "#22d3ee" : "#fbbf24";
  useLayoutEffect(() => {
    const canvas = gl.domElement;
    if (Number.isFinite(result)) canvas.dataset.gcOutputLabel = result.toFixed(3);
    else delete canvas.dataset.gcOutputLabel;
    return () => {
      delete canvas.dataset.gcOutputLabel;
    };
  }, [gl, result]);

  return (
    <group>
      <instancedMesh userData={{gcNav:{kind:"term",id:"term/x"}}} ref={xRef} args={[undefined, undefined, 512]} onClick={onClick} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh userData={{gcNav:{kind:"term",id:"term/w"}}} ref={wRef} args={[undefined, undefined, 512]} onClick={onClick} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh
        userData={{gcNav:{kind:"term",id:"term/c"}}} ref={cRef}
        args={[undefined, undefined, 512]}
        onClick={onClick}
        onPointerMove={onMove}
        onPointerOut={() => setHover(null)}
        frustumCulled={false}
        renderOrder={6}
      >
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <instancedMesh userData={{gcNav:{kind:"term",id:"term/s"}}} ref={sRef} args={[undefined, undefined, 512]} onClick={onClick} frustumCulled={false} renderOrder={6}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial toneMapped={false} fog={false} />
      </instancedMesh>
      <mesh userData={{gcNav:{kind:"result",id:"result"}}} position={[anchor[0] + (linear ? 2.15 : 1.15), y0, anchor[2]]} renderOrder={7} frustumCulled={false}>
        <sphereGeometry args={[0.22, 18, 18]} />
        <meshBasicMaterial color={resultColor} toneMapped={false} fog={false} />
      </mesh>
      {linear && n > 0 && n <= 172
        ? Array.from({ length: n }, (_, i) => {
            const step = height / n;
            const y = y0 + height / 2 - (i + 0.5) * step;
            const hot = active === i;
            return (
              <Line
                key={`term-path-${i}`}
                points={[
                  [anchor[0] - 1.35, y, anchor[2]],
                  [anchor[0] + 0.45, y, anchor[2]],
                ]}
                color={hot ? "#f8fafc" : "#94a3b8"}
                lineWidth={hot ? 2 : 1}
                transparent
                opacity={hot ? 0.95 : 0.28}
              />
            );
          })
        : null}
      {ribbons && ribbons.fibers.length > 0 ? (
        <FiberInstancedRenderer fibers={ribbons.fibers} animate={false} segmentCount={4} />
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
      ) : null}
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
    </group>
  );
}
