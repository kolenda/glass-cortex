import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import { FiberInstancedRenderer } from "./FiberInstancedRenderer";
import { syntheticFiberBench } from "../visual/mapping";

export type BenchReport = {
  synthetic: true;
  fiberCount: number;
  warmupFrames: number;
  measureFrames: number;
  avgFps: number;
  medianMs: number;
  p95Ms: number;
  p99Ms: number;
  drawCallsEstimate: number;
  resolution: { w: number; h: number };
  mode: "static" | "orbit";
};

function benchFrameBudget(count: number): { warmup: number; measure: number } {
  if (count >= 100_000) return { warmup: 15, measure: 25 };
  if (count >= 10_000) return { warmup: 45, measure: 90 };
  return { warmup: 90, measure: 180 };
}

function BenchDriver({ count, orbit }: { count: number; orbit: boolean }) {
  const fibers = useMemo(() => syntheticFiberBench(count), [count]);
  const frames = useRef<number[]>([]);
  const phase = useRef<"warmup" | "measure" | "done">("warmup");
  const frameIdx = useRef(0);
  const { gl } = useThree();
  const { warmup, measure } = useMemo(() => benchFrameBudget(count), [count]);

  useFrame((state, delta) => {
    if (orbit) state.camera.position.y += delta * 0.25;
    if (phase.current === "done") return;
    frameIdx.current++;
    if (frameIdx.current <= warmup) return;
    if (phase.current === "warmup") {
      phase.current = "measure";
      frames.current = [];
    }
    frames.current.push(delta * 1000);
    if (frames.current.length >= measure) {
      phase.current = "done";
      const samples = [...frames.current].sort((a, b) => a - b);
      const medianMs = samples[Math.floor(samples.length / 2)] ?? 0;
      const p95Ms = samples[Math.floor(samples.length * 0.95)] ?? 0;
      const p99Ms = samples[Math.floor(samples.length * 0.99)] ?? 0;
      const avgMs = samples.reduce((s, v) => s + v, 0) / Math.max(1, samples.length);
      const report: BenchReport = {
        synthetic: true,
        fiberCount: count,
        warmupFrames: warmup,
        measureFrames: measure,
        avgFps: 1000 / avgMs,
        medianMs,
        p95Ms,
        p99Ms,
        drawCallsEstimate: count > 0 ? 1 : 0,
        resolution: { w: gl.domElement.width, h: gl.domElement.height },
        mode: orbit ? "orbit" : "static",
      };
      (window as unknown as { __gcBenchReport?: BenchReport }).__gcBenchReport = report;
      (window as unknown as { __gcBenchDone?: boolean }).__gcBenchDone = true;
    }
  });

  return <FiberInstancedRenderer fibers={fibers} animate={false} />;
}

export function FiberBenchmarkScene({ count, orbit }: { count: number; orbit: boolean }) {
  useEffect(() => {
    (window as unknown as { __gcBenchDone?: boolean }).__gcBenchDone = false;
    (window as unknown as { __gcBenchReport?: BenchReport }).__gcBenchReport = undefined;
  }, [count, orbit]);
  return (
    <Canvas gl={{ antialias: true, powerPreference: "high-performance" }}>
      <color attach="background" args={["#03070e"]} />
      <BenchDriver count={count} orbit={orbit} />
    </Canvas>
  );
}