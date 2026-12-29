import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import {
  Color,
  CustomBlending,
  DoubleSide,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Mesh,
  OneFactor,
  OneMinusSrcAlphaFactor,
  PlaneGeometry,
  ShaderMaterial,
  Vector2,
  type ShaderMaterial as ShaderMaterialType,
} from "three";
import type { FiberVisual } from "../visual/types";
import { fiberFragment, fiberVertex, FIBER_SEGMENTS } from "./shaders/fiberRibbon";
import { getRenderSettings } from "../render/renderSettingsStore";
import type { FiberProfile } from "../render/renderSettings";

export type FiberPassKind = "overview" | "selection" | "background";

function roleId(role: FiberVisual["role"]): number {
  if (role === "background") return 0;
  if (role === "incoming") return 2;
  if (role === "outgoing") return 3;
  return 1;
}

function buildRibbonBase(segments: number) {
  const base = new PlaneGeometry(1, 1, segments, 1);
  const pos = base.attributes.position.array as Float32Array;
  const vertsPerRow = segments + 1;
  for (let i = 0; i < pos.length; i += 3) {
    const localIdx = i / 3;
    const row = Math.floor(localIdx / vertsPerRow);
    const col = localIdx % vertsPerRow;
    pos[i] = col / segments;
    pos[i + 1] = row === 0 ? -1 : 1;
  }
  base.attributes.position.needsUpdate = true;
  return base;
}

function buildGeometry(capacity: number, segments: number) {
  const base = buildRibbonBase(segments);
  const geo = new InstancedBufferGeometry();
  geo.index = base.index;
  geo.attributes.position = base.attributes.position;
  geo.attributes.uv = base.attributes.uv;
  geo.instanceCount = 0;
  geo.setAttribute("iStart", new InstancedBufferAttribute(new Float32Array(capacity * 3), 3));
  geo.setAttribute("iControl", new InstancedBufferAttribute(new Float32Array(capacity * 3), 3));
  geo.setAttribute("iEnd", new InstancedBufferAttribute(new Float32Array(capacity * 3), 3));
  geo.setAttribute("iStyle", new InstancedBufferAttribute(new Float32Array(capacity * 4), 4));
  return geo;
}

function writeInstances(geo: InstancedBufferGeometry, fibers: FiberVisual[]) {
  geo.instanceCount = fibers.length;
  const iStart = geo.getAttribute("iStart") as InstancedBufferAttribute;
  const iControl = geo.getAttribute("iControl") as InstancedBufferAttribute;
  const iEnd = geo.getAttribute("iEnd") as InstancedBufferAttribute;
  const iStyle = geo.getAttribute("iStyle") as InstancedBufferAttribute;
  for (let i = 0; i < fibers.length; i++) {
    const f = fibers[i];
    iStart.setXYZ(i, ...f.start);
    iControl.setXYZ(i, ...f.control);
    iEnd.setXYZ(i, ...f.end);
    iStyle.setXYZW(i, f.visual, 1, roleId(f.role), f.sign);
  }
  iStart.needsUpdate = true;
  iControl.needsUpdate = true;
  iEnd.needsUpdate = true;
  iStyle.needsUpdate = true;
}

function linear(c: string) {
  return new Color(c);
}

function makeMat(): ShaderMaterialType {
  return new ShaderMaterial({
    vertexShader: fiberVertex,
    fragmentShader: fiberFragment,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    side: DoubleSide,
    blending: CustomBlending,
    blendSrc: OneFactor,
    blendDst: OneMinusSrcAlphaFactor,
    uniforms: {
      uResolution: { value: new Vector2(1280, 720) },
      uTime: { value: 0 },
      uAnimate: { value: 0 },
      uAnimIntensity: { value: 0.12 },
      uAnimSpeed: { value: 3 },
      uCoreWidthPx: { value: 0.5 },
      uGlowWidthPx: { value: 1 },
      uWidthVisGain: { value: 0.5 },
      uGlowVisGain: { value: 1 },
      uStrengthGamma: { value: 1 },
      uCoreBright: { value: 0.5 },
      uCoreOpacity: { value: 0.4 },
      uGlowIntensity: { value: 0.4 },
      uGlowFalloff: { value: 2.2 },
      uMinBright: { value: 0.02 },
      uMaxBright: { value: 1.5 },
      uExposure: { value: 1 },
      uMapping: { value: 0 },
      uColNormalPos: { value: linear("#5eeaff") },
      uColNormalNeg: { value: linear("#c4b5fd") },
      uColIncoming: { value: linear("#2dd4bf") },
      uColOutgoing: { value: linear("#fbbf24") },
      uColBg: { value: linear("#1a2430") },
    },
  });
}

function applyProfileUniforms(mat: ShaderMaterialType, profile: FiberProfile, global: ReturnType<typeof getRenderSettings>) {
  const u = mat.uniforms;
  u.uCoreWidthPx.value = profile.coreWidthPx;
  u.uGlowWidthPx.value = profile.glowWidthPx;
  u.uWidthVisGain.value = profile.widthVisGain;
  u.uGlowVisGain.value = profile.glowVisGain;
  u.uStrengthGamma.value = Math.max(0.01, profile.strengthGamma);
  u.uCoreBright.value = profile.coreBright;
  u.uCoreOpacity.value = profile.coreOpacity;
  u.uGlowIntensity.value = profile.glowIntensity;
  u.uGlowFalloff.value = profile.glowFalloff;
  u.uMinBright.value = Math.min(profile.minBright, profile.maxBright);
  u.uMaxBright.value = Math.max(profile.minBright, profile.maxBright);
  u.uExposure.value = global.environment.exposure;
  u.uMapping.value = profile.mappingMode === "log" ? 2 : profile.mappingMode === "sqrt" ? 1 : 0;
  mat.depthTest = global.fibers.depthTest;
  // Shader outputs premultiplied display RGB. Never multiply by alpha twice.
  mat.blendDst = profile.additive ? OneFactor : OneMinusSrcAlphaFactor;
}

function FiberPass({
  fibers,
  material,
  geometry,
}: {
  fibers: FiberVisual[];
  material: ShaderMaterialType;
  geometry: InstancedBufferGeometry;
}) {
  const meshRef = useRef<Mesh>(null);
  useEffect(() => writeInstances(geometry, fibers), [geometry, fibers]);
  return <mesh ref={meshRef} geometry={geometry} material={material} frustumCulled={false} visible={fibers.length > 0} />;
}

export function FiberInstancedRenderer({
  fibers,
  animate,
  segmentCount = FIBER_SEGMENTS,
  onVisibleCount,
  capacity: capacityProp,
  preMapped = false,
  palette = "sensitivity",
}: {
  fibers: FiberVisual[];
  animate: boolean;
  segmentCount?: number;
  onVisibleCount?: (n: number) => void;
  capacity?: number;
  preMapped?: boolean;
  palette?: "sensitivity" | "residual";
}) {
  const { size, gl } = useThree();
  const capacity = Math.max(capacityProp ?? fibers.length, 1);
  const geoO = useMemo(() => buildGeometry(capacity, segmentCount), [capacity, segmentCount]);
  const geoS = useMemo(() => buildGeometry(capacity, segmentCount), [capacity, segmentCount]);
  const geoB = useMemo(() => buildGeometry(capacity, segmentCount), [capacity, segmentCount]);
  const matO = useMemo(() => makeMat(), []);
  const matS = useMemo(() => makeMat(), []);
  const matB = useMemo(() => makeMat(), []);
  useEffect(() => () => {
    geoO.dispose();
    geoS.dispose();
    geoB.dispose();
  }, [geoO, geoS, geoB]);
  useEffect(() => () => {
    matO.dispose();
    matS.dispose();
    matB.dispose();
  }, [matO, matS, matB]);

  const hasSel = fibers.some((f) => f.role === "incoming" || f.role === "outgoing");
  const overviewFibers = hasSel ? [] : fibers;
  const selFibers = hasSel
    ? fibers.filter((f) => f.role === "incoming" || f.role === "outgoing")
    : [];
  const bgFibers = hasSel ? fibers.filter((f) => f.role === "background") : [];

  useEffect(() => {
    onVisibleCount?.(fibers.length);
  }, [fibers.length, onVisibleCount]);

  useEffect(() => {
    if (fibers.length > capacity) {
      console.warn(`fiber count ${fibers.length} exceeds capacity ${capacity}`);
    }
  }, [fibers.length, capacity]);

  useFrame((state) => {
    const rs = getRenderSettings();
    const res = matO.uniforms.uResolution.value as Vector2;
    res.set(size.width * gl.getPixelRatio(), size.height * gl.getPixelRatio());
    (matS.uniforms.uResolution.value as Vector2).copy(res);
    (matB.uniforms.uResolution.value as Vector2).copy(res);

    const ff = rs.fibers;
    matO.uniforms.uColIncoming.value.copy(linear(ff.incomingColor));
    matS.uniforms.uColIncoming.value.copy(linear(ff.incomingColor));
    matB.uniforms.uColIncoming.value.copy(linear(ff.incomingColor));
    matO.uniforms.uColOutgoing.value.copy(linear(ff.outgoingColor));
    matS.uniforms.uColOutgoing.value.copy(linear(ff.outgoingColor));
    matB.uniforms.uColOutgoing.value.copy(linear(ff.outgoingColor));

    applyProfileUniforms(matO, ff.overview, rs);
    applyProfileUniforms(matS, ff.selection, rs);
    applyProfileUniforms(matB, ff.background, rs);
    if (preMapped) {
      matO.uniforms.uMapping.value = 0;
      matS.uniforms.uMapping.value = 0;
      matB.uniforms.uMapping.value = 0;
    }
    if (palette === "residual") {
      const pos = linear("#2dd4bf");
      const neg = linear("#fbbf24");
      for (const m of [matO, matS, matB]) {
        m.uniforms.uColNormalPos.value.copy(pos);
        m.uniforms.uColNormalNeg.value.copy(neg);
      }
    }

    for (const m of [matO, matS, matB]) {
      m.uniforms.uTime.value = state.clock.elapsedTime;
      m.uniforms.uAnimate.value = animate ? 1 : 0;
      m.uniforms.uAnimIntensity.value = ff.animIntensity;
      m.uniforms.uAnimSpeed.value = ff.animSpeed;
    }
  });

  return (
    <>
      <FiberPass fibers={overviewFibers} material={matO} geometry={geoO} />
      <FiberPass fibers={bgFibers} material={matB} geometry={geoB} />
      <FiberPass fibers={selFibers} material={matS} geometry={geoS} />
    </>
  );
}