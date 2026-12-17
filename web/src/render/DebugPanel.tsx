import GUI from "lil-gui";
import { useEffect, useRef, useState } from "react";
import { renderSettingsStore } from "./renderSettingsStore";
import type { FiberProfile, RenderSettings } from "./renderSettings";
import { PRESET_GC22_REFERENCE } from "./renderSettings";

type Props = {
  open: boolean;
  onToggle: () => void;
  onResetCamera: () => void;
};

function fiberFolder(gui: GUI, title: string, profile: FiberProfile, onChange: () => void) {
  const f = gui.addFolder(title);
  f.add(profile, "coreWidthPx", 0, 6, 0.01).onChange(onChange);
  f.add(profile, "widthVisGain", 0, 4, 0.01).onChange(onChange);
  f.add(profile, "coreBright", 0, 3, 0.01).onChange(onChange);
  f.add(profile, "coreOpacity", 0, 1, 0.01).onChange(onChange);
  f.add(profile, "glowWidthPx", 0, 12, 0.01).onChange(onChange);
  f.add(profile, "glowVisGain", 0, 6, 0.01).onChange(onChange);
  f.add(profile, "glowIntensity", 0, 2, 0.01).onChange(onChange);
  f.add(profile, "glowFalloff", 0.5, 8, 0.05).onChange(onChange);
  f.add(profile, "minBright", 0, 1, 0.01).onChange(onChange);
  f.add(profile, "maxBright", 0, 4, 0.01).onChange(onChange);
  f.add(profile, "strengthGamma", 0.2, 3, 0.01).onChange(onChange);
  f.add(profile, "mappingMode", { linear: "linear", sqrt: "sqrt", log: "log" }).onChange(onChange);
  f.add(profile, "additive").onChange(onChange);
  return f;
}

export function RenderDebugPanel({ open, onToggle, onResetCamera }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const guiRef = useRef<GUI | null>(null);
  const [pos, setPos] = useState({ x: 16, y: 72 });
  const drag = useRef<{ dx: number; dy: number } | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !open) return;

    const s = renderSettingsStore.get();
    const gui = new GUI({ container: host, title: "Render tuning (F2)" });
    guiRef.current = gui;

    const notify = (layout = false) => renderSettingsStore.touch(layout);
    const notifyFibers = () => renderSettingsStore.touch(false);

    const cam = gui.addFolder("Camera");
    cam.add(s.camera, "fov", 8, 60, 0.5).onChange(() => notify());
    cam.add(s.camera, "distance", 2, 40, 0.1).onChange(() => notify());
    cam.add(s.camera, "yawDeg", -180, 180, 0.5).onChange(() => notify());
    cam.add(s.camera, "pitchDeg", -10, 80, 0.5).onChange(() => notify());
    cam.add(s.camera, "targetX", -5, 5, 0.05).onChange(() => notify(true));
    cam.add(s.camera, "targetY", -3, 3, 0.05).onChange(() => notify(true));
    cam.add(s.camera, "targetZ", -5, 5, 0.05).onChange(() => notify(true));
    cam.add(s.camera, "autoFitPadding", 0.5, 1, 0.01).onChange(() => notify());
    cam.add(s.camera, "useManual").onChange(() => notify());
    cam
      .add(
        {
          save: () => {
            const exp = (
              window as unknown as { __gcCameraExport?: () => Partial<RenderSettings["camera"]> }
            ).__gcCameraExport?.();
            if (exp) renderSettingsStore.patch({ camera: { ...renderSettingsStore.get().camera, ...exp, useManual: true } });
          },
        },
        "save",
      )
      .name("Save current camera");
    cam
      .add({ resetCam: () => onResetCamera() }, "resetCam")
      .name("Reset camera (app)");

    const panels = gui.addFolder("Panels");
    panels.add(s.panels, "width", 0.5, 5, 0.01).onChange(() => notify(true));
    panels.add(s.panels, "height", 0.5, 6, 0.01).onChange(() => notify(true));
    panels.add(s.panels, "spacingX", 0.2, 4, 0.01).onChange(() => notify(true));
    panels.add(s.panels, "zDelta", 0, 2, 0.01).onChange(() => notify(true));
    panels.add(s.panels, "thickness", 0.01, 0.3, 0.005).onChange(() => notify(true));
    panels.add(s.panels, "cornerRadius", 0.02, 0.25, 0.01).onChange(() => notify(true));
    panels
      .add(s.panels, "parallelLayers")
      .name("Parallel layers")
      .onChange((v: boolean) => {
        if (v) s.panels.rotationsDeg.fill(0);
        notify(true);
      });
    for (let i = 0; i < 5; i++) {
      panels
        .add(s.panels.rotationsDeg, i as unknown as keyof typeof s.panels.rotationsDeg, -90, 90, 0.5)
        .name(`L${i} Y rot (fan)`)
        .onChange(() => {
          s.panels.parallelLayers = false;
          notify(true);
        });
    }

    const glass = gui.addFolder("Glass");
    glass.addColor(s.glass, "baseColor").onChange(() => notify());
    glass.add(s.glass, "opacity", 0, 0.5, 0.01).onChange(() => notify());
    glass.add(s.glass, "fresnelPower", 0.5, 6, 0.05).onChange(() => notify());
    glass.add(s.glass, "fresnelIntensity", 0, 1.5, 0.01).onChange(() => notify());
    glass.addColor(s.glass, "edgeColor").onChange(() => notify());
    glass.add(s.glass, "edgeBrightness", 0, 2, 0.01).onChange(() => notify());
    glass.add(s.glass, "edgeWidth", 0.01, 0.25, 0.005).onChange(() => notify());
    glass.add(s.glass, "reflectionIntensity", 0, 1, 0.01).onChange(() => notify());
    glass.add(s.glass, "depthWrite").onChange(() => notify());
    glass.add(s.glass, "depthTest").onChange(() => notify());

    fiberFolder(gui, "Fibers · Overview", s.fibers.overview, notifyFibers);
    fiberFolder(gui, "Fibers · Selection", s.fibers.selection, notifyFibers);
    fiberFolder(gui, "Fibers · Background", s.fibers.background, notifyFibers);
    const fibers = gui.addFolder("Fibers global");
    fibers.add(s.fibers, "curvature", 0, 2.5, 0.01).onChange(() => notify(true));
    fibers.add(s.fibers, "bundleStrength", 0, 2.5, 0.01).onChange(() => notify(true));
    fibers.add(s.fibers, "bundleSpread", 0, 2.5, 0.01).onChange(() => notify(true));
    fibers.addColor(s.fibers, "incomingColor").onChange(notifyFibers);
    fibers.addColor(s.fibers, "outgoingColor").onChange(notifyFibers);
    fibers.add(s.fibers, "depthTest").onChange(notifyFibers);
    fibers.add(s.fibers, "animSpeed", 0, 12, 0.1).onChange(notifyFibers);
    fibers.add(s.fibers, "animIntensity", 0, 0.5, 0.01).onChange(notifyFibers);

    const nodes = gui.addFolder("Nodes");
    nodes.add(s.nodes, "radius", 0.01, 0.2, 0.005).onChange(() => notify());
    nodes.addColor(s.nodes, "baseColor").onChange(() => notify());
    nodes.add(s.nodes, "emissive", 0, 3, 0.01).onChange(() => notify());
    nodes.add(s.nodes, "haloRadius", 0.5, 4, 0.05).onChange(() => notify());
    nodes.add(s.nodes, "haloIntensity", 0, 1, 0.01).onChange(() => notify());
    nodes.add(s.nodes, "selectedSize", 0.05, 0.25, 0.005).onChange(() => notify());
    nodes.add(s.nodes, "selectedBright", 0.5, 3, 0.01).onChange(() => notify());
    nodes.add(s.nodes, "ringInner", 0.02, 0.3, 0.005).onChange(() => notify());
    nodes.add(s.nodes, "ringOuter", 0.05, 0.4, 0.005).onChange(() => notify());
    nodes.add(s.nodes, "inactiveOpacity", 0, 1, 0.01).onChange(() => notify());

    const env = gui.addFolder("Environment");
    env.addColor(s.environment, "background").onChange(() => notify());
    env.add(s.environment, "fogNear", 0, 40, 0.5).onChange(() => notify());
    env.add(s.environment, "fogFar", 5, 80, 0.5).onChange(() => notify());
    env.add(s.environment, "ambient", 0, 1, 0.01).onChange(() => notify());
    env.add(s.environment, "dirIntensity", 0, 2, 0.01).onChange(() => notify());
    env.addColor(s.environment, "dirColor").onChange(() => notify());
    env.add(s.environment, "dirX", -20, 20, 0.1).onChange(() => notify());
    env.add(s.environment, "dirY", -20, 20, 0.1).onChange(() => notify());
    env.add(s.environment, "dirZ", -20, 20, 0.1).onChange(() => notify());
    env.add(s.environment, "exposure", 0.1, 3, 0.01).onChange(() => notify());
    env.add(s.environment, "toneMapping", { none: "none", aces: "aces" }).onChange(() => notify());
    env.add(s.environment, "gridVisible").onChange(() => notify());
    env.add(s.environment, "gridOpacity", 0, 1, 0.01).onChange(() => notify());
    env.add(s.environment, "floorVisible").onChange(() => notify());

    const perf = gui.addFolder("Performance");
    perf.add(s, "pixelRatio", 0.5, 2, 0.05).onChange(() => notify());
    perf.add(s, "pixelRatioMax", 0.5, 2, 0.05).onChange(() => notify());
    perf.add(s, "showStats").onChange(() => notify());

    const presets = gui.addFolder("Presets");
    const presetName = { name: "my-preset" };
    presets.add(presetName, "name").name("Preset name");
    presets
      .add(
        {
          save: () => renderSettingsStore.saveNamedPreset(presetName.name),
        },
        "save",
      )
      .name("Save preset");
    presets
      .add(
        {
          load: () => renderSettingsStore.loadNamedPreset(presetName.name),
        },
        "load",
      )
      .name("Load preset");
    presets
      .add(
        {
          gc22: () => renderSettingsStore.replace(structuredClone(PRESET_GC22_REFERENCE), true),
        },
        "gc22",
      )
      .name("GC.2.2 reference");
    presets
      .add(
        {
          export: () => {
            const t = renderSettingsStore.exportJson();
            void navigator.clipboard?.writeText(t);
          },
        },
        "export",
      )
      .name("Copy JSON");
    presets
      .add(
        {
          import: () => {
            const t = prompt("Paste render settings JSON");
            if (t) renderSettingsStore.importJson(t);
          },
        },
        "import",
      )
      .name("Import JSON");
    presets
      .add(
        {
          defaults: () => renderSettingsStore.resetAll(),
        },
        "defaults",
      )
      .name("Reset all defaults");

    return () => {
      gui.destroy();
      guiRef.current = null;
    };
  }, [open, onResetCamera]);

  if (!open) return null;

  return (
    <div
      className="gc-debug-wrap"
      style={{ left: pos.x, top: pos.y }}
      onPointerDown={(e) => {
        if ((e.target as HTMLElement).closest(".gc-debug-drag")) {
          drag.current = { dx: e.clientX - pos.x, dy: e.clientY - pos.y };
        }
      }}
      onPointerMove={(e) => {
        if (drag.current) {
          setPos({ x: e.clientX - drag.current.dx, y: e.clientY - drag.current.dy });
        }
      }}
      onPointerUp={() => {
        drag.current = null;
      }}
    >
      <div className="gc-debug-drag">
        <span>Render tuning</span>
        <button type="button" className="ghost" onClick={onToggle}>
          Hide (F2)
        </button>
      </div>
      <div ref={hostRef} className="gc-debug-gui" />
    </div>
  );
}