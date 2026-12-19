import { StrictMode, useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { AttentionPresentation } from "./AttentionPresentation.tsx";
import { InspectionDataSource } from "./InspectionDataSource.tsx";
import { VisualizationLegend } from "./VisualizationLegend.tsx";
import { VisualizationLayerPicker } from "./VisualizationLayerPicker.tsx";
import {
  fixtureById,
  PRESENTATION_FIXTURES,
  type PresentationFixtureId,
} from "./presentationFixtures.ts";
import type { CompareOverlay, SceneEncoding } from "./VisualizationLegend.tsx";
import "../styles.css";

function HarnessApp() {
  const [scenario, setScenario] = useState<PresentationFixtureId>("ready-ab");
  const [fixture, setFixture] = useState(() => fixtureById("ready-ab"));
  const [encoding, setEncoding] = useState<SceneEncoding>(fixture.encoding);
  const [dataSide, setDataSide] = useState<"A" | "B" | "diff">(fixture.dataSide);
  const [overlay, setOverlay] = useState<CompareOverlay>(fixture.overlay);
  const [focusMode, setFocusMode] = useState(false);

  const load = useCallback((id: PresentationFixtureId) => {
    const next = fixtureById(id);
    setScenario(id);
    setFixture(next);
    setEncoding(next.encoding);
    setDataSide(next.dataSide);
    setOverlay(next.overlay);
    setFocusMode(!!next.focusMode);
  }, []);

  useEffect(() => {
    window.__gcPresentationUi = { setScenario: load, getScenario: () => scenario };
    return () => {
      delete window.__gcPresentationUi;
    };
  }, [load, scenario]);

  const store = fixture.store;
  const delta = store.displayed?.deltaAvailable ?? false;

  return (
    <div
      className={`gc-shell gc-presentation-harness${focusMode ? " focus-mode" : ""}`}
      data-scenario={scenario}
      data-focus={focusMode ? "1" : "0"}
      data-delta-available={delta ? "1" : "0"}
    >
      <header className="gc-header">
        <h1 className="gc-name">GC.4.3D presentation</h1>
        <nav className="gt-harness-nav" aria-label="Presentation fixtures">
          {PRESENTATION_FIXTURES.map((s) => (
            <button key={s.id} type="button" className={scenario === s.id ? "on" : ""} onClick={() => load(s.id)}>
              {s.label}
            </button>
          ))}
        </nav>
      </header>
      <main className="gc-presentation-main">
        <div className="gc-presentation-scene-mock" data-testid="mock-scene">
          <InspectionDataSource
            surface="scene"
            shellMode="generate"
            generateLive
            hasCompare={false}
            state={store}
            badges
          />
          <VisualizationLegend
            encoding={encoding}
            dataSide={dataSide}
            overlay={overlay}
            deltaAvailable={delta}
            lod={3}
          />
          <motionStub />
        </div>
        <aside className="gc-explorer-inspector-col" aria-label="Inspector mock">
          <InspectionDataSource
            surface="inspector"
            shellMode="generate"
            generateLive
            hasCompare={false}
            state={store}
          />
          <VisualizationLayerPicker
            encoding={encoding}
            onEncoding={setEncoding}
            overlay={overlay}
            onOverlay={setOverlay}
            dataSide={dataSide}
            onDataSide={setDataSide}
            deltaAvailable={delta}
          />
          {fixture.attentionRows ? (
            <AttentionPresentation
              layer={2}
              head={1}
              positionA={4}
              positionB={3}
              rows={fixture.attentionRows}
              statusA={store.displayed?.A.status ?? "absent"}
              statusB={store.displayed?.B.status ?? "absent"}
              deltaAvailable={delta}
              blockedReason={null}
            />
          ) : (
            <p className="gc-inspector-meta" data-testid="attention-absent">
              Attention rows not loaded for this fixture.
            </p>
          )}
        </aside>
      </main>
    </div>
  );
}

function motionStub() {
  return (
    <div className="gc-presentation-transport-stub" data-testid="transport-stub" aria-hidden>
      Play · Pause · Scrub
    </div>
  );
}

declare global {
  interface Window {
    __gcPresentationUi?: {
      setScenario: (id: PresentationFixtureId) => void;
      getScenario: () => PresentationFixtureId;
    };
  }
}

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <HarnessApp />
    </StrictMode>,
  );
}