import { StrictMode, useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { GenerationSubheadShell } from "./GenerationTimeline.tsx";
import { buildTimelineFixture, reduceFixture, type TimelineFixtureId } from "./timelineFixtures.ts";
import type { TimelineAction, TimelineSnapshot } from "./timelineTypes.ts";

const SCENARIOS: { id: TimelineFixtureId; label: string }[] = [
  { id: "idle", label: "Idle" },
  { id: "playing-ab", label: "Playing A+B" },
  { id: "paused-mid", label: "Paused (mid history)" },
  { id: "paused-history", label: "Paused (prompt history)" },
  { id: "scrubbing", label: "Scrubbing" },
  { id: "unequal-ab", label: "Unequal A/B" },
  { id: "eos-a", label: "EOS on A" },
  { id: "long512", label: "512 tokens" },
  { id: "validation", label: "Validation errors" },
];

function HarnessApp() {
  const [scenario, setScenario] = useState<TimelineFixtureId>("playing-ab");
  const [snapshot, setSnapshot] = useState<TimelineSnapshot>(() => buildTimelineFixture("playing-ab"));
  const [mode, setMode] = useState<"compare" | "generate">("generate");
  const [compact, setCompact] = useState(false);
  const [samplerOpen, setSamplerOpen] = useState(false);

  const loadScenario = useCallback((id: TimelineFixtureId) => {
    setScenario(id);
    setSnapshot(buildTimelineFixture(id));
  }, []);

  const dispatch = useCallback((action: TimelineAction) => {
    setSnapshot((prev) => reduceFixture(prev, action));
  }, []);

  useEffect(() => {
    window.__gcTimelineUi = {
      setScenario: loadScenario,
      setCompact: (v) => setCompact(v),
      openSampler: () => setSamplerOpen(true),
    };
    return () => {
      delete window.__gcTimelineUi;
    };
  }, [loadScenario]);

  return (
    <div
      className={`gc-shell gc-timeline-ui-harness${compact ? " harness-compact" : ""}`}
      data-scenario={scenario}
      data-sampler-open={samplerOpen ? "1" : "0"}
    >
      <header className="gc-header">
        <div className="gc-brand">
          <span className="gc-logo" />
          <span className="gc-name">GC.4.2B timeline UI</span>
        </div>
        <nav className="gt-harness-nav" aria-label="Fixture scenarios">
          {SCENARIOS.map((s) => (
            <button
              key={s.id}
              type="button"
              className={scenario === s.id ? "on" : ""}
              onClick={() => loadScenario(s.id)}
            >
              {s.label}
            </button>
          ))}
        </nav>
        <label className="gt-harness-compact">
          <input type="checkbox" checked={compact} onChange={(e) => setCompact(e.target.checked)} />
          Compact layout test
        </label>
      </header>
      <div className="gc-prompt-bar">
        <div className="gc-prompt gc-prompt-a">
          <input className="gc-prompt-input" value={snapshot.draft.promptA} readOnly aria-label="Prompt A" />
        </div>
        <div className="gc-prompt gc-prompt-b">
          <input className="gc-prompt-input" value={snapshot.draft.promptB} readOnly aria-label="Prompt B" />
        </div>
      </div>
      <SamplerBridge open={samplerOpen} onOpenChange={setSamplerOpen} />
      <GenerationSubheadShell
        mode={mode}
        onModeChange={setMode}
        snapshot={snapshot}
        dispatch={dispatch}
        defaultExpanded={!compact}
      />
      <main className="gt-harness-main">
        <p>Use scenario buttons to load API snapshots. Transport dispatches are simulated locally.</p>
      </main>
    </div>
  );
}

/** Opens sampler popover after render (for screenshots). */
function SamplerBridge({ open, onOpenChange }: { open: boolean; onOpenChange: (v: boolean) => void }) {
  useEffect(() => {
    if (!open) return;
    const btn = document.querySelector<HTMLButtonElement>(".gt-sampler-trigger");
    btn?.click();
    onOpenChange(false);
  }, [open, onOpenChange]);
  return null;
}

declare global {
  interface Window {
    __gcTimelineUi?: {
      setScenario: (id: TimelineFixtureId) => void;
      openSampler: () => void;
      setCompact: (v: boolean) => void;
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