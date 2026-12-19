import { dataSourceLabel } from "./inspectionPresentation.ts";
import type { InspectionStoreState } from "./inspectionTypes.ts";

type Props = {
  surface: "scene" | "inspector";
  shellMode: "compare" | "generate";
  generateLive: boolean;
  hasCompare: boolean;
  state: InspectionStoreState;
  badges?: boolean;
};

export function InspectionDataSource({ surface, shellMode, generateLive, hasCompare, state, badges }: Props) {
  const { text, lag, testId } = dataSourceLabel({ surface, shellMode, generateLive, hasCompare, state });
  const className = surface === "scene" ? "gc-scene-source" : "gc-inspector-source";
  const frame = state.displayed;

  return (
    <div className={surface === "scene" ? "gc-scene-source-wrap" : undefined} data-testid={`${testId}-wrap`}>
      <p className={className} data-testid={testId}>
        {text}
        {lag ? <span className="gc-source-lag"> · {lag}</span> : null}
      </p>
      {badges && frame ? (
        <motionBadges
          a={frame.A.status}
          b={frame.B.status}
          detail={frame.detail.status}
          delta={frame.deltaAvailable}
        />
      ) : null}
      {state.error ? (
        <p className="gc-source-error" data-testid="inspection-error" role="alert">
          {state.error}
        </p>
      ) : null}
    </div>
  );
}

function motionBadges(props: {
  a: string;
  b: string;
  detail: string;
  delta: boolean;
}) {
  return (
    <div className="gc-slot-badges" data-testid="slot-badges" aria-label="Data slot status">
      <span data-status={props.a} data-side="A">
        A {props.a}
      </span>
      <span data-status={props.b} data-side="B">
        B {props.b}
      </span>
      <span data-status={props.detail}>detail {props.detail}</span>
      <span data-testid="delta-badge" data-delta={props.delta ? "1" : "0"}>
        Δ {props.delta ? "on" : "off"}
      </span>
    </div>
  );
}