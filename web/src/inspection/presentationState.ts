import type { InspectionFrame, InspectionStoreState } from "./inspectionTypes";

export function presentationState(state: InspectionStoreState, displayed: InspectionFrame | null): InspectionStoreState {
  return { ...state, displayed: displayed ? { ...displayed, lag: {
    ...displayed.lag,
    displayedK: displayed.lag.displayedK ?? displayed.target.k,
    requestedK: state.requested?.k ?? displayed.target.k,
    label: null,
  } } : null };
}
