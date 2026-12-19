import { useEffect, useRef } from "react";
import type { Playback, SideView } from "./timelineTypes.ts";
import { formatEndNote, sideStatusLine, terminationLabel } from "./timelineUiFormat.ts";

type Props = {
  sideView: SideView;
  playback: Playback;
  followLive: boolean;
  k: number;
  onSelect: (nodeId: string) => void;
};

export function TimelineTokenStrip({ sideView, playback, followLive, k, onSelect }: Props) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const prevK = useRef(k);
  const prevChipCount = useRef(sideView.chips.length);

  useEffect(() => {
    const kChanged = prevK.current !== k;
    const grew = sideView.chips.length > prevChipCount.current;
    prevK.current = k;
    prevChipCount.current = sideView.chips.length;

    if (playback === "paused" && grew && !kChanged && !followLive) return;

    const shouldScroll = kChanged || playback === "playing" || playback === "scrubbing";
    if (!shouldScroll) return;

    const root = scrollRef.current;
    if (!root) return;
    const current = root.querySelector<HTMLElement>(".gt-chip[data-zone='current']");
    current?.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
  }, [k, sideView.chips.length, playback, followLive]);

  const term = terminationLabel(sideView.termination);
  const line = sideStatusLine(sideView);
  const endNote = formatEndNote(sideView.endNote);

  return (
    <div className="gt-strip-wrap" data-side={sideView.side}>
      <div className="gt-side-meta" data-side={sideView.side} title={line}>
        <span className="gt-side-label">{sideView.side}</span>
        <span className="gt-side-detail">{line}</span>
        {endNote ? <span className="gt-side-note">{endNote}</span> : null}
      </div>
      <div
        ref={scrollRef}
        className="gt-strip"
        role="listbox"
        aria-label={`Generated tokens ${sideView.side}`}
      >
        {sideView.chips.map((chip) => {
          const selected = chip.zone === "current";
          return (
            <button
              key={`${chip.address.nodeId}-${chip.position}`}
              type="button"
              role="option"
              aria-selected={selected}
              className={`gt-chip gt-zone-${chip.zone}`}
              data-zone={chip.zone}
              data-position={chip.position}
              title={`#${chip.position} id=${chip.tokenId}`}
              onClick={() => onSelect(chip.address.nodeId)}
            >
              <span className="gt-chip-idx">{chip.position}</span>
              <span className="gt-chip-lab">{chip.label === "" || chip.label === " " ? "␠" : chip.label}</span>
            </button>
          );
        })}
        {term ? <span className="gt-term-badge">{term}</span> : null}
      </div>
    </div>
  );
}