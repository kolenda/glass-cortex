import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

const base = {
  width: 16,
  height: 16,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
};

export function IconPrev(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M4 3v10M11 3L7 8l4 5" />
    </svg>
  );
}

export function IconNext(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M12 3v10M5 3l4 5-4 5" />
    </svg>
  );
}

export function IconPlay(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M5 3.5v9l8-4.5-8-4.5z" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconPause(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M5 3v10M11 3v10" />
    </svg>
  );
}

export function IconStop(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <rect x="4" y="4" width="8" height="8" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconRestart(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M13 4.5A5.5 5.5 0 1 0 11 9" />
      <path d="M11 2v4h4" />
    </svg>
  );
}

export function IconFollow(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M8 12V4M5 7l3-3 3 3" />
    </svg>
  );
}

export function IconChevronUp(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M4 10l4-4 4 4" />
    </svg>
  );
}

export function IconChevronDown(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M4 6l4 4 4-4" />
    </svg>
  );
}

export function IconSampler(props: IconProps) {
  return (
    <svg {...base} {...props}>
      <path d="M3 4h10M3 8h6M3 12h8" />
      <circle cx="12" cy="8" r="1.25" fill="currentColor" stroke="none" />
      <circle cx="13" cy="12" r="1.25" fill="currentColor" stroke="none" />
    </svg>
  );
}