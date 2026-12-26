/* Orb.jsx — JARVIS's presence: the talk button on the phone bar, the centre of the
   desktop home, setup's first screen and the empty-chat hero. A minimal floating head:
   a diffused sphere of flowing cyan / violet / soft-blue aurora light with foggy edges
   and a clean glowing white vector face (high curved brows, dot eyes, an L-shaped nose,
   a calm neutral mouth). While JARVIS speaks (status "speaking", TTS reading a reply)
   the mouth opens and closes; listening sends out ripples, thinking turns a thin arc.
   All of it is CSS (orb.css) so it costs one composited layer and no WebGL context.
   With no onClick it renders a non-interactive figure. */

import "./orb.css";

const FACE = (
  <svg className="orb-face" viewBox="0 0 120 120" aria-hidden="true" focusable="false">
    <path className="orb-brow" d="M35 47 Q43.5 38.5 53 43.5" />
    <path className="orb-brow" d="M67 43.5 Q76.5 38.5 85 47" />
    <circle className="orb-eye" cx="45" cy="56" r="2.4" />
    <circle className="orb-eye" cx="75" cy="56" r="2.4" />
    {/* Prominent L-shaped nose: bridge down, then a short soft foot. */}
    <path className="orb-nose" d="M60 49 V66.5 Q60 70.5 64 70.5 H69.5" />
    <g className="orb-mouth">
      <path className="orb-mouth-rest" d="M49 84 Q60 86.5 71 84" />
      <path className="orb-mouth-open" d="M51.5 84 Q60 79.5 68.5 84 Q60 92.5 51.5 84 Z" />
    </g>
  </svg>
);

export default function Orb({
  status = "idle",
  label = "JARVIS",
  onClick,
  variant = "head",
  decorative = false,
  className = "",
}) {
  const cls = `orb orb--${status}${variant === "dot" ? " orb--dot" : ""}${className ? ` ${className}` : ""}`;

  if (variant === "dot") {
    return <span className={cls} aria-hidden="true" />;
  }

  const face = (
    <>
      <span className="orb-halo" aria-hidden="true" />
      <span className="orb-ripple" aria-hidden="true" />
      <span className="orb-ripple orb-ripple--2" aria-hidden="true" />
      <span className="orb-sphere" aria-hidden="true">
        <span className="orb-aurora orb-aurora--a" />
        <span className="orb-aurora orb-aurora--b" />
        <span className="orb-aurora orb-aurora--c" />
        <span className="orb-ribbon" />
        <span className="orb-fog" />
        <span className="orb-glass" />
      </span>
      {FACE}
      <span className="orb-arc" aria-hidden="true" />
    </>
  );

  if (!onClick) {
    return (
      <span
        className={cls}
        {...(decorative ? { "aria-hidden": "true" } : { role: "img", "aria-label": label })}
      >
        {face}
      </span>
    );
  }

  return (
    <button type="button" className={cls} onClick={onClick} aria-label={label} title={label}>
      {face}
    </button>
  );
}
