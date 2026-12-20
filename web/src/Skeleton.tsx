// Plays reverse-channel signs: landmark frames drawn as a skeleton, fingerspelling as letters.
import { useEffect, useRef } from "react";
import type { ReverseItem } from "./api";

const HAND = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10],
  [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const POSE = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8], [7, 8]]; // slots in the 9 pose points

type Step = { kind: "frame"; f: (number | null)[]; caption: string } | { kind: "letter"; ch: string; word: string };

function steps(items: ReverseItem[]): Step[] {
  const out: Step[] = [];
  for (const it of items) {
    if ("spell" in it) {
      for (const ch of it.spell) for (let k = 0; k < 12; k++) out.push({ kind: "letter", ch, word: it.spell });
    } else {
      for (const f of it.frames) out.push({ kind: "frame", f, caption: it.sign });
    }
  }
  return out;
}

function draw(ctx: CanvasRenderingContext2D, s: Step, size: number) {
  ctx.fillStyle = "#171717";
  ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = "#fff";
  ctx.font = `${Math.round(size / 18)}px system-ui`;
  if (s.kind === "letter") {
    ctx.fillStyle = "#fbbf24";
    ctx.font = `bold ${Math.round(size / 2.4)}px system-ui`;
    ctx.textAlign = "center";
    ctx.fillText(s.ch, size / 2, size * 0.62);
    ctx.textAlign = "left";
    ctx.fillStyle = "#fff";
    ctx.font = `${Math.round(size / 18)}px system-ui`;
    ctx.fillText(`fingerspell: ${s.word}`, 10, size - 12);
    return;
  }
  const k = size / 6.5; // units: shoulder widths from the shoulder midpoint
  const xy = (i: number): [number, number] | null => {
    const x = s.f[2 * i], y = s.f[2 * i + 1];
    return x === null || y === null ? null : [size / 2 + x * k, size * 0.34 + y * k];
  };
  const line = (a: number, b: number, color: string, w: number) => {
    const p = xy(a), q = xy(b);
    if (!p || !q) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    ctx.beginPath();
    ctx.moveTo(...p);
    ctx.lineTo(...q);
    ctx.stroke();
  };
  for (const [a, b] of POSE) line(42 + a, 42 + b, "#d4d4d4", 4);
  for (const [a, b] of HAND) line(a, b, "#fbbf24", 2); // left hand slots 0-20
  for (const [a, b] of HAND) line(21 + a, 21 + b, "#86efac", 2); // right hand slots 21-41
  line(42 + 5, 0, "#fbbf24", 2);
  line(42 + 6, 21, "#86efac", 2);
  for (let i = 51; i < 73; i++) {
    const p = xy(i);
    if (p) ctx.fillRect(p[0] - 1, p[1] - 1, 3, 3);
  }
  ctx.fillText(s.caption, 10, size - 12);
}

export function Skeleton({ items, size = 320 }: { items: ReverseItem[]; size?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    const all = steps(items);
    if (!ctx || all.length === 0) return;
    let i = 0;
    const timer = setInterval(() => {
      draw(ctx, all[i], size);
      i = (i + 1) % (all.length + 20); // short still pause, then repeat
      if (i >= all.length) i = i === all.length + 19 ? 0 : i;
    }, 1000 / 30);
    return () => clearInterval(timer);
  }, [items, size]);
  return (
    <canvas ref={ref} width={size} height={size} className="rounded-lg"
      role="img" aria-label={`Signs: ${items.map((it) => ("spell" in it ? `spelled ${it.spell}` : it.sign)).join(", ")}`} />
  );
}
