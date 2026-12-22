"use client";

import * as React from "react";
import { useTheme } from "next-themes";

interface Point3D {
  x: number;
  y: number;
  z: number;
  char: string;
  color: string;
  size: number;
  phase: number;
  twinkle: boolean;
}

interface SnowFlake {
  x: number;
  y: number;
  z: number;
  speed: number;
  swayAmp: number;
  swayFreq: number;
  phase: number;
  char: string;
  size: number;
}

interface SkyStar {
  nx: number;
  ny: number;
  char: string;
  phase: number;
  speed: number;
}

interface FireworkParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  color: string;
  char: string;
}

function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildTreeAndGifts(): Point3D[] {
  const rng = createRng(20261225);
  const points: Point3D[] = [];
  const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

  const foliageChars = ["%", "X", "#", "*", "o", "^", "0"];
  const ornamentChars = ["0", "o", "@", "*", "&"];
  const trunkChars = ["#", "=", "X", "|"];
  const starChars = ["*", "+", "X", "%", "✦"];

  // Vibrant festive dark-mode palette
  const greens = ["#16a34a", "#22c55e", "#4ade80", "#10b981"];
  const ornaments = ["#f43f5e", "#facc15", "#38bdf8", "#c084fc", "#fb923c"];

  const tierCount = 10;
  const treeBaseY = 0.45;
  const treeTopY = 5.55;
  const treeHeight = treeTopY - treeBaseY;
  const maxBaseRadius = 2.2;

  // 1. Dense 10-tier evergreen foliage
  const foliageCount = 2400;
  for (let i = 0; i < foliageCount; i++) {
    const rawU = (i + 0.35 + rng() * 0.3) / foliageCount;
    const u = Math.pow(rawU, 0.7);
    const tierFloat = u * tierCount;
    const tierIdx = Math.min(tierCount - 1, Math.floor(tierFloat));
    const withinTier = tierFloat - tierIdx;

    const yNorm = Math.min(1, (tierIdx + withinTier * 0.9) / tierCount);
    const tierYBase = treeBaseY + (tierIdx / tierCount) * treeHeight;
    const tierHeight = treeHeight / tierCount;

    const theta = (i * GOLDEN_ANGLE + (rng() - 0.5) * 0.22) % (Math.PI * 2);
    const lobes = 6 + (tierIdx % 3);
    const boughWave = 0.9 + 0.12 * Math.sin(theta * lobes + tierIdx * 1.15);
    const radius =
      maxBaseRadius *
      (1 - yNorm * 0.88) *
      (0.45 + 0.55 * (1 - withinTier * 0.55)) *
      boughWave;

    const y = tierYBase + withinTier * tierHeight * 0.92;
    points.push({
      x: Math.cos(theta) * radius,
      y,
      z: Math.sin(theta) * radius,
      char: foliageChars[Math.floor(rng() * foliageChars.length)],
      color: greens[Math.floor(rng() * greens.length)],
      size: 12 + rng() * 3,
      phase: rng() * Math.PI * 2,
      twinkle: false,
    });
  }

  // 2. Spiral Golden Garland
  const garlandCount = 280;
  for (let i = 0; i < garlandCount; i++) {
    const t = i / garlandCount;
    const y = treeBaseY + 0.18 + t * (treeHeight - 0.35);
    const theta = t * Math.PI * 10;
    const r = maxBaseRadius * (1 - t * 0.86) * 1.03;
    points.push({
      x: Math.cos(theta) * r,
      y,
      z: Math.sin(theta) * r,
      char: "*",
      color: "#eab308",
      size: 12,
      phase: rng() * Math.PI * 2,
      twinkle: true,
    });
  }

  // 3. Glowing Ornaments
  const ornamentCount = 170;
  for (let i = 0; i < ornamentCount; i++) {
    const t = 0.06 + rng() * 0.86;
    const y = treeBaseY + t * treeHeight;
    const theta = rng() * Math.PI * 2;
    const r = maxBaseRadius * (1 - t * 0.86) * (0.95 + rng() * 0.1);
    points.push({
      x: Math.cos(theta) * r,
      y,
      z: Math.sin(theta) * r,
      char: ornamentChars[Math.floor(rng() * ornamentChars.length)],
      color: ornaments[Math.floor(rng() * ornaments.length)],
      size: 13 + rng() * 2,
      phase: rng() * Math.PI * 2,
      twinkle: true,
    });
  }

  // 4. Trunk
  const trunkCount = 150;
  for (let i = 0; i < trunkCount; i++) {
    const y = -0.35 + rng() * 0.85;
    const theta = rng() * Math.PI * 2;
    const r = 0.24 + rng() * 0.14;
    points.push({
      x: Math.cos(theta) * r,
      y,
      z: Math.sin(theta) * r,
      char: trunkChars[Math.floor(rng() * trunkChars.length)],
      color: "#855b3c",
      size: 12,
      phase: 0,
      twinkle: false,
    });
  }

  // 5. 3D 5-Pointed Star Topper
  const starCenterY = 5.95;
  const outerR = 0.58;
  const innerR = 0.24;
  const starVerts: Array<[number, number]> = [];
  for (let p = 0; p < 10; p++) {
    const angle = (p / 10) * Math.PI * 2 + Math.PI * 0.5;
    const r = p % 2 === 0 ? outerR : innerR;
    starVerts.push([Math.cos(angle) * r, Math.sin(angle) * r]);
  }
  for (let i = 0; i < 120; i++) {
    const seg = Math.floor(rng() * 10);
    const v0 = starVerts[seg];
    const v1 = starVerts[(seg + 1) % 10];
    const edgeT = rng();
    const radialFill = rng() < 0.55 ? 0.85 + rng() * 0.15 : 0.2 + rng() * 0.65;
    const px = (v0[0] * (1 - edgeT) + v1[0] * edgeT) * radialFill;
    const py = (v0[1] * (1 - edgeT) + v1[1] * edgeT) * radialFill;
    const depth = (rng() - 0.5) * 0.14;
    const rotY = i % 3 === 0 ? Math.PI / 3 : i % 3 === 1 ? -Math.PI / 3 : 0;
    const cs = Math.cos(rotY);
    const sn = Math.sin(rotY);
    points.push({
      x: px * cs - depth * sn,
      y: starCenterY + py,
      z: px * sn + depth * cs,
      char: starChars[Math.floor(rng() * starChars.length)],
      color: "#facc15",
      size: 13,
      phase: rng() * Math.PI * 2,
      twinkle: true,
    });
  }

  // 6. 3D ASCII Gift Boxes around the base
  const gifts = [
    { cx: -1.15, cz: 0.7, w: 0.65, h: 0.52, boxCol: "#dc2626", ribbonCol: "#facc15" },
    { cx: 1.1, cz: 0.6, w: 0.58, h: 0.48, boxCol: "#2563eb", ribbonCol: "#f8fafc" },
    { cx: 0.25, cz: 1.25, w: 0.5, h: 0.42, boxCol: "#9333ea", ribbonCol: "#facc15" },
  ];
  for (const g of gifts) {
    for (let i = 0; i < 75; i++) {
      const lx = (rng() - 0.5) * g.w;
      const ly = -0.35 + rng() * g.h;
      const lz = (rng() - 0.5) * g.w;
      const isRibbon = Math.abs(lx) < 0.08 || Math.abs(lz) < 0.08 || ly > -0.35 + g.h - 0.08;
      points.push({
        x: g.cx + lx,
        y: ly,
        z: g.cz + lz,
        char: isRibbon ? "+" : "#",
        color: isRibbon ? g.ribbonCol : g.boxCol,
        size: 11,
        phase: rng() * Math.PI * 2,
        twinkle: isRibbon,
      });
    }
  }

  return points;
}

function buildSnowFlakes(): SnowFlake[] {
  const rng = createRng(33019);
  const chars = ["*", "❄", "+", "•", "."];
  const flakes: SnowFlake[] = [];
  for (let i = 0; i < 160; i++) {
    flakes.push({
      x: rng(), // normalized 0..1 across full viewport width (including over all cards)
      y: rng(), // normalized 0..1 across full viewport height
      z: 0.6 + rng() * 0.8,
      speed: 0.04 + rng() * 0.06,
      swayAmp: 0.008 + rng() * 0.014,
      swayFreq: 0.8 + rng() * 0.9,
      phase: rng() * Math.PI * 2,
      char: chars[Math.floor(rng() * chars.length)],
      size: 11 + rng() * 6,
    });
  }
  return flakes;
}

const REINDEER_SLEIGH_LINES = [
  "        __v_   __v_             _.-'''-._",
  "   *===(_  _\\=(_  _\\-----------/  Santa  \\",
  "        / \\\\   / \\\\           |___________|",
  "       ~   ~  ~   ~           '==o======o=='",
];

function buildSkyStars(): SkyStar[] {
  const rng = createRng(88211);
  const chars = [".", "+", "*", "✦"];
  const stars: SkyStar[] = [];
  for (let i = 0; i < 65; i++) {
    stars.push({
      nx: rng(),
      ny: rng() * 0.55,
      char: chars[Math.floor(rng() * chars.length)],
      phase: rng() * Math.PI * 2,
      speed: 1.2 + rng() * 2.2,
    });
  }
  return stars;
}

export function AsciiTreeBackground() {
  const { resolvedTheme } = useTheme();
  const [mounted, setMounted] = React.useState(false);
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

  React.useEffect(() => {
    setMounted(true);
  }, []);

  const isDark = mounted && resolvedTheme === "dark";

  React.useEffect(() => {
    if (!isDark) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const treePoints = buildTreeAndGifts();
    const snowFlakes = buildSnowFlakes();
    const skyStars = buildSkyStars();
    const fireworks: FireworkParticle[] = [];
    const fwRng = createRng(55123);
    const fwColors = ["#facc15", "#fb7185", "#38bdf8", "#a78bfa", "#4ade80"];

    let animId = 0;
    let lastTime = performance.now();
    let elapsed = 0;
    let nextFireworkAt = 1.2;

    const handleResize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      canvas.width = window.innerWidth * dpr;
      canvas.height = window.innerHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    handleResize();
    window.addEventListener("resize", handleResize);

    const spawnFirework = (w: number, h: number) => {
      const cx = (w > 768 ? w * 0.25 : w * 0.18) + fwRng() * (w * 0.64);
      const cy = h * 0.1 + fwRng() * (h * 0.34);
      const color1 = fwColors[Math.floor(fwRng() * fwColors.length)];
      const color2 = fwColors[Math.floor(fwRng() * fwColors.length)];
      const outerCount = 28;
      for (let i = 0; i < outerCount; i++) {
        const a = (i / outerCount) * Math.PI * 2 + (fwRng() - 0.5) * 0.15;
        const sp = 60 + fwRng() * 90;
        fireworks.push({
          x: cx,
          y: cy,
          vx: Math.cos(a) * sp,
          vy: Math.sin(a) * sp,
          life: 0,
          maxLife: 1.2 + fwRng() * 0.55,
          color: i % 2 === 0 ? color1 : color2,
          char: i % 3 === 0 ? "✦" : i % 2 === 0 ? "*" : "+",
        });
      }
      // Inner ring burst
      const innerCount = 14;
      for (let i = 0; i < innerCount; i++) {
        const a = (i / innerCount) * Math.PI * 2;
        const sp = 28 + fwRng() * 35;
        fireworks.push({
          x: cx,
          y: cy,
          vx: Math.cos(a) * sp,
          vy: Math.sin(a) * sp,
          life: 0,
          maxLife: 0.9 + fwRng() * 0.4,
          color: "#facc15",
          char: "•",
        });
      }
    };

    const render = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;
      elapsed += dt;

      const w = window.innerWidth;
      const h = window.innerHeight;
      ctx.clearRect(0, 0, w, h);

      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      // 1. Twinkling Sky Stars
      ctx.fillStyle = "#cbd5e1";
      for (let i = 0; i < skyStars.length; i++) {
        const s = skyStars[i];
        const alpha = 0.12 + 0.22 * (0.5 + 0.5 * Math.sin(elapsed * s.speed + s.phase));
        ctx.globalAlpha = alpha;
        ctx.font = "500 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillText(s.char, s.nx * w, s.ny * h);
      }

      // 2. Periodic Vibrant Multi-Ring Christmas Fireworks
      if (elapsed >= nextFireworkAt) {
        spawnFirework(w, h);
        nextFireworkAt = elapsed + 1.15 + fwRng() * 1.1;
      }
      for (let i = fireworks.length - 1; i >= 0; i--) {
        const fp = fireworks[i];
        fp.life += dt;
        if (fp.life >= fp.maxLife) {
          fireworks.splice(i, 1);
          continue;
        }
        fp.x += fp.vx * dt;
        fp.y += fp.vy * dt;
        fp.vy += 42 * dt;
        const progress = fp.life / fp.maxLife;
        ctx.save();
        ctx.globalAlpha = (1 - progress) * 0.85;
        ctx.fillStyle = fp.color;
        ctx.shadowColor = fp.color;
        ctx.shadowBlur = 12;
        ctx.font = "700 14px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillText(fp.char, fp.x, fp.y);
        ctx.restore();
      }

      // 2.5 Top Festive Fairy String Lights (double-swag glowing garland)
      const bulbColors = ["#f43f5e", "#facc15", "#22c55e", "#38bdf8", "#c084fc", "#fb923c"];
      const bulbCount = Math.max(24, Math.floor(w / 46));
      for (let b = 0; b <= bulbCount; b++) {
        const bx = (b / bulbCount) * w;
        const sag = Math.abs(Math.sin((b / 5) * Math.PI)) * 16;
        const by = 12 + sag;
        const col = bulbColors[b % bulbColors.length];
        const pulse = 0.5 + 0.5 * (0.5 + 0.5 * Math.sin(elapsed * 4.2 + b * 0.85));
        ctx.save();
        ctx.globalAlpha = pulse * 0.92;
        ctx.fillStyle = col;
        ctx.shadowColor = col;
        ctx.shadowBlur = 14;
        ctx.font = "700 14px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillText(b % 3 === 0 ? "✦" : "●", bx, by);
        ctx.restore();
      }

      // 3. Sharp 3D ASCII Christmas Tree + Gifts
      const centerX = w > 768 ? w * 0.68 : w * 0.5;
      const baseY = h * 0.87;
      const scale = Math.min(w, h) * 0.135;
      const camDist = 9.5;
      const angle = elapsed * 0.36;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);

      const projected: Array<{
        sx: number;
        sy: number;
        z: number;
        char: string;
        color: string;
        alpha: number;
        fontSize: number;
      }> = [];

      for (let i = 0; i < treePoints.length; i++) {
        const p = treePoints[i];
        const rx = p.x * cosA - p.z * sinA;
        const rz = p.x * sinA + p.z * cosA;
        const depth = camDist + rz;
        if (depth <= 1) continue;

        const persp = camDist / depth;
        const sx = centerX + rx * scale * persp;
        const sy = baseY - p.y * scale * persp;

        const depthFade = Math.max(0.45, Math.min(1, (camDist - rz + 1.8) / 5));
        const twinkleMod = p.twinkle
          ? 0.68 + 0.32 * Math.sin(elapsed * 3.4 + p.phase)
          : 1;
        const alpha = (p.twinkle ? 0.78 : 0.65) * depthFade * twinkleMod;

        projected.push({
          sx,
          sy,
          z: rz,
          char: p.char,
          color: p.color,
          alpha,
          fontSize: Math.max(9, p.size * persp),
        });
      }

      projected.sort((a, b) => b.z - a.z);

      for (let i = 0; i < projected.length; i++) {
        const pt = projected[i];
        ctx.globalAlpha = pt.alpha;
        ctx.fillStyle = pt.color;
        ctx.font = `700 ${pt.fontSize.toFixed(1)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.fillText(pt.char, pt.sx, pt.sy);
      }

      // 4. ASCII Reindeer & Sleigh gliding across the top sky with golden sparkle trail
      const sleighCycle = (elapsed * 0.06) % 1.4;
      const sleighX = w * (1.15 - sleighCycle);
      const sleighY = h * 0.1 + Math.sin(elapsed * 1.8) * 10;
      ctx.save();
      ctx.textAlign = "left";
      ctx.font = "700 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      for (let lineIdx = 0; lineIdx < REINDEER_SLEIGH_LINES.length; lineIdx++) {
        ctx.globalAlpha = 0.68;
        ctx.fillStyle = lineIdx === 1 ? "#facc15" : "#f8fafc";
        ctx.shadowColor = lineIdx === 1 ? "#facc15" : "#38bdf8";
        ctx.shadowBlur = 6;
        ctx.fillText(
          REINDEER_SLEIGH_LINES[lineIdx],
          sleighX,
          sleighY + lineIdx * 14
        );
      }
      // Golden & rainbow stardust trail behind sleigh
      const trailColors = ["#facc15", "#fb7185", "#38bdf8", "#4ade80", "#c084fc"];
      for (let t = 1; t <= 14; t++) {
        ctx.globalAlpha = (1 - t / 15) * 0.78;
        const tc = trailColors[t % trailColors.length];
        ctx.fillStyle = tc;
        ctx.shadowColor = tc;
        ctx.shadowBlur = 8;
        ctx.fillText(
          t % 2 === 0 ? "✦" : "*",
          sleighX + 290 + t * 20,
          sleighY + 18 + Math.sin(elapsed * 5 + t * 0.7) * 8
        );
      }
      ctx.restore();

      // 5. Colorful Falling ASCII Snowflakes & Festive Sparkles across all cards
      const snowPalette = ["#e2e8f0", "#e2e8f0", "#e2e8f0", "#facc15", "#38bdf8", "#fb7185", "#4ade80"];
      for (let i = 0; i < snowFlakes.length; i++) {
        const f = snowFlakes[i];
        f.y += f.speed * dt;
        if (f.y > 1.05) f.y = -0.05;
        const fx = f.x + Math.sin(elapsed * f.swayFreq + f.phase) * f.swayAmp;
        const sx = fx * w;
        const sy = f.y * h;
        const col = snowPalette[i % snowPalette.length];
        ctx.fillStyle = col;
        ctx.globalAlpha = col === "#e2e8f0" ? 0.3 + 0.18 * f.z : 0.45 + 0.2 * f.z;
        ctx.font = `600 ${(f.size * f.z).toFixed(1)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.fillText(f.char, sx, sy);
      }

      ctx.globalAlpha = 1;
      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", handleResize);
    };
  }, [isDark]);

  if (!isDark) return null;

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-30 select-none"
    />
  );
}
