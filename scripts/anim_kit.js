/**
 * Micro-Course Video Studio · Shared Algorithm Visualization Kit (window.AnimKit)
 * Signature Standard:
 * - Clean minimalist matte whiteboard exterior + subtle micro-dot grid
 * - Hero 1480 x 824 rounded dark obsidian cinema viewport (border-radius 34px)
 * - Full-bleed widescreen Coordinate Plane (CoordPlane) with zero wasted sidebars
 * - Silky 3-layer vector Marching Squares contour renderer (zero stair-stepping)
 * - Enlarged (432-436px), formal, zero-diagonal-streak Animated Focus Cards with:
 *   spring glide-in entrance + expanding border ripple + animated leader line + pulsing beacon + graceful exit
 */
(function () {
  const WIN = { x: 220, y: 84, w: 1480, h: 824, r: 34 };
  const PLOT = { x0: 306, y0: 170, w: 1296, h: 675 };

  const PALETTE = {
    wbBg0: "#FCFDFE",
    wbBg1: "#EEF2F7",
    wbDot: "rgba(15,23,42,0.06)",
    wbInk: "#0F172A",
    wbSlate: "#475569",
    wbMuted: "#94A3B8",
    gold: "#FBBF24",
    goldDeep: "#D97706",
    goldGlow: "rgba(251,191,36,0.58)",
    cyan: "#38BDF8",
    cyanDeep: "#0284C7",
    cyanGlow: "rgba(56,189,248,0.58)",
    coral: "#FB7185",
    coralDeep: "#E11D48",
    coralGlow: "rgba(251,113,133,0.60)",
    mint: "#34D399",
    mintDeep: "#059669",
    mintGlow: "rgba(52,211,153,0.52)",
    purple: "#A78BFA",
    purpleDeep: "#7C3AED",
    grid: "rgba(148,163,184,0.11)",
    axis: "rgba(203,213,225,0.46)",
  };

  function clamp(x, a = 0, b = 1) {
    return Math.max(a, Math.min(b, x));
  }
  function lerp(a, b, t) {
    return a + (b - a) * t;
  }
  function easeOutCubic(t) {
    t = clamp(t);
    return 1 - Math.pow(1 - t, 3);
  }
  function easeInOutCubic(t) {
    t = clamp(t);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }
  function easeOutBack(t) {
    t = clamp(t);
    const c1 = 1.55,
      c3 = c1 + 1;
    return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  // Cached static whiteboard background canvas
  let _wbBg = null;
  function _getWbBg() {
    if (_wbBg) return _wbBg;
    _wbBg = document.createElement("canvas");
    _wbBg.width = 1920;
    _wbBg.height = 1080;
    const bx = _wbBg.getContext("2d");
    const g = bx.createRadialGradient(960, 480, 180, 960, 540, 1220);
    g.addColorStop(0, PALETTE.wbBg0);
    g.addColorStop(1, PALETTE.wbBg1);
    bx.fillStyle = g;
    bx.fillRect(0, 0, 1920, 1080);
    bx.fillStyle = PALETTE.wbDot;
    for (let x = 36; x < 1920; x += 36) {
      for (let y = 36; y < 1080; y += 36) {
        bx.beginPath();
        bx.arc(x, y, 1.0, 0, Math.PI * 2);
        bx.fill();
      }
    }
    return _wbBg;
  }

  function drawWhiteboardHeader(ctx, { stage, totalStages = 5, p = 0, courseTitle, stageLabel }) {
    ctx.drawImage(_getWbBg(), 0, 0);

    // Thin top progress bar
    ctx.fillStyle = "rgba(15,23,42,0.06)";
    ctx.fillRect(0, 0, 1920, 5);
    const pw = ((stage + clamp(p)) / Math.max(1, totalStages)) * 1920;
    const pg = ctx.createLinearGradient(0, 0, pw, 0);
    pg.addColorStop(0, "#2563EB");
    pg.addColorStop(1, "#38BDF8");
    ctx.fillStyle = pg;
    ctx.fillRect(0, 0, pw, 5);

    ctx.save();
    ctx.textBaseline = "middle";
    ctx.fillStyle = PALETTE.wbMuted;
    ctx.font = '600 17px "Mono", monospace';
    ctx.fillText(`0${stage + 1} / 0${totalStages}`, 52, 44);
    ctx.fillStyle = "rgba(15,23,42,0.16)";
    ctx.fillRect(138, 34, 1.5, 20);
    ctx.fillStyle = PALETTE.wbInk;
    ctx.font = '700 23px "NotoSC", sans-serif';
    ctx.fillText(courseTitle, 156, 44);

    if (stageLabel) {
      ctx.font = '600 17px "NotoSC", sans-serif';
      const tw = ctx.measureText(stageLabel).width;
      const bw = tw + 46,
        bx = 1920 - 52 - bw;
      ctx.shadowColor = "rgba(15,23,42,0.07)";
      ctx.shadowBlur = 12;
      ctx.shadowOffsetY = 3;
      roundRect(ctx, bx, 25, bw, 38, 19);
      ctx.fillStyle = "rgba(255,255,255,0.94)";
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.shadowOffsetY = 0;
      ctx.strokeStyle = "rgba(15,23,42,0.09)";
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = "#2563EB";
      ctx.beginPath();
      ctx.arc(bx + 20, 44, 4.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = PALETTE.wbSlate;
      ctx.fillText(stageLabel, bx + 34, 44);
    }
    ctx.restore();
  }

  function beginCinemaWindow(ctx, caption) {
    ctx.save();
    ctx.shadowColor = "rgba(15, 23, 42, 0.22)";
    ctx.shadowBlur = 60;
    ctx.shadowOffsetY = 24;
    roundRect(ctx, WIN.x, WIN.y, WIN.w, WIN.h, WIN.r);
    ctx.fillStyle = "#0B101B";
    ctx.fill();
    ctx.restore();

    ctx.save();
    roundRect(ctx, WIN.x, WIN.y, WIN.w, WIN.h, WIN.r);
    const bg = ctx.createRadialGradient(
      WIN.x + WIN.w * 0.5,
      WIN.y + WIN.h * 0.46,
      80,
      WIN.x + WIN.w * 0.5,
      WIN.y + WIN.h * 0.5,
      WIN.w * 0.7
    );
    bg.addColorStop(0, "#131C2E");
    bg.addColorStop(1, "#080C15");
    ctx.fillStyle = bg;
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    roundRect(ctx, WIN.x, WIN.y, WIN.w, WIN.h, WIN.r);
    ctx.clip();

    // Subtle macOS-style window header dots + mono caption
    for (let i = 0; i < 3; i++) {
      ctx.beginPath();
      ctx.arc(WIN.x + 34 + i * 18, WIN.y + 28, 5, 0, Math.PI * 2);
      ctx.fillStyle = ["rgba(251,113,133,0.55)", "rgba(242,184,75,0.55)", "rgba(52,211,153,0.55)"][i];
      ctx.fill();
    }
    if (caption) {
      ctx.fillStyle = "rgba(148,163,184,0.62)";
      ctx.font = '500 15px "Mono", monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(caption, WIN.x + WIN.w / 2, WIN.y + 28);
      ctx.textAlign = "left";
    }
  }

  function endCinemaWindow(ctx) {
    ctx.restore();
  }

  class CoordPlane {
    constructor({ x0 = PLOT.x0, y0 = PLOT.y0, w = PLOT.w, h = PLOT.h, minX = 0, maxX = 14.4, minY = 0, maxY = 7.5 }) {
      this.x0 = x0;
      this.y0 = y0;
      this.w = w;
      this.h = h;
      this.minX = minX;
      this.maxX = maxX;
      this.minY = minY;
      this.maxY = maxY;
      this.sx = w / (maxX - minX);
      this.sy = h / (maxY - minY);
    }
    toPx(wx, wy) {
      return {
        x: this.x0 + (wx - this.minX) * this.sx,
        y: this.y0 + (this.maxY - wy) * this.sy,
      };
    }
    drawAxes(ctx, { xStep = 2, yStep = 1, xLabel = "特征维度 x₁ →", yLabel = "↑ 特征维度 x₂", yTickEvery = 2 }) {
      ctx.save();
      ctx.strokeStyle = PALETTE.grid;
      ctx.lineWidth = 1;
      for (let gx = this.minX + xStep; gx <= this.maxX + 1e-6; gx += xStep) {
        const px = this.toPx(gx, this.minY).x;
        ctx.beginPath();
        ctx.moveTo(px, this.y0);
        ctx.lineTo(px, this.y0 + this.h);
        ctx.stroke();
      }
      for (let gy = this.minY + yStep; gy <= this.maxY + 1e-6; gy += yStep) {
        const py = this.toPx(this.minX, gy).y;
        ctx.beginPath();
        ctx.moveTo(this.x0, py);
        ctx.lineTo(this.x0 + this.w, py);
        ctx.stroke();
      }

      ctx.strokeStyle = PALETTE.axis;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(this.x0, this.y0 + this.h);
      ctx.lineTo(this.x0 + this.w + 10, this.y0 + this.h);
      ctx.moveTo(this.x0, this.y0 + this.h);
      ctx.lineTo(this.x0, this.y0 - 10);
      ctx.stroke();

      ctx.fillStyle = "rgba(148,163,184,0.82)";
      ctx.font = '600 16px "Mono", monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (let v = this.minX; v <= this.maxX + 1e-6; v += xStep) {
        const lbl = Number.isInteger(v) ? String(v) : v.toFixed(1);
        ctx.fillText(lbl, this.toPx(v, this.minY).x, this.y0 + this.h + 10);
      }
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      let yc = 0;
      for (let v = this.minY + yStep; v <= this.maxY + 1e-6; v += yStep) {
        if (yc % yTickEvery === 0) {
          const lbl = Number.isInteger(v) ? String(v) : v.toFixed(1);
          ctx.fillText(lbl, this.x0 - 14, this.toPx(this.minX, v).y);
        }
        yc++;
      }

      ctx.fillStyle = "rgba(226,232,240,0.90)";
      ctx.font = '700 18px "NotoSC", sans-serif';
      ctx.textAlign = "right";
      ctx.fillText(xLabel, this.x0 + this.w + 6, this.y0 + this.h + 36);
      ctx.textAlign = "left";
      ctx.fillText(yLabel, this.x0 - 24, this.y0 - 24);
      ctx.restore();
    }
  }

  function drawGlowingCircle(ctx, cx, cy, r, coreCol, glowCol, rimCol = "#E0F2FE", selected = true, pulse = 0) {
    if (r <= 0.5) return;
    ctx.save();
    const bloomR = r * ((selected ? 3.2 : 1.6) + pulse * 0.45);
    const rg = ctx.createRadialGradient(cx, cy, r * 0.2, cx, cy, bloomR);
    rg.addColorStop(0, coreCol);
    rg.addColorStop(0.32, glowCol);
    rg.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = rg;
    ctx.beginPath();
    ctx.arc(cx, cy, bloomR, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = coreCol;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = rimCol;
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.arc(cx - r * 0.24, cy - r * 0.24, r * 0.26, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  function drawGlowingDiamond(ctx, cx, cy, r, coreCol, glowCol, rimCol = "#FFE4E6", selected = true, pulse = 0) {
    if (r <= 0.5) return;
    ctx.save();
    const bloomR = r * ((selected ? 3.2 : 1.6) + pulse * 0.45);
    const rg = ctx.createRadialGradient(cx, cy, r * 0.2, cx, cy, bloomR);
    rg.addColorStop(0, coreCol);
    rg.addColorStop(0.32, glowCol);
    rg.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = rg;
    ctx.beginPath();
    ctx.arc(cx, cy, bloomR, 0, Math.PI * 2);
    ctx.fill();

    const dr = r * 1.18;
    ctx.beginPath();
    ctx.moveTo(cx, cy - dr);
    ctx.lineTo(cx + dr, cy);
    ctx.lineTo(cx, cy + dr);
    ctx.lineTo(cx - dr, cy);
    ctx.closePath();
    ctx.fillStyle = coreCol;
    ctx.fill();
    ctx.strokeStyle = rimCol;
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.arc(cx, cy - dr * 0.22, r * 0.22, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  /**
   * Enlarged, Formal, Zero-Diagonal-Streak Animated Focus Card
   * - Snappy spring glide-in (~0.75s) + border ripple + progressive leader line + pulsing beacon
   * - Graceful slide-out (~0.58s)
   * - Supports custom formula drawer, animated progress bars, and crisp large body lines
   */
  function drawAnimatedFocusCard(ctx, opts) {
    const {
      side = "right",
      y = 300,
      w = 434,
      h = 270,
      accent = "#2563EB",
      accentSoft = "rgba(37,99,235,0.12)",
      accentGlow = "rgba(37,99,235,0.26)",
      tag = "KEY CONCEPT",
      title = "",
      formulaRenderer = null,
      formulaText = null,
      bars = null,
      lines = null,
      targetPx = null,
      p = 0.5,
      globalT = 0,
      inStart = 0.14,
      inDur = 0.042,
      outStart = 0.94,
      outDur = 0.032,
      contentP = 1.0,
    } = opts;

    const rawIn = clamp((p - inStart) / inDur);
    const rawOut = clamp((p - outStart) / outDur);
    if (rawIn <= 0.001 || rawOut >= 0.999) return;

    const inEase = easeOutBack(rawIn);
    const inAlpha = easeOutCubic(rawIn);
    const outEase = easeInOutCubic(rawOut);
    const alpha = inAlpha * (1 - outEase);
    if (alpha <= 0.01) return;

    const baseX = side === "left" ? 24 : 1920 - 24 - w;
    const dir = side === "left" ? -1 : 1;
    const slideX = dir * ((1 - inEase) * 68 + outEase * 52);
    const scale = lerp(0.91, 1.0, clamp(inEase, 0, 1.04)) * lerp(1.0, 0.94, outEase);

    const cx = baseX + w * 0.5 + slideX;
    const cy = y + h * 0.5;
    const cardX = baseX + slideX;

    // 1. Progressive dashed leader line + pulsing target beacon
    const lineProg =
      easeOutCubic(clamp((p - (inStart + inDur * 0.35)) / (inDur * 0.85))) *
      (1 - easeOutCubic(clamp((p - (outStart - 0.008)) / (outDur * 0.75))));
    if (targetPx && lineProg > 0.01) {
      const sx = side === "left" ? cardX + w - 2 : cardX + 2;
      const sy = y + h * 0.44;
      const midX = side === "left" ? sx + 32 : sx - 32;
      const d1 = Math.hypot(midX - sx, 0);
      const d2 = Math.hypot(targetPx.x - midX, targetPx.y - sy);
      const curLen = (d1 + d2) * lineProg;

      ctx.save();
      ctx.globalAlpha = 0.88 * alpha;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2.6;
      ctx.setLineDash([7, 5]);
      ctx.lineDashOffset = -globalT * 26;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      if (curLen <= d1) {
        ctx.lineTo(lerp(sx, midX, curLen / Math.max(d1, 1)), sy);
      } else {
        ctx.lineTo(midX, sy);
        const f2 = (curLen - d1) / Math.max(d2, 1);
        ctx.lineTo(lerp(midX, targetPx.x, f2), lerp(sy, targetPx.y, f2));
      }
      ctx.stroke();

      if (lineProg > 0.85) {
        const bp = (lineProg - 0.85) / 0.15;
        const ringPulse = (globalT * 1.4) % 1;
        ctx.setLineDash([]);
        ctx.strokeStyle = accent;
        ctx.lineWidth = 2.4;
        ctx.globalAlpha = 0.65 * (1 - ringPulse) * bp * alpha;
        ctx.beginPath();
        ctx.arc(targetPx.x, targetPx.y, 8 + ringPulse * 24, 0, Math.PI * 2);
        ctx.stroke();

        ctx.globalAlpha = 0.34 * bp * alpha;
        ctx.fillStyle = accent;
        ctx.beginPath();
        ctx.arc(targetPx.x, targetPx.y, 15, 0, Math.PI * 2);
        ctx.fill();

        ctx.globalAlpha = bp * alpha;
        ctx.beginPath();
        ctx.arc(targetPx.x, targetPx.y, 6.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      ctx.restore();
    }

    // 2. Pure matte white card body (ZERO diagonal streak!)
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(cx, cy);
    ctx.scale(scale, scale);
    ctx.translate(-w * 0.5, -h * 0.5);

    const ripP = clamp((p - (inStart + inDur * 0.4)) / 0.048);
    if (ripP > 0 && ripP < 1 && rawOut < 0.05) {
      const exp = easeOutCubic(ripP) * 20;
      ctx.save();
      ctx.globalAlpha = 0.52 * (1 - ripP) * alpha;
      roundRect(ctx, -exp, -exp, w + exp * 2, h + exp * 2, 24 + exp * 0.5);
      ctx.strokeStyle = accent;
      ctx.lineWidth = 3.2 * (1 - ripP * 0.5);
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.shadowColor = accentGlow;
    ctx.shadowBlur = 36;
    ctx.shadowOffsetY = 12;
    roundRect(ctx, 0, 0, w, h, 24);
    ctx.fillStyle = "#FFFFFF";
    ctx.fill();
    ctx.restore();

    roundRect(ctx, 0, 0, w, h, 24);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    roundRect(ctx, 10, 22, 6, h - 44, 3);
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.85 * alpha;
    ctx.fill();
    ctx.globalAlpha = alpha;

    const x0 = 32;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const cueText = `重点提示 · ${tag}`;
    ctx.font = '700 15px "NotoSC", sans-serif';
    const pillW = ctx.measureText(cueText).width + 40;
    roundRect(ctx, x0, 22, pillW, 30, 15);
    ctx.fillStyle = accentSoft;
    ctx.fill();

    const dotPulse = 0.5 + 0.5 * Math.sin(globalT * 6.0);
    ctx.fillStyle = accent;
    ctx.globalAlpha = (0.35 + 0.35 * dotPulse) * alpha;
    ctx.beginPath();
    ctx.arc(x0 + 16, 37, 6.8 + dotPulse * 2.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.arc(x0 + 16, 37, 4.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillText(cueText, x0 + 28, 37);

    ctx.fillStyle = PALETTE.wbInk;
    ctx.font = '800 28px "NotoSC", sans-serif';
    ctx.fillText(title, x0, 84);

    let curY = 132;
    if (formulaRenderer) {
      roundRect(ctx, x0 - 2, curY - 16, w - x0 - 22, 72, 14);
      ctx.fillStyle = "#F8FAFC";
      ctx.fill();
      ctx.strokeStyle = "rgba(15,23,42,0.10)";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      formulaRenderer(ctx, x0, curY, w);
      curY += 86;
    } else if (formulaText) {
      roundRect(ctx, x0 - 2, curY - 16, w - x0 - 22, 70, 14);
      ctx.fillStyle = "#F8FAFC";
      ctx.fill();
      ctx.strokeStyle = "rgba(15,23,42,0.10)";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.fillStyle = PALETTE.wbInk;
      ctx.font = 'italic 26px "MathItalic", serif';
      ctx.textAlign = "center";
      ctx.fillText(formulaText, x0 + (w - x0 - 24) * 0.5, curY + 19);
      ctx.textAlign = "left";
      curY += 84;
    }

    if (bars) {
      bars.forEach((b, bi) => {
        const bp = easeOutCubic(clamp((contentP - bi * 0.14) / 0.65));
        ctx.fillStyle = b.col;
        ctx.font = '700 19.5px "NotoSC", sans-serif';
        ctx.fillText(b.lbl, x0, curY);
        ctx.textAlign = "right";
        ctx.fillText(b.val, w - 26, curY);
        ctx.textAlign = "left";

        const barW = w - x0 - 26;
        roundRect(ctx, x0, curY + 18, barW, 15, 7.5);
        ctx.fillStyle = "#E2E8F0";
        ctx.fill();
        roundRect(ctx, x0, curY + 18, Math.max(16, barW * b.frac * bp), 15, 7.5);
        ctx.fillStyle = b.col;
        ctx.fill();
        curY += 54;
      });
    }

    if (lines) {
      ctx.fillStyle = PALETTE.wbSlate;
      ctx.font = '500 20px "NotoSC", sans-serif';
      lines.forEach((ln, li) => {
        const lp = easeOutCubic(clamp((contentP - li * 0.12) / 0.45));
        ctx.save();
        ctx.globalAlpha = alpha * lp;
        ctx.fillText(ln, x0, curY + (1 - lp) * 8);
        ctx.restore();
        curY += 34;
      });
    }

    ctx.restore();
  }

  // Silky 3-layer vector Marching Squares contour renderer for any 2D scalar field
  function drawMarchingSquaresContour(ctx, fld, GW, GH, plotRect, opacity = 1.0, level = 0.5) {
    const segs = [];
    const sx = plotRect.w / GW,
      sy = plotRect.h / GH;
    function interp(a, b, va, vb) {
      const den = vb - va;
      const t = Math.abs(den) < 1e-6 ? 0.5 : (level - va) / den;
      return a + clamp(t) * (b - a);
    }
    for (let y = 0; y < GH - 1; y++) {
      for (let x = 0; x < GW - 1; x++) {
        const v0 = fld[y * GW + x];
        const v1 = fld[y * GW + x + 1];
        const v2 = fld[(y + 1) * GW + x + 1];
        const v3 = fld[(y + 1) * GW + x];
        const b0 = v0 >= level ? 1 : 0,
          b1 = v1 >= level ? 1 : 0,
          b2 = v2 >= level ? 1 : 0,
          b3 = v3 >= level ? 1 : 0;
        const code = (b0 << 3) | (b1 << 2) | (b2 << 1) | b3;
        if (code === 0 || code === 15) continue;
        const x0 = plotRect.x0 + (x + 0.5) * sx,
          x1 = plotRect.x0 + (x + 1.5) * sx;
        const y0 = plotRect.y0 + (y + 0.5) * sy,
          y1 = plotRect.y0 + (y + 1.5) * sy;
        const pts = [];
        if (b0 !== b1) pts.push([interp(x0, x1, v0, v1), y0]);
        if (b1 !== b2) pts.push([x1, interp(y0, y1, v1, v2)]);
        if (b2 !== b3) pts.push([interp(x0, x1, v3, v2), y1]);
        if (b3 !== b0) pts.push([x0, interp(y0, y1, v0, v3)]);
        if (pts.length === 2) segs.push([pts[0], pts[1]]);
        else if (pts.length === 4) {
          segs.push([pts[0], pts[1]]);
          segs.push([pts[2], pts[3]]);
        }
      }
    }

    const layers = [
      { col: `rgba(226,232,240,${0.22 * opacity})`, lw: 11 },
      { col: `rgba(248,250,252,${0.54 * opacity})`, lw: 4.5 },
      { col: `rgba(255,255,255,${0.98 * opacity})`, lw: 2.3 },
    ];
    layers.forEach((ly) => {
      ctx.strokeStyle = ly.col;
      ctx.lineWidth = ly.lw;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let i = 0; i < segs.length; i++) {
        ctx.moveTo(segs[i][0][0], segs[i][0][1]);
        ctx.lineTo(segs[i][1][0], segs[i][1][1]);
      }
      ctx.stroke();
    });
  }

  window.AnimKit = {
    WIN,
    PLOT,
    PALETTE,
    clamp,
    lerp,
    easeOutCubic,
    easeInOutCubic,
    easeOutBack,
    roundRect,
    drawWhiteboardHeader,
    beginCinemaWindow,
    endCinemaWindow,
    CoordPlane,
    drawGlowingCircle,
    drawGlowingDiamond,
    drawAnimatedFocusCard,
    drawMarchingSquaresContour,
  };
})();
