"""Slide figure for the D9 dynamics results (MNIST-CIFAR, 3 seeds, common E20 schedule).

    python dominoes/make_slide_figures.py

Reads only results/dominoes_dynamics/e20/dynamics_summary.csv and dynamics_t90.csv (outputs of
plot_dynamics.py --epochs e20). Writes results/dominoes_dynamics/slides/:
  dynamics_slide.svg        the drawing only (lines, bands, grid, markers; no text: the Slides deck format does
                            not load fonts inside an SVG)
  dynamics_slide_fig.html   the slide fragment: the SVG inline plus every label as a pinned <p> in the deck's font
Figure box: 1200 x 666 px at left 656, top 284 of the 1920 x 1080 slide (the deck's .fig box).
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DYN = os.path.join(ROOT, "results", "dominoes_dynamics")
OUTD = os.path.join(DYN, "slides")

W, H = 1200, 666
INK, MUTED, GRID = "#23232A", "#5F6570", "#E3E5E9"
# (variant, corr, label, line colour, label colour, dashed): one blue ramp for correlation strength,
# grey dashed for the no-shortcut Core-Only reference (the deck's "Optimal" style)
SET = [("coreonly", 0.95, "Core-Only", "#8A8F98", "#5F6570", True),
       ("original", 0.95, "95%", "#6FA3E0", "#3F7CC4", False),
       ("original", 0.99, "99%", "#2F6DB8", "#2F6DB8", False),
       ("original", 1.00, "100%", "#00274C", "#00274C", False)]
EMAX = 500.0
Y0, Y1 = 150, 560                                   # plot top / bottom (px) for 100 / 0 %
PANELS = {"dec": (110, 600), "orig": (850, 1040)}   # x range of each plot area
XT = {"dec": (0, 20, 100, 250, 500), "orig": (0, 100, 500)}


def xs(e, p):
    a, b = PANELS[p]
    return a + (b - a) * np.sqrt(np.asarray(e, float) / EMAX)


def ys(v):
    return Y1 - (Y1 - Y0) * np.asarray(v, float) / 100.0


def path(x, y):
    return "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))


def spread(vals, gap):
    order = np.argsort(vals)
    out = np.array(vals, float)
    for i in range(1, len(order)):
        if out[order[i]] - out[order[i - 1]] < gap:
            out[order[i]] = out[order[i - 1]] + gap
    return out


def build():
    s = pd.read_csv(os.path.join(DYN, "e20", "dynamics_summary.csv"))
    s = s[s.pair == "mnist-cifar"]
    t = pd.read_csv(os.path.join(DYN, "e20", "dynamics_t90.csv"))
    t = t[t.pair == "mnist-cifar"]

    def curve(variant, corr, metric):
        c = s[(s.variant == variant) & np.isclose(s["corr"], corr) & (s.metric == metric)].sort_values("epoch")
        return c.epoch.to_numpy(), 100 * c.wga_mean.to_numpy(), 100 * c.wga_std.fillna(0).to_numpy()

    g = []        # svg drawing
    labs = []     # (panel, left, top, width, text, size, colour, weight, align)
    for p, (a, b) in PANELS.items():
        for v in (0, 25, 50, 75, 100):
            chance = v == 50 and p == "dec"
            g.append(f'<line x1="{a}" x2="{b}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="{"#9AA0A8" if chance else GRID}" '
                     f'stroke-width="2"{" stroke-dasharray=\"8 6\"" if chance else ""}/>')
            labs.append((p, a - 76, ys(v) - 16, 60, str(v), 24, MUTED, 400, "right"))
        for e in XT[p]:
            g.append(f'<line x1="{xs(e, p):.1f}" x2="{xs(e, p):.1f}" y1="{Y1}" y2="{Y1 + 8}" stroke="#8A8F98" stroke-width="2"/>')
            labs.append((p, xs(e, p) - 40, Y1 + 12, 80, str(e), 24, MUTED, 400, "center"))
    labs += [("dec", 110, 0, 480, "Decoded (DFR)", 30, INK, 700, "left"),
             ("dec", 110, 40, 480, "core information in the features", 26, MUTED, 400, "left"),
             ("orig", 850, 0, 340, "Original (ERM)", 30, INK, 700, "left"),
             ("orig", 850, 40, 340, "what the model uses", 26, MUTED, 400, "left"),
             ("dec", 118, ys(50) - 34, 120, "chance", 24, MUTED, 400, "left"),
             ("dec", 110, 612, 600, "Training epoch (square-root scale)", 26, INK, 400, "left")]
    ends = {"dec": [], "orig": []}
    for variant, corr, label, col, lcol, dashed in SET:
        dm, om = ("optimal_decoded", "optimal") if variant == "coreonly" else ("decoded", "original")
        for p, m in (("dec", dm), ("orig", om)):
            e, mu, sd = curve(variant, corr, m)
            x = xs(e, p)
            band = (path(x, ys(np.minimum(mu + sd, 100))) + " L" +
                    " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(x[::-1], ys(np.maximum(mu - sd, 0))[::-1])) + " Z")
            g.append(f'<path d="{band}" fill="{col}" fill-opacity="0.16" stroke="none"/>')
            g.append(f'<path d="{path(x, ys(mu))}" fill="none" stroke="{col}" stroke-width="4" stroke-linejoin="round" '
                     f'stroke-linecap="round"{" stroke-dasharray=\"12 8\"" if dashed else ""}/>')
            ends[p].append((label, lcol, mu[-1]))
            if p == "dec" and corr < 1:
                t90 = t[(t.variant == variant) & np.isclose(t["corr"], corr)].t90.mean()
                g.append(f'<circle cx="{xs(t90, p):.1f}" cy="{ys(np.interp(t90, e, mu)):.1f}" r="10" fill="{col}" '
                         f'stroke="#FFFFFF" stroke-width="3"/>')
    for p in ("dec", "orig"):
        lab = ends[p]
        if p == "orig":   # 99% and 100% both sit at ~0: one shared label
            lo = [v for l, _, v in lab if l in ("99%", "100%")]
            lab = [l for l in lab if l[0] not in ("99%", "100%")] + [("99%, 100%", "#2F6DB8", max(lo))]
        yy = spread([ys(v) for _, _, v in lab], 32)
        for (label, col, v), y in zip(lab, yy):
            labs.append((p, PANELS[p][1] + 12, y - 16, 170 if p == "orig" else 220,
                         f'{label} <b>{v:.1f}</b>', 24, col, 400, "left"))
    svg = (f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg" '
           'aria-label="Two line charts over 500 training epochs, MNIST-CIFAR, mean of 3 seeds with one-standard-deviation '
           'bands. Left, decoded worst-group accuracy: Core-Only rises from 62 to 93 percent, 95 percent correlation from 58 '
           'to 90, 99 percent from 60 to 87, and 100 percent stays near 59 and ends at 56; dots mark the epoch reaching 90 '
           'percent of the final gain, about 13, 53 and 260. Right, the model&#39;s own worst-group accuracy: Core-Only 92, '
           '95 percent 55, 99 and 100 percent about 0.">\n' + "\n".join(g) + "\n</svg>")
    return svg, labs


def p_html(l, dx=0):
    p, left, top, width, txt, size, col, weight, align = l
    w = ' font-weight:700;' if weight == 700 else ""
    return (f'<p style="position:absolute; left:{left - dx:.0f}px; top:{top:.0f}px; width:{width}px; margin:0; '
            f'font-size:{size}px; line-height:{int(size * 1.25)}px;{w} color:{col}; text-align:{align}">{txt}</p>')


def main():
    os.makedirs(OUTD, exist_ok=True)
    svg, labs = build()
    with open(os.path.join(OUTD, "dynamics_slide.svg"), "w") as f:
        f.write(svg)
    box = 'position:absolute; left:656px; top:284px; width:1200px; height:666px'
    ytitle = ('<p style="position:absolute; left:-190px; top:338px; width:420px; margin:0; font-size:26px; '
              'line-height:32px; color:#23232A; text-align:center; transform:rotate(-90deg)">'
              'Worst-group test accuracy (%)</p>')
    left = [p_html(l) for l in labs if l[0] == "dec"]
    right = [p_html(l) for l in labs if l[0] == "orig"]
    html = (f'<div style="{box}">\n{svg}\n' + "\n".join(left) + "\n" + ytitle + "\n</div>\n"
            f'<div style="{box}">\n' + "\n".join(right) + "\n</div>")
    with open(os.path.join(OUTD, "dynamics_slide_fig.html"), "w") as f:
        f.write(html)
    print(f"svg {len(svg.encode())} bytes; left labels {len(left) + 2} pinned, right {len(right)} pinned")


if __name__ == "__main__":
    main()
