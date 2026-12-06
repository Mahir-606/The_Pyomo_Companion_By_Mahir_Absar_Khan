"""Inline SVG / HTML figures and cover art for the book."""
import math, random


def fig_feasible():
    W, H, ml, mb, mt, mr = 560, 380, 54, 44, 18, 20
    X0, X1, Y0, Y1 = 0, 62, 0, 104
    sx = lambda x: ml + (x - X0) / (X1 - X0) * (W - ml - mr)
    sy = lambda y: H - mb - (y - Y0) / (Y1 - Y0) * (H - mb - mt)
    poly = [(0, 0), (50, 0), (30, 40), (0, 80)]
    pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in poly)
    out = [f'<svg viewBox="0 0 {W} {H}" class="figsvg" role="img" aria-label="Feasible region of the furniture problem with objective contours and the optimal corner at 30 tables and 40 chairs">']
    for x in range(0, 61, 10):
        out.append(f'<line x1="{sx(x)}" y1="{sy(0)}" x2="{sx(x)}" y2="{sy(100)}" class="grid"/>'
                   f'<text x="{sx(x)}" y="{sy(0)+18}" class="tick" text-anchor="middle">{x}</text>')
    for y in range(0, 101, 20):
        out.append(f'<line x1="{sx(0)}" y1="{sy(y)}" x2="{sx(60)}" y2="{sy(y)}" class="grid"/>'
                   f'<text x="{sx(0)-8}" y="{sy(y)+4}" class="tick" text-anchor="end">{y}</text>')
    out.append(f'<polygon points="{pts}" class="region"/>')
    out.append(f'<line x1="{sx(0)}" y1="{sy(80)}" x2="{sx(60)}" y2="{sy(0)}" class="cons"/>')
    out.append(f'<line x1="{sx(0)}" y1="{sy(100)}" x2="{sx(50)}" y2="{sy(0)}" class="cons"/>')
    for k, cls in [(1500, "contour"), (2800, "contour"), (4100, "contour opt")]:
        x_a, y_a = 0, k / 50
        x_b, y_b = min(60, k / 70), k / 50 - 70 / 50 * min(60, k / 70)
        out.append(f'<line x1="{sx(x_a)}" y1="{sy(y_a)}" x2="{sx(x_b)}" y2="{sy(y_b)}" class="{cls}"/>')
    out.append(f'<text x="{sx(7)}" y="{sy(97)}" class="lab">2x + y ≤ 100</text>')
    out.append(f'<text x="{sx(37)}" y="{sy(34)-14}" class="lab">4x + 3y ≤ 240</text>')
    out.append(f'<text x="{sx(4)}" y="{sy(20)}" class="lab strong">feasible region</text>')
    out.append(f'<line x1="{sx(21)}" y1="{sy(54)}" x2="{sx(33)}" y2="{sy(66)}" stroke="var(--pink)" stroke-width="1.2"/>')
    out.append(f'<text x="{sx(33)+4}" y="{sy(66)}" class="lab accent">best profit line: 70x + 50y = 4,100</text>')
    out.append(f'<circle cx="{sx(30)}" cy="{sy(40)}" r="7" class="optpt"/>')
    out.append(f'<text x="{sx(30)+12}" y="{sy(40)-10}" class="lab accent strong">optimum (30, 40)</text>')
    out.append(f'<text x="{(sx(0)+sx(60))/2}" y="{H-6}" class="axis" text-anchor="middle">x = tables</text>')
    out.append(f'<text x="14" y="{(sy(0)+sy(100))/2}" class="axis" text-anchor="middle" transform="rotate(-90 14 {(sy(0)+sy(100))/2})">y = chairs</text>')
    out.append("</svg>")
    return '<figure class="fig-inline">' + "".join(out) + '<figcaption>The furniture problem (Example E01). Dashed lines join points of equal profit. The best feasible point is the corner where both resource constraints bind.</figcaption></figure>'


def fig_lifecycle():
    steps = [("1", "Create", "pyo.ConcreteModel()"), ("2", "Variables", "pyo.Var(...)"),
             ("3", "Objective", "pyo.Objective(...)"), ("4", "Constraints", "pyo.Constraint(...)"),
             ("5", "Solve & read", "SolverFactory(...).solve()\npyo.value(...)")]
    cards = "".join(f'<div class="lc-step"><span class="lc-n">{n}</span><b>{t}</b><code>{c.replace(chr(10), "<br>")}</code></div>' for n, t, c in steps)
    return f'<figure class="lifecycle"><div class="lc-row">{cards}</div><figcaption>The five steps shared by every Pyomo model in this book.</figcaption></figure>'


def cover_art():
    """Polytope with objective contours and a simplex path, for the front cover."""
    W, H = 400, 330
    poly = [(48, 300), (205, 318), (338, 268), (372, 160), (318, 70), (190, 52), (80, 112), (30, 210)]
    c = (0.55, -1.0)                                      # improving direction (up-right on screen)
    score = lambda p: c[0] * p[0] + c[1] * p[1]
    best = max(range(len(poly)), key=lambda i: score(poly[i]))
    start = min(range(len(poly)), key=lambda i: score(poly[i]))
    n = len(poly)
    def walk(step):
        path, i = [start], start
        while i != best:
            i = (i + step) % n
            path.append(i)
        return path
    p1, p2 = walk(1), walk(-1)
    path = p1 if len(p1) <= len(p2) else p2
    out = [f'<svg viewBox="0 0 {W} {H}" class="cover-art" aria-hidden="true" preserveAspectRatio="xMidYMax meet">',
           '<defs><linearGradient id="cg" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#9fd3e6" stop-opacity=".10"/>'
           '<stop offset="1" stop-color="#dff1f7" stop-opacity=".32"/></linearGradient>'
           '<radialGradient id="glow"><stop offset="0" stop-color="#ff2e7e" stop-opacity=".55"/><stop offset="1" stop-color="#ff2e7e" stop-opacity="0"/></radialGradient></defs>']
    nx, ny = c[0], c[1]
    norm = math.hypot(nx, ny)
    ux, uy = -ny / norm, nx / norm
    smin = min(score(p) for p in poly) - 120
    smax = score(poly[best])
    k = 0
    s = smax
    while s > smin:
        cx_, cy_ = nx / norm**2 * s, ny / norm**2 * s
        x1, y1 = cx_ - ux * 900, cy_ - uy * 900
        x2, y2 = cx_ + ux * 900, cy_ + uy * 900
        op = 0.55 if k == 0 else max(0.08, 0.32 - k * 0.025)
        col = "#ff2e7e" if k == 0 else "#dff1f7"
        dash = "" if k == 0 else ' stroke-dasharray="2 6"'
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-opacity="{op:.2f}" stroke-width="{1.4 if k == 0 else 1}"{dash}/>')
        s -= 26
        k += 1
    pts = " ".join(f"{x},{y}" for x, y in poly)
    out.append(f'<polygon points="{pts}" fill="url(#cg)" stroke="#dff1f7" stroke-opacity=".75" stroke-width="1.6" stroke-linejoin="round"/>')
    rnd = random.Random(4)
    for _ in range(26):
        x, y = rnd.uniform(60, 340), rnd.uniform(80, 300)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.3" fill="#dff1f7" fill-opacity=".35"/>')
    for x, y in poly:
        out.append(f'<circle cx="{x}" cy="{y}" r="3.2" fill="#06222e" stroke="#dff1f7" stroke-width="1.4"/>')
    d = " ".join(("M" if j == 0 else "L") + f"{poly[i][0]},{poly[i][1]}" for j, i in enumerate(path))
    out.append(f'<path d="{d}" fill="none" stroke="#ff2e7e" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
    for i in path[:-1]:
        out.append(f'<circle cx="{poly[i][0]}" cy="{poly[i][1]}" r="4.2" fill="#ff2e7e"/>')
    bx, by = poly[best]
    out.append(f'<circle cx="{bx}" cy="{by}" r="34" fill="url(#glow)"/><circle cx="{bx}" cy="{by}" r="8" fill="#ff2e7e" stroke="#fff" stroke-width="2"/>')
    out.append("</svg>")
    return "".join(out)


def bb_tree_art():
    """Branch-and-bound tree for the back cover."""
    W, H = 400, 190
    levels = 4
    out = [f'<svg viewBox="0 0 {W} {H}" class="bb-art" aria-hidden="true" preserveAspectRatio="xMidYMax meet">']
    nodes = {}
    pruned = {(2, 0), (3, 2), (3, 3), (2, 3)}
    incumbent = (3, 5)
    for lv in range(levels):
        count = 2 ** lv
        for k in range(count):
            x = W * (k + 0.5) / count
            y = 22 + lv * 50
            nodes[(lv, k)] = (x, y)
    def alive(lv, k):
        for d in range(lv, -1, -1):
            if (d, k >> (lv - d)) in pruned and d < lv:
                return False
        return True
    for (lv, k), (x, y) in nodes.items():
        if lv == 0 or not alive(lv, k):
            continue
        px, py = nodes[(lv - 1, k // 2)]
        op = 0.25 if (lv, k) in pruned else 0.7
        out.append(f'<line x1="{px}" y1="{py}" x2="{x}" y2="{y}" stroke="#dff1f7" stroke-opacity="{op}" stroke-width="1.3"/>')
    for (lv, k), (x, y) in nodes.items():
        if not alive(lv, k):
            continue
        if (lv, k) == incumbent:
            out.append(f'<circle cx="{x}" cy="{y}" r="9" fill="#ff2e7e" stroke="#fff" stroke-width="2"/>')
        elif (lv, k) in pruned:
            out.append(f'<circle cx="{x}" cy="{y}" r="6" fill="none" stroke="#dff1f7" stroke-opacity=".35" stroke-width="1.3"/>'
                       f'<path d="M{x-4},{y-4}L{x+4},{y+4}M{x+4},{y-4}L{x-4},{y+4}" stroke="#dff1f7" stroke-opacity=".45" stroke-width="1.3"/>')
        else:
            out.append(f'<circle cx="{x}" cy="{y}" r="6.5" fill="#06222e" stroke="#dff1f7" stroke-width="1.6"/>')
    out.append("</svg>")
    return "".join(out)
