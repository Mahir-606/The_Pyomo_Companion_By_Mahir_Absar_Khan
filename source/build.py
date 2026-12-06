"""Build the Pyomo Companion web book into build/index.html."""
import glob, hashlib, html, json, os, re, subprocess, sys, datetime
import markdown
from markdown.extensions.toc import slugify as md_slugify
from pygments import highlight
from pygments.lexers import PythonLexer, BashLexer, TextLexer
from pygments.formatters import HtmlFormatter

import runner
import figures

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "build", "index.html")
SNIP_CACHE = os.path.join(ROOT, "build", "snippets.json")
TITLE = "The Pyomo Companion"
SUBTITLE = "Optimization modeling in Python, from first model to research code"
AUTHOR = "Mahir Absar Khan"
LEVEL = {"e": ("Easy", "easy"), "m": ("Medium", "medium"), "h": ("Hard", "hard"), "r": ("Research", "research")}
esc = html.escape

# ---------------------------------------------------------------- utilities
PREFIX = [""]


def slugify(value, sep):
    return f"{PREFIX[0]}-{md_slugify(value, sep)}" if PREFIX[0] else md_slugify(value, sep)


FMT = HtmlFormatter(nowrap=True)
PY, SH, TX = PythonLexer(), BashLexer(), TextLexer()


def hl(code, lexer=PY):
    return highlight(code, lexer, FMT).rstrip("\n")


def inline_md(text):
    """Tiny inline markdown for annotation notes: `code`, **bold**, *em*."""
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            out.append(f"<code>{esc(p[1:-1])}</code>")
        else:
            s = esc(p, quote=False)
            s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
            s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)
            out.append(s)
    return "".join(out)


def load_snips():
    return json.load(open(SNIP_CACHE)) if os.path.exists(SNIP_CACHE) else {}


SNIPS = load_snips()


def run_snippet(code):
    h = hashlib.sha1(code.encode()).hexdigest()
    if h in SNIPS:
        return SNIPS[h]
    d = os.path.join(ROOT, "build", "run", "_snip")
    os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, "s.py")
    open(fn, "w").write(code)
    env = dict(os.environ, PATH=os.path.expanduser("~/.idaes/bin") + ":" + os.environ["PATH"], PYTHONWARNINGS="ignore")
    p = subprocess.run([sys.executable, fn], cwd=d, capture_output=True, text=True, timeout=300, env=env)
    out = p.stdout
    if p.returncode:
        print("SNIPPET FAILED:\n", code, "\n", p.stderr[-1500:])
        out += "\n[error]\n" + p.stderr[-800:]
    lines, skip = [], False
    for ln in out.splitlines():
        if ln.startswith("WARNING"):
            skip = True
            continue
        if skip and ln.startswith((" ", "\t")):
            continue
        skip = False
        lines.append(ln)
    res = {"out": "\n".join(lines).rstrip(), "rc": p.returncode}
    SNIPS[h] = res
    return res


COPY_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>'


def code_block(code, lang="python", show_out=None):
    lexer = {"python": PY, "bash": SH}.get(lang, TX)
    body = hl(code.rstrip("\n"), lexer)
    label = {"python": "Python", "bash": "Terminal", "text": "Text"}.get(lang, lang.title())
    h = f'<div class="cb"><div class="cb-bar"><span>{label}</span><button class="copy" type="button" data-copy>{COPY_ICON}<span>Copy</span></button></div><pre><code>{body}</code></pre><textarea class="src" hidden>{esc(code.rstrip())}</textarea></div>'
    if show_out is not None:
        h += f'<div class="out small"><div class="out-bar">Output</div><pre>{esc(show_out) or "(no output)"}</pre></div>'
    return h


def model_block(text):
    return f'<div class="model"><div class="model-label">Model</div><pre>{esc(text.rstrip())}</pre></div>'


FENCE = re.compile(r"^```([\w-]*)[ \t]*([\w -]*)\n(.*?)^```[ \t]*$", re.M | re.S)


def render_md(text, prefix):
    store = []

    def repl(mo):
        lang, flags, code = mo.group(1) or "text", mo.group(2).split(), mo.group(3)
        if lang == "model":
            htm = model_block(code)
        elif lang == "python" and ("show" in flags or "run" in flags):
            res = run_snippet(code)
            htm = code_block(code, "python", res["out"] if "show" in flags else None)
        else:
            htm = code_block(code, lang)
        store.append(htm)
        return f"\n\n<!--PH{len(store) - 1}-->\n\n"

    text = FENCE.sub(repl, text)
    text = re.sub(r"\[\[fig:(\w+)\]\]", lambda mo: f"\n\n<!--FIG:{mo.group(1)}-->\n\n", text)
    PREFIX[0] = prefix
    md = markdown.Markdown(extensions=["tables", "attr_list", "md_in_html", "admonition", "sane_lists",
                                       "toc"], extension_configs={"toc": {"slugify": slugify, "toc_depth": "2-4"}})
    out = md.convert(text)
    PREFIX[0] = ""
    out = re.sub(r"<!--PH(\d+)-->", lambda mo: store[int(mo.group(1))], out)
    figs = {"feasible": figures.fig_feasible, "lifecycle": figures.fig_lifecycle}
    out = re.sub(r"<!--FIG:(\w+)-->", lambda mo: figs[mo.group(1)](), out)
    out = re.sub(r"<table>", '<div class="tbl"><table>', out).replace("</table>", "</table></div>")
    return out


def headings(htm, levels=("h2", "h3")):
    res = []
    for mo in re.finditer(r"<(h[234]) id=\"([^\"]+)\">(.*?)</\1>", htm):
        if mo.group(1) in levels:
            res.append((mo.group(1), mo.group(2), re.sub(r"<[^>]+>", "", mo.group(3))))
    return res


# ---------------------------------------------------------------- content loading
def load_chapters():
    units = []
    for fn in sorted(glob.glob(os.path.join(ROOT, "chapters", "*.md"))):
        for block in open(fn, encoding="utf-8").read().split("\n===\n"):
            head, body = block.split("\n---\n", 1)
            meta = {}
            for ln in head.strip().splitlines():
                k, v = ln.split(":", 1)
                meta[k.strip()] = v.strip()
            meta["body"] = body
            units.append(meta)
    return {u["id"]: u for u in units}


def load_examples():
    cache = runner.load_cache()
    exs = {}
    for name in ["easy", "medium", "hard", "research"]:
        for ex in runner.parse_file(os.path.join(ROOT, "examples", name + ".md")):
            r = runner.run_example(ex, cache)
            if r["rc"] != 0:
                print("EXAMPLE FAILED", ex["id"], r["out"][-500:])
            ex["result"] = r
            exs[ex["id"]] = ex
    runner.save_cache(cache)
    return exs


# ---------------------------------------------------------------- example rendering
def annotated(ex):
    rows = []
    n = 0
    lines = ex["annotated"]
    while lines and not lines[-1][0].strip():
        lines = lines[:-1]
    for code, note in lines:
        n += 1
        codehtml = hl(code) if code.strip() else "&#8203;"
        cls = "r" + (" has" if note else "") + ("" if code.strip() else " blank")
        rows.append(f'<div class="{cls}"><span class="ln">{n}</span><code class="cl">{codehtml}</code>'
                    f'<span class="ex">{inline_md(note)}</span></div>')
    clean = runner.clean_code(lines)
    plain = hl(clean.rstrip("\n"))
    return (f'<div class="ca" data-view="ann"><div class="ca-bar"><span class="ca-title">{ex["id"].upper()}.py · {n} lines</span>'
            f'<div class="ca-tools"><div class="seg" role="group" aria-label="Code view">'
            f'<button type="button" class="on" data-view-btn="ann">Explained</button><button type="button" data-view-btn="plain">Plain code</button></div>'
            f'<button class="copy" type="button" data-copy>{COPY_ICON}<span>Copy code</span></button></div></div>'
            f'<div class="ca-head-row" aria-hidden="true"><span></span><span>Code</span><span>What this line does</span></div>'
            f'<div class="ca-rows">{"".join(rows)}</div>'
            f'<pre class="plain"><code>{plain}</code></pre><textarea class="src" hidden>{esc(clean)}</textarea></div>')


SYN_MAP = {}


def concept_chips(concepts):
    chips = []
    for c in [x.strip() for x in concepts.split(",") if x.strip()]:
        key = c.lower()
        target = None
        for name, sid in SYN_MAP.items():
            if key == name or key.startswith(name + " ") or key.startswith(name + "("):
                target = sid
                break
        chips.append(f'<a class="chip" href="#{target}">{esc(c)}</a>' if target else f'<span class="chip">{esc(c)}</span>')
    return "".join(chips)


def split_venue(t):
    mo = re.search(r"\s*\(([^()]*\d{4})\)\s*$", t)
    return (t[:mo.start()], mo.group(1)) if mo else (t, "")


def render_example(ex):
    lvl, cls = LEVEL[ex["id"][0]]
    eid = ex["id"]
    title, venue = split_venue(ex["title"])
    parts = [f'<article class="example unit" id="{eid}" data-title="{eid.upper()} · {esc(ex["title"])}">',
             f'<header class="ex-head"><div class="ex-meta"><span class="badge {cls}">{lvl}</span><span class="ex-id">Example {eid.upper()}</span>'
             + (f'<span class="ex-venue">Based on {esc(venue)}</span>' if venue else "") + '</div>'
             f'<h2 class="ex-title">{esc(title)}</h2><p class="ex-sum">{esc(ex["summary"])}</p>'
             f'<div class="chips"><span class="chips-label">You will use</span>{concept_chips(ex["concepts"])}</div></header>']
    secs = dict(ex["sections"])
    order = ["The paper", "Problem", "Mathematical model", "Code", "Understanding the result", "Try it yourself"]
    for name in order:
        if name not in secs:
            continue
        sid = f'{eid}-{md_slugify(name, "-")}'
        if name == "Code":
            parts.append(f'<section class="ex-sec" id="{sid}"><h3>Code</h3>{annotated(ex)}</section>')
            r = ex["result"]
            figs = "".join(f'<figure class="plate"><img loading="lazy" alt="Figure produced by Example {eid.upper()}" src="data:image/png;base64,{b}"><figcaption>Figure saved by the program above.</figcaption></figure>' for b in r["figs"])
            parts.append(f'<section class="ex-sec" id="{eid}-output"><h3>Output</h3><div class="out"><div class="out-bar">Real output from running {eid.upper()}.py</div><pre>{esc(r["out"])}</pre></div>{figs}</section>')
            continue
        body = render_md(secs[name], sid)
        if name == "The paper":
            cite = f'<p class="cite">{esc(ex.get("paper", ""))}' + (f' <a href="{esc(ex["link"])}">Link to paper</a>' if ex.get("link") else "") + "</p>"
            parts.append(f'<section class="ex-sec paper" id="{sid}"><h3>The paper</h3>{cite}{body}<p class="faith">This example is a simplified re-implementation written for teaching, with synthetic data. It is not the authors\' code.</p></section>')
        else:
            parts.append(f'<section class="ex-sec" id="{sid}"><h3>{esc(name)}</h3>{body}</section>')
    parts.append("</article>")
    return "".join(parts)


# ---------------------------------------------------------------- assembling
def chapter_html(u, chips=False):
    body = render_md(u["body"], u["id"])
    hs = headings(body, ("h2",)) if not chips else headings(body, ("h3",)) or headings(body, ("h2",))
    num = u.get("num", "")
    kind = u["kind"]
    label = {"chapter": f"Chapter {num}", "appendix": f"Appendix {num}", "front": ""}[kind]
    inthis = ""
    if hs and kind != "front":
        links = "".join(f'<a href="#{i}">{esc(t)}</a>' for _, i, t in hs)
        inthis = f'<nav class="inthis" aria-label="In this chapter"><span>In this {"chapter" if kind == "chapter" else "appendix"}</span><div>{links}</div></nav>'
    numeral = f'<div class="numeral" aria-hidden="true">{esc(num)}</div>' if num else ""
    lede = f'<p class="lede">{esc(u["lede"])}</p>' if u.get("lede") else ""
    labelhtml = f'<div class="ch-label">{label}</div>' if label else ""
    return body, (f'<section class="unit chapter {kind}" id="{u["id"]}" data-title="{esc(label + ": " if label else "")}{esc(u["title"])}">'
                  f'<header class="opener"><div class="opener-in">{numeral}<div class="opener-text">{labelhtml}<h1>{esc(u["title"])}</h1>{lede}</div></div>{inthis}</header>'
                  f'<div class="prose">{body}</div></section>')


PARTS = [
    ("I", "Foundations", "part-1", "The ideas behind optimization, a working installation, and the anatomy shared by every Pyomo model.", ["ch01", "ch02", "ch03"]),
    ("II", "The Pyomo Language", "part-2", "A reference to Pyomo's syntax. Each component gets its signature, a plain-English meaning, its arguments, a tested example and common pitfalls. Come back here whenever you forget how something is written.", ["ch04", "ch05", "ch06", "ch07", "ch08", "ch09", "ch10", "ch11", "ch12", "ch13", "ch14", "ch15", "ch16"]),
    ("III", "Easy Examples", "part-3", "Ten small, complete programs. Each introduces one or two new ideas, from your first linear program to reading shadow prices.", "e"),
    ("IV", "Medium Examples", "part-4", "Ten realistic models with real data handling and the classic modeling tricks: linking constraints, big-M, piecewise costs, pandas pipelines.", "m"),
    ("V", "Hard Examples", "part-5", "Ten thesis-sized models: routing, power systems, stochastic and robust optimization, logic, differential equations, global optimization and a decomposition algorithm.", "h"),
    ("VI", "Research Examples", "part-6", "Ten re-implementations of models from recent research papers in machine learning, operations research and energy systems, each with its data-analysis pipeline.", "r"),
]


def build():
    chapters = load_chapters()
    exs = load_examples()

    # pass 1: render Part II to collect syntax entries (used for concept chips and the index)
    syn_entries = []
    rendered = {}
    for cid in PARTS[1][4]:
        body, sec = chapter_html(chapters[cid], chips=True)
        rendered[cid] = sec
        for _, i, t in headings(body, ("h3",)):
            syn_entries.append((t, i, chapters[cid]["title"], chapters[cid]["num"]))
    for t, i, _, _ in syn_entries:
        name = t.replace("pyo.", "").replace("`", "").strip().lower()
        name = re.sub(r"\s*\(.*\)$", "", name)
        if name and len(name) > 2:
            SYN_MAP.setdefault(name, i)
            first = name.split(",")[0].split(" and ")[0].split(" / ")[0].strip()
            SYN_MAP.setdefault(first, i)
    SYN_MAP.update({"binary": "syn-domains", "nonnegativereals": "syn-domains", "nonnegativeintegers": "syn-domains", "ipopt": "syn-solverfactory",
                    "solverfactory": "syn-solverfactory", "dual": "syn-duals", "rc (reduced cost)": "syn-duals", "slack()": "syn-constraint-attributes",
                    "fix()": "syn-fix", "constraint.skip": "syn-skip", "rule functions": "ch03-rules-functions-that-build-pieces-of-the-model",
                    "big-m constraints": "syn-big-m", "piecewise component": "syn-piecewise", "pyomo.dae": "syn-continuousset", "pyomo.gdp": "syn-disjunct",
                    "disjunct": "syn-disjunct", "disjunction": "syn-disjunction", "constraintlist": "syn-constraintlist", "constraintlist cuts": "syn-constraintlist",
                    "block indexed by scenarios": "syn-block", "suffix": "syn-suffix", "mutable param": "syn-mutable", "mutable param in a loop": "syn-mutable",
                    "ordered set": "syn-set-methods", "first()": "syn-set-methods", "prev()": "syn-set-methods", "rangeset": "syn-rangeset",
                    "expression": "syn-expression", "var indexed": "syn-var", "var with bounds and initialize": "syn-var", "objective": "syn-objective",
                    "constraint": "syn-constraint", "set": "syn-set", "param": "syn-param", "concretemodel": "syn-concretemodel", "maximize": "syn-objective",
                    "value": "syn-value", "sum": "syn-sum", "decorator constraints": "syn-decorator", "setattr on models": "syn-add-component",
                    "solver options (time limit)": "syn-solver-options", "tee": "syn-solve", "clone": "syn-clone", "cloning models": "syn-clone",
                    "transformationfactory(\"gdp.bigm\")": "syn-gdp-transform", "gdp.bigm vs gdp.hull": "syn-gdp-transform", "ranged": "syn-inequality",
                    "component_data_objects": "syn-component-objects", "fix(), ev solution": "syn-fix", "fixing first-stage decisions": "syn-fix",
                    "continuousset": "syn-continuousset", "derivativevar": "syn-derivativevar", "collocation discretization": "syn-dae-discretize",
                    "duals from suffix": "syn-duals", "mutable params for fixed decisions": "syn-mutable", "sensitivity analysis": "syn-duals",
                    "set with dimen=2": "syn-sparse-set", "sparse sets": "syn-sparse-set", "sparse arc set": "syn-sparse-set",
                    "pandas → dict conversion": "syn-pandas-data", "pandas roster table": "syn-to-pandas",
                    "dictionary data": "syn-dict-data", "nonlinear expressions": "syn-functions", "local optimum": "g-local-optimum",
                    "linking (big-m style) constraints": "syn-big-m", "quadratic objective": "syn-objective", "re-solving": "syn-mutable",
                    "either-or constraints": "syn-either-or", "symmetry-breaking constraints": "syn-symmetry", "auxiliary variables for absolute values": "syn-absolute-value",
                    "pw_constr_type": "syn-piecewise", "pw_repn (inc)": "syn-piecewise", "breakpoints": "syn-piecewise", "equality constraint": "syn-constraint",
                    "evpi": "g-evpi", "vss": "g-vss", "results back to dataframe": "syn-to-pandas", "numpy data": "syn-numpy-data",
                    "nonlinear (quadratic) objective": "syn-functions", "round()": "syn-reading-values", "reading binary solutions": "syn-reading-values",
                    "nonconvexity": "g-convex-problem", "bilinear constraints": "syn-mccormick", "soft constraints with penalties": "syn-soft-constraints",
                    "makespan": "syn-minimax", "mtz constraints": "syn-sparse-set", "ordering binaries": "syn-either-or", "global solver couenne": "syn-solverfactory",
                    "multi-start ipopt": "syn-initialize", "suffix labels": "syn-suffix", "safe eval of expression strings": "syn-add-component"})

    nav, unit_order, search = [], [], []
    body = []

    # ---- front cover
    body.append(f'''<section class="cover-wrap" id="cover" data-title="Front cover"><div class="book front" role="img" aria-label="Front cover: {TITLE} by {AUTHOR}">
<div class="spine"></div><div class="cover-in"><div class="cover-top"><div class="cover-kicker">A practical handbook</div>
<h1 class="cover-title">The Pyomo<br>Companion</h1><p class="cover-sub">{SUBTITLE}</p></div>
<div class="cover-pic">{figures.cover_art()}</div><div class="cover-foot"><span class="cover-author">{AUTHOR}</span><span class="cover-ed">40 tested programs · explained line by line</span></div></div></div>
<a class="open-book" href="#title-page">Open the book<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg></a></section>''')
    # ---- half title, title, copyright, dedication, epigraph
    py_v = sys.version.split()[0]
    import pyomo.environ as pyo
    import pyomo as _pyomo
    pv = _pyomo.__version__
    try:
        import highspy
        hv = highspy.Highs().version() if hasattr(highspy.Highs(), "version") else ""
    except Exception:
        hv = ""
    iv = ".".join(map(str, pyo.SolverFactory("ipopt").version() or ())) if pyo.SolverFactory("ipopt").available(False) else ""
    today = datetime.date.today().strftime("%B %Y")
    body.append(f'''<section class="sheet halftitle unit" id="half-title" data-title="Half title"><div class="sheet-in"><p class="ht">{TITLE}</p></div></section>
<section class="sheet titlepage unit" id="title-page" data-title="Title page"><div class="sheet-in"><h1 class="tp-title">{TITLE}</h1><p class="tp-sub">{SUBTITLE}</p><div class="tp-rule"></div><p class="tp-author">{AUTHOR}</p><p class="tp-ed">First edition · {today}</p></div></section>
<section class="sheet copyright unit" id="copyright" data-title="Copyright"><div class="sheet-in small-print">
<p><strong>{TITLE}</strong><br>{SUBTITLE}</p>
<p>Copyright © {datetime.date.today().year} {AUTHOR}. All rights reserved. No part of the text of this book may be reproduced or distributed without the author's permission, except for brief quotations in reviews and scholarly works.</p>
<p>The code examples in this book may be freely used, modified and incorporated into your own projects, assignments and research, with or without attribution.</p>
<p>Pyomo is open-source software developed and maintained by the Pyomo team and released under the BSD license. This book is an independent work and is not affiliated with or endorsed by the Pyomo project or by the developers of any solver or research software mentioned. Product names are used for identification only.</p>
<p>Every program in this book was executed while the book was built, with Python {py_v}, Pyomo {pv}, HiGHS (highspy){(" " + hv) if hv else ""}, Ipopt {iv}, CBC, Bonmin and Couenne (IDAES binary distribution 3.4.2), mpi-sppy, NumPy, pandas, scikit-learn and Matplotlib. Outputs shown are the actual outputs of those runs. Results may differ slightly with other versions or solvers, especially where several optimal solutions exist.</p>
<p>Research examples in Part VI are simplified re-implementations of published models on synthetic data, written for teaching. They are not the original authors' code. Please cite the original papers (Appendix F) when you build on their methods.</p>
<p>The information in this book is distributed "as is", without warranty. While every precaution has been taken, the author assumes no responsibility for errors or omissions, or for damages resulting from the use of the information contained herein.</p>
<p>First edition, {today}.</p></div></section>
<section class="sheet dedication unit" id="dedication" data-title="Dedication"><div class="sheet-in"><p class="ded">To my family, for their patience,<br>and to my teachers, for their questions.</p></div></section>
<section class="sheet epigraph unit" id="epigraph" data-title="Epigraph"><div class="sheet-in"><blockquote class="epi"><p lang="la">Nihil omnino in mundo contingit, in quo non maximi minimive ratio quaepiam eluceat.</p>
<p class="epi-tr">Nothing at all happens in the world in which some rule of maximum or minimum does not shine through.</p><footer>Leonhard Euler, <cite>Methodus inveniendi lineas curvas</cite> (1744)</footer></blockquote></div></section>''')
    for uid in ["cover", "title-page", "copyright", "dedication", "epigraph"]:
        unit_order.append(uid)

    # ---- contents placeholder (filled later)
    body.append("<!--CONTENTS-->")
    unit_order.append("contents")

    # ---- front matter chapters
    front_nav = [("Contents", "contents")]
    for fid in ["preface", "acknowledgments", "how-to-use"]:
        _, sec = chapter_html(chapters[fid])
        body.append(sec)
        unit_order.append(fid)
        front_nav.append((chapters[fid]["title"], fid))
        search.append({"t": chapters[fid]["title"], "s": "Front matter", "id": fid})
    nav.append(("Front matter", None, front_nav))

    # ---- parts
    contents_parts = []
    for roman, ptitle, pid, pdesc, items in PARTS:
        part_links, rows = [], []
        if isinstance(items, list):
            for cid in items:
                u = chapters[cid]
                part_links.append((f'{u["num"]}. {u["title"]}', cid))
                rows.append(f'<a class="po-row" href="#{cid}"><span class="po-n">{u["num"]}</span><span class="po-t">{esc(u["title"])}</span><span class="po-d">{esc(u.get("lede", ""))}</span></a>')
        else:
            for eid in sorted(k for k in exs if k.startswith(items)):
                ex = exs[eid]
                part_links.append((f'{eid.upper()} {split_venue(ex["title"])[0].split(":")[0]}', eid))
                extra = ""
                if items == "r":
                    m = re.search(r"\(([^()]*\d{4})\)", ex["title"])
                    extra = m.group(1) if m else ""
                rows.append(f'<a class="po-row" href="#{eid}"><span class="po-n">{eid.upper()}</span><span class="po-t">{esc(ex["title"])}</span><span class="po-d">{esc(ex["summary"])}</span></a>')
        body.append(f'<section class="unit partopener" id="{pid}" data-title="Part {roman}: {esc(ptitle)}"><div class="po-in"><div class="po-label">Part {roman}</div><h1>{esc(ptitle)}</h1><p>{esc(pdesc)}</p><div class="po-list">{"".join(rows)}</div></div></section>')
        unit_order.append(pid)
        search.append({"t": f"Part {roman}: {ptitle}", "s": "Part", "id": pid})
        if isinstance(items, list):
            for cid in items:
                u = chapters[cid]
                if cid in rendered:
                    sec = rendered[cid]
                    b = sec
                else:
                    b, sec = chapter_html(u)
                body.append(sec)
                unit_order.append(cid)
                search.append({"t": f'{u["num"]}. {u["title"]}', "s": "Chapter", "id": cid})
                for lv, i, t in headings(sec, ("h2", "h3")):
                    search.append({"t": t, "s": f'Ch. {u["num"]} · {u["title"]}', "id": i, "k": "syn" if i.startswith("syn-") else "sec"})
        else:
            for eid in sorted(k for k in exs if k.startswith(items)):
                body.append(render_example(exs[eid]))
                unit_order.append(eid)
                search.append({"t": f'{eid.upper()} · {exs[eid]["title"]}', "s": LEVEL[items][0] + " example", "id": eid, "k": "ex",
                               "x": exs[eid]["concepts"]})
        nav.append((f"Part {roman} · {ptitle}", pid, part_links))
        contents_parts.append((roman, ptitle, pid, part_links))

    # ---- appendices
    back_nav = []
    for aid in ["appA", "appRef", "appB", "appC", "glossary", "references"]:
        u = chapters[aid]
        b, sec = chapter_html(u)
        if aid == "glossary":
            sec = re.sub(r"<dt>(.*?)</dt>", lambda mo: f'<dt id="g-{md_slugify(re.sub("<[^>]+>", "", mo.group(1)), "-")}">{mo.group(1)}</dt>', sec)
            for mo in re.finditer(r'<dt id="([^"]+)">(.*?)</dt>', sec):
                search.append({"t": re.sub("<[^>]+>", "", mo.group(2)), "s": "Glossary", "id": mo.group(1), "k": "gl"})
        body.append(sec)
        unit_order.append(aid)
        back_nav.append((f'{u["num"]}. {u["title"]}', aid))
        search.append({"t": f'Appendix {u["num"]}: {u["title"]}', "s": "Appendix", "id": aid})
        for lv, i, t in headings(sec, ("h2",)):
            search.append({"t": t, "s": f'Appendix {u["num"]}', "id": i, "k": "sec"})

    # ---- syntax index
    groups = {}
    for t, i, ctitle, cnum in syn_entries:
        key = re.sub(r"^(pyo\.|`|model\.|solver\.)+", "", t.replace("`", "")).strip()
        groups.setdefault(key[0].upper() if key[0].isalpha() else "#", []).append((key, i, cnum))
    idx = []
    for letter in sorted(groups):
        items_ = sorted(groups[letter], key=lambda x: x[0].lower())
        lis = "".join(f'<li><a href="#{i}">{esc(k)}</a><span class="ix-ch">Ch. {c}</span></li>' for k, i, c in items_)
        idx.append(f'<div class="ix-group"><h3 class="ix-letter">{letter}</h3><ul>{lis}</ul></div>')
    concept_map = {}
    for eid, ex in exs.items():
        for c in [x.strip() for x in ex["concepts"].split(",") if x.strip()]:
            concept_map.setdefault(c[0].upper() + c[1:], []).append(eid)
    clis = "".join(f'<li><span class="cx-t">{esc(c)}</span><span class="cx-ex">{" ".join(f"<a href=#{e}>{e.upper()}</a>" for e in sorted(set(v)))}</span></li>' for c, v in sorted(concept_map.items(), key=lambda x: x[0].lower()))
    body.append(f'''<section class="unit chapter appendix" id="syntax-index" data-title="Syntax Index"><header class="opener"><div class="opener-in"><div class="opener-text"><div class="ch-label">Index</div><h1>Syntax Index</h1><p class="lede">Every component and function explained in Part II, alphabetically. Click a name to jump to its reference entry.</p></div></div></header>
<div class="prose wide"><div class="ix">{"".join(idx)}</div><h2 id="concept-index">Concepts by example</h2><p>Where each technique is used in the forty examples.</p><ul class="cx">{clis}</ul></div></section>''')
    unit_order.append("syntax-index")
    back_nav += [("Syntax Index", "syntax-index"), ("About the Author", "about-author"), ("Colophon", "colophon"), ("Back cover", "back-cover")]
    search.append({"t": "Syntax Index", "s": "Index", "id": "syntax-index"})

    # ---- about the author, colophon, back cover
    about = ("Mahir Absar Khan is an industrial and production engineer and a Research Assistant at the Computational Intelligence and Operations Laboratory. "
             "He researches machine learning and LLMs in supply chains, manufacturing, and healthcare, and has co-authored papers at ACM, ICML, IJCAI, and AAAI venues.")
    body.append(f'''<section class="sheet about unit" id="about-author" data-title="About the Author"><div class="sheet-in about-in"><div class="monogram" aria-hidden="true">MAK</div><div><h1>About the Author</h1><p class="about-text">{about}</p></div></div></section>
<section class="sheet colophon unit" id="colophon" data-title="Colophon"><div class="sheet-in small-print"><h2>Colophon</h2>
<p>This book was written in Markdown and annotated Python, and built into a single web page by a Python script. During the build, every example program and every runnable snippet was executed, and the outputs and figures were captured automatically, so code and results cannot drift apart.</p>
<p>Display type is set in Space Grotesk, text in Inter, code in JetBrains Mono, and mathematical models in STIX Two Text. Syntax highlighting by Pygments; figures by Matplotlib.</p>
<p>The cover shows the feasible region of a linear program. The pink path is the route of the simplex method from corner to corner towards the optimum. The back cover shows a branch-and-bound tree, with pruned branches crossed out and the incumbent solution in pink.</p>
<p>Built {today} with Python {py_v} and Pyomo {pv}.</p></div></section>''')
    body.append(f'''<section class="cover-wrap back" id="back-cover" data-title="Back cover"><div class="book backc" role="img" aria-label="Back cover">
<div class="spine right"></div><div class="cover-in back-in"><p class="bc-lead">Say what you want. Say what is allowed. Let mathematics find the best answer.</p>
<p class="bc-blurb"><em>The Pyomo Companion</em> teaches optimization modeling in Python from first principles to research practice. It explains every important Pyomo construct in plain language, then puts it to work in forty complete, tested programs, with the explanation of every line printed right beside the code.</p>
<ul class="bc-list"><li>The ideas: variables, constraints, relaxations, duals, solvers</li><li>A syntax reference to keep beside your editor</li><li>10 easy, 10 medium and 10 hard worked examples</li><li>10 models rebuilt from recent research papers</li><li>Stochastic, robust, logical, dynamic and ML-embedded models</li></ul>
<div class="bc-author"><span class="bc-name">{AUTHOR}</span><span class="bc-bio">Industrial and production engineer; Research Assistant at the Computational Intelligence and Operations Laboratory.</span></div>
<div class="bc-pic">{figures.bb_tree_art()}</div></div></div><a class="open-book up" href="#cover">Back to the front cover</a></section>''')
    unit_order += ["about-author", "colophon", "back-cover"]
    nav.append(("Back matter", None, back_nav))
    search.append({"t": "About the Author", "s": "Back matter", "id": "about-author"})

    # ---- contents page
    def crow(title, target, label):
        return f'<li><a href="#{target}"><span class="ct-t">{esc(title)}</span><span class="ct-dots"></span><span class="ct-l">{esc(label)}</span></a></li>'
    ct = ['<section class="sheet contents unit" id="contents" data-title="Contents"><div class="sheet-in ct-in"><h1>Contents</h1>']
    ct.append('<ol class="ct">' + "".join(crow(t, i, "") for t, i in front_nav[1:]) + "</ol>")
    for roman, ptitle, pid, links in contents_parts:
        ct.append(f'<h2 class="ct-part"><a href="#{pid}">Part {roman} · {esc(ptitle)}</a></h2><ol class="ct">')
        for t, i in links:
            if i.startswith("ch"):
                u = chapters[i]
                ct.append(crow(u["title"], i, f'Ch. {u["num"]}'))
            else:
                ct.append(crow(exs[i]["title"], i, i.upper()))
        ct.append("</ol>")
    ct.append('<h2 class="ct-part">Back matter</h2><ol class="ct">' + "".join(
        crow(t.split(". ", 1)[-1], i, ("App. " + t.split(".")[0]) if i in ("appA", "appRef", "appB", "appC", "glossary", "references") else "") for t, i in back_nav) + "</ol>")
    ct.append("</div></section>")
    html_body = "\n".join(body).replace("<!--CONTENTS-->", "".join(ct))

    # ---- navigation sidebar
    side = []
    for heading, pid, links in nav:
        h = f'<a class="nv-part" href="#{pid}">{esc(heading)}</a>' if pid else f'<span class="nv-part">{esc(heading)}</span>'
        lis = "".join(f'<li><a href="#{i}" data-nav="{i}">{esc(t)}</a></li>' for t, i in links)
        side.append(f'<div class="nv-group">{h}<ul>{lis}</ul></div>')

    # ---- prev/next footers
    titles = dict(re.findall(r'id="([^"]+)" data-title="([^"]*)"', html_body))
    def pn(uid):
        k = unit_order.index(uid)
        prv = unit_order[k - 1] if k > 0 else None
        nxt = unit_order[k + 1] if k + 1 < len(unit_order) else None
        a = f'<a class="pn prev" href="#{prv}"><span>Previous</span>{titles.get(prv, prv)}</a>' if prv else "<span></span>"
        b = f'<a class="pn next" href="#{nxt}"><span>Next</span>{titles.get(nxt, nxt)}</a>' if nxt else "<span></span>"
        return f'<nav class="pnav" aria-label="Previous and next">{a}{b}</nav>'
    for uid in unit_order:
        if uid in ("cover", "back-cover", "half-title"):
            continue
        tag = re.search(rf'<(section|article) class="([^"]*)" id="{re.escape(uid)}"', html_body)
        if not tag:
            tag = re.search(rf'<(section|article) class="([^"]*)" id="{re.escape(uid)}"', html_body)
        if not tag:
            continue
        start = tag.start()
        depth, pos, el = 0, start, tag.group(1)
        pat = re.compile(rf"<{el}[\s>]|</{el}>")
        for mo in pat.finditer(html_body, start):
            depth += 1 if not mo.group(0).startswith("</") else -1
            if depth == 0:
                pos = mo.start()
                break
        html_body = html_body[:pos] + pn(uid) + html_body[pos:]

    css = open(os.path.join(ROOT, "book.css")).read()
    js = open(os.path.join(ROOT, "book.js")).read()
    page = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Pyomo Companion</title>
<meta name="author" content="{AUTHOR}"><meta name="description" content="{SUBTITLE}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;700&family=STIX+Two+Text:ital@0;1&display=swap" rel="stylesheet">
<style>{css}</style></head><body>
<a class="skip" href="#contents">Skip to contents</a>
<header class="topbar"><button class="menu-btn" type="button" aria-label="Open table of contents" aria-expanded="false" id="menuBtn"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h10"/></svg><span>Contents</span></button>
<a class="brand" href="#cover">The Pyomo Companion</a><span class="runhead" id="runhead"></span>
<div class="search"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></svg><input id="q" type="search" placeholder="Search syntax, topics, examples" autocomplete="off" aria-label="Search the book"><kbd>/</kbd><div class="results" id="results" role="listbox"></div></div></header>
<aside class="side" id="side" aria-label="Table of contents"><nav>{"".join(side)}</nav></aside><div class="scrim" id="scrim"></div>
<main id="main">{html_body}</main>
<button class="totop" id="totop" type="button" aria-label="Back to top"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 15l6-6 6 6"/></svg></button>
<div class="resume" id="resume" hidden><span>Continue where you left off:</span> <a id="resumeLink" href="#"></a><button type="button" id="resumeX" aria-label="Dismiss">×</button></div>
<script>const SEARCH={json.dumps(search, ensure_ascii=False)};</script>
<script>{js}</script></body></html>'''
    open(OUT, "w", encoding="utf-8").write(page)
    json.dump(SNIPS, open(SNIP_CACHE, "w"))
    print(f"wrote {OUT}: {len(page)/1e6:.2f} MB, {len(unit_order)} units, {len(search)} search entries, {len(syn_entries)} syntax entries")


if __name__ == "__main__":
    build()
