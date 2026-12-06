"""Parse annotated example files, run their code, cache outputs."""
import json, os, re, subprocess, sys, hashlib, glob, base64

ROOT = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(ROOT, "build", "run")
CACHE = os.path.join(ROOT, "build", "outputs.json")
SEP = re.compile(r"\s{2,}#:\s?")


def parse_file(path):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^@@@ (\w+)\n", text, flags=re.M)[1:]
    exs = []
    for i in range(0, len(parts), 2):
        eid, body = parts[i], parts[i + 1]
        head, rest = body.split("\n@@@\n", 1)
        meta = {"id": eid}
        for line in head.strip().splitlines():
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
        sections = re.split(r"^## (.+)\n", rest, flags=re.M)
        meta["sections"] = [(sections[j].strip(), sections[j + 1]) for j in range(1, len(sections), 2)]
        for name, content in meta["sections"]:
            if name == "Code":
                mm = re.search(r"```python\n(.*?)```", content, re.S)
                meta["annotated"] = parse_code(mm.group(1))
        exs.append(meta)
    return exs


def parse_code(src):
    lines = []
    for raw in src.rstrip("\n").split("\n"):
        mm = SEP.search(raw)
        if mm and "#:" in raw:
            code, note = raw[: mm.start()].rstrip(), raw[mm.end():].strip()
        else:
            code, note = raw.rstrip(), ""
        lines.append((code, note))
    return lines


def clean_code(annotated):
    return "\n".join(c for c, _ in annotated) + "\n"


def run_example(ex, cache, force=False):
    code = clean_code(ex["annotated"])
    h = hashlib.sha1(code.encode()).hexdigest()
    if not force and ex["id"] in cache and cache[ex["id"]]["hash"] == h:
        return cache[ex["id"]]
    d = os.path.join(RUN, ex["id"])
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "*.png")):
        os.remove(f)
    fn = os.path.join(d, ex["id"] + ".py")
    open(fn, "w").write(code)
    env = dict(os.environ, PATH=os.path.expanduser("~/.idaes/bin") + ":" + os.environ["PATH"],
               MPLBACKEND="Agg", PYTHONWARNINGS="ignore")
    try:
        p = subprocess.run([sys.executable, fn], cwd=d, capture_output=True, text=True, timeout=900, env=env)
        out = p.stdout + (("\n" + p.stderr) if p.returncode else "")
        rc = p.returncode
    except subprocess.TimeoutExpired:
        out, rc = "TIMEOUT", -1
    figs = []
    for f in sorted(glob.glob(os.path.join(d, "*.png"))):
        figs.append(base64.b64encode(open(f, "rb").read()).decode())
    res = {"hash": h, "out": out.rstrip(), "rc": rc, "figs": figs}
    cache[ex["id"]] = res
    return res


def load_cache():
    return json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def save_cache(c):
    json.dump(c, open(CACHE, "w"))


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "examples", "*.md")))
    only = os.environ.get("ONLY")
    cache = load_cache()
    for f in files:
        for ex in parse_file(f):
            if only and ex["id"] not in only.split(","):
                continue
            r = run_example(ex, cache, force=bool(os.environ.get("FORCE")))
            flag = "OK " if r["rc"] == 0 else "ERR"
            print(f"===== {ex['id']} [{flag}] {ex['title']}")
            print(r["out"][-2500:])
            save_cache(cache)
