"""Render build/index.html into a print-ready A4 PDF with page numbers, a paged contents and bookmarks."""
import asyncio, re, os
from pypdf import PdfReader, PdfWriter
from playwright.async_api import async_playwright

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "build", "index.html")
TMP = os.path.join(ROOT, "build", "print.html")
RAW = os.path.join(ROOT, "build", "raw.pdf")
OUT = os.path.join(ROOT, "build", "The-Pyomo-Companion.pdf")

PRINT_CSS = r"""
@page{size:A4;margin:16mm 15mm 18mm 15mm;
  @bottom-center{content:counter(page);font-family:Inter,sans-serif;font-size:8.5pt;color:#6b7f88}}
@page cover{margin:0;@bottom-center{content:none}}
@page quiet{@bottom-center{content:none}}
html{scroll-behavior:auto!important}
body{font:10pt/1.55 Inter,sans-serif!important;background:#fff!important;color:#0b1d26!important}
.topbar,.side,.scrim,.totop,.resume,.open-book,.pnav,.copy,.seg,.skip,.ca-tools,.faith+.pnav{display:none!important}
main{margin:0!important}
.pmark{position:absolute;left:0;top:0;font-size:2px;line-height:1;color:rgba(255,255,255,.02);white-space:nowrap}
.unit,.cover-wrap{position:relative}
/* covers */
.cover-wrap{page:cover;break-before:page;break-after:page;min-height:0!important;height:297mm;padding:0!important;background:#06222e!important;display:block!important;gap:0}
#cover{break-before:auto}
.cover-wrap .book{width:210mm!important;height:297mm;aspect-ratio:auto;border-radius:0;box-shadow:none;max-width:none}
.cover-wrap .spine{display:none}
.cover-in{padding:20mm 18mm 16mm 20mm!important}
.back-in{padding:22mm 20mm 16mm 20mm!important}
/* front & back matter sheets */
.sheet{page:quiet;break-before:page;min-height:0!important;height:262mm;display:flex!important;align-items:center;justify-content:center;border:0!important;padding:0!important}
#contents{page:auto;height:auto;display:block!important}
#contents .sheet-in{width:100%}
#colophon,#about-author{page:auto}
.small-print{font-size:9pt}
/* part openers */
.partopener{break-before:page;min-height:262mm;display:flex;align-items:center;padding:16mm 14mm!important}
.partopener h1{font-size:34pt}.partopener p{font-size:11.5pt}
.po-list{grid-template-columns:1fr!important}
.po-row{padding:2.2mm 0;break-inside:avoid}.po-t{font-size:10pt}.po-d{font-size:8.5pt}
/* chapters & examples */
.chapter,.example{break-before:page;border:0!important}
.opener{padding:10mm 10mm 7mm!important}
.opener h1{font-size:27pt}.lede{font-size:11pt}.numeral{font-size:78pt}
.inthis{display:flex!important;margin-top:5mm}.inthis a{font-size:7.8pt;padding:1.2mm 2.8mm}.inthis>span{font-size:8pt}
.prose{padding:6mm 0 0!important;max-width:none!important}
.prose>p,.prose>ul,.prose>ol,.prose>dl,.prose>blockquote,.ex-sec>p,.ex-sec>ul,.ex-sec>ol{max-width:none!important}
.example{padding:0!important;max-width:none!important}
.ex-title{font-size:23pt;max-width:none}.ex-sum{font-size:11pt}
.prose h2,.ex-sec h3{font-size:15pt;break-after:avoid;margin:1.4em 0 .5em}
.prose h3{font-size:12.5pt;break-after:avoid;margin:1.6em 0 .4em}
.paper{break-inside:auto}
pre{white-space:pre-wrap!important;overflow-wrap:anywhere;overflow:visible!important}
.cb pre,.out pre{font-size:7.6pt!important;line-height:1.45!important}
.cb,.model,.admonition,.plate,figure,tr,.lc-step,.cheat-card{break-inside:avoid}
.out{break-inside:auto}
.cb+.out{margin-top:-.4em}
/* annotated listings */
.ca{break-inside:auto}
.ca-bar{padding:2mm 3mm}
.ca-head-row{display:grid!important;grid-template-columns:2.4em minmax(0,1.5fr) minmax(0,1fr)!important}
.r{display:grid!important;grid-template-columns:2.4em minmax(0,1.5fr) minmax(0,1fr)!important;break-inside:avoid}
.r .ex{grid-column:auto!important;margin:0!important;border-left:1px solid #d3e5ec!important;border-radius:0!important}
.r:not(.has) .ex{display:block!important}
.cl{font-size:7.3pt!important;line-height:1.55!important}
.ex{font-size:7.7pt!important;line-height:1.38!important;padding:1mm 2.6mm!important}
.ln{font-size:6.6pt!important;line-height:1.75!important}
.ca .plain{display:none!important}.ca .ca-rows{display:block!important}
/* other */
.tbl{overflow:visible!important}table{font-size:8.2pt!important}th{white-space:normal!important}
.model pre{font-size:10.3pt!important}
.plate{max-width:150mm;margin:3mm auto!important}
.fig-inline{max-width:140mm}
.lc-row{grid-template-columns:repeat(5,minmax(0,1fr))!important}
a{text-decoration:none!important}
.ct a,.ix a,.po-row,.pn{color:inherit!important}
.ct a{font-size:10pt;padding:1mm 0}
.ct-part{font-size:13pt;margin-top:6mm}
.ct-p{flex:none;width:10mm;text-align:right;font:600 9.5pt Inter,sans-serif;color:#0b1d26}
.ix{columns:3}.ix li{font-size:8.5pt}.cx li{font-size:8.3pt}
.cheat{grid-template-columns:1fr 1fr!important}
.cheat-card pre{font-size:7.2pt!important}
.about-in{grid-template-columns:auto minmax(0,1fr)!important;text-align:left!important}
"""


def prepare(pages):
    h = open(SRC, encoding="utf-8").read()
    h = re.sub(r'<link[^>]+fonts\.(googleapis|gstatic)\.com[^>]*>', "", h)
    h = re.sub(r"<script>.*?</script>", "", h, flags=re.S)
    h = h.replace('<html lang="en">', '<html lang="en" data-theme="light">')
    h = h.replace("</head>", f"<style>{PRINT_CSS}</style></head>")
    h = re.sub(r'(<(section|article) class="[^"]*" id="([^"]+)" data-title="[^"]*">)',
               lambda m: f'{m.group(1)}<span class="pmark">ZQZ{m.group(3)}ZQZ</span>', h)
    def addnum(m):
        pid = m.group(1)
        num = pages.get(pid, "000") if pages is not None else "000"
        return f'{m.group(0)}<span class="ct-p">{num}</span>'
    h = re.sub(r'<li><a href="#([^"]+)"><span class="ct-t">.*?<span class="ct-l">[^<]*</span>', addnum, h)
    open(TMP, "w", encoding="utf-8").write(h)


async def render():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page()
        await pg.goto("file://" + TMP, wait_until="load")
        await pg.emulate_media(media="print")
        await pg.evaluate("document.fonts.ready")
        await pg.wait_for_timeout(1500)
        await pg.pdf(path=RAW, prefer_css_page_size=True, print_background=True, tagged=True)
        await b.close()


def find_pages():
    r = PdfReader(RAW)
    pages = {}
    for i, page in enumerate(r.pages, start=1):
        for m in re.finditer(r"ZQZ(.+?)ZQZ", (page.extract_text() or "").replace("\n", "")):
            pages.setdefault(m.group(1), i)
    return pages, len(r.pages)


def main():
    pages = None
    for attempt in range(4):
        prepare(pages)
        asyncio.run(render())
        found, n = find_pages()
        print(f"pass {attempt + 1}: {n} pages, {len(found)} sections located")
        if pages is not None and all(str(found.get(k)) == str(v) for k, v in pages.items()):
            break
        pages = {k: str(v) for k, v in found.items()}

    # bookmarks
    h = open(SRC, encoding="utf-8").read()
    titles = dict(re.findall(r'<(?:section|article) class="[^"]*" id="([^"]+)" data-title="([^"]*)"', h))
    import html as _h
    w = PdfWriter(clone_from=RAW)
    parent = None
    for uid, title in titles.items():
        if uid not in found:
            continue
        t = _h.unescape(title)
        pno = found[uid] - 1
        if uid.startswith("part-"):
            parent = w.add_outline_item(t, pno)
        elif uid in ("appA", "contents", "preface", "acknowledgments", "how-to-use", "cover", "title-page", "copyright",
                     "dedication", "epigraph", "half-title", "syntax-index", "about-author", "colophon", "back-cover",
                     "appRef", "appB", "appC", "glossary", "references"):
            parent = None
            w.add_outline_item(t, pno)
        else:
            w.add_outline_item(t, pno, parent=parent)
    w.add_metadata({"/Title": "The Pyomo Companion", "/Author": "Mahir Absar Khan",
                    "/Subject": "Optimization modeling in Python, from first model to research code"})
    w.page_mode = "/UseOutlines"
    with open(OUT, "wb") as f:
        w.write(f)
    print("wrote", OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
