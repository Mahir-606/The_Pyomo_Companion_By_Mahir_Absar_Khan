# Book source

Everything needed to rebuild *The Pyomo Companion* from scratch.

| Path | Contents |
|---|---|
| `chapters/` | Front matter, chapters and appendices in Markdown. Blocks are separated by `===`; each starts with a small header (`id`, `kind`, `num`, `title`, `lede`) followed by `---`. |
| `examples/` | The 40 examples, one file per level. Each example starts with `@@@ <id>` and a header, followed by sections (`## Problem`, `## Mathematical model`, `## Code`, …). In the code block, the text after `  #:` on a line is that line's explanation. |
| `runner.py` | Parses the examples, runs each program and caches its output and figures. |
| `figures.py` | Cover art and inline figures (SVG). |
| `build.py` | Builds the single-file HTML edition (`build/index.html`). Every example and every runnable snippet is executed during the build, so outputs always match the code. |
| `make_pdf.py` | Renders the HTML edition to an A4 PDF with page numbers, a paged table of contents and bookmarks. |
| `book.css`, `book.js` | Styles and interactivity of the HTML edition. |

## Build

```bash
pip install -r requirements-build.txt
playwright install chromium
# install Ipopt, Bonmin and Couenne as described in the main README
python build.py        # -> build/index.html
python make_pdf.py     # -> build/The-Pyomo-Companion.pdf
```

The PDF uses the Inter, Space Grotesk, JetBrains Mono and STIX Two Text fonts (all free from Google Fonts). Install them locally for the intended typography.
