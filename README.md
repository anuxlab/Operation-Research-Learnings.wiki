# OR Wiki — draft 12 (Chapters 1–19)

## Publish to a GitHub wiki
1. Enable **Wiki** in your repo settings and create the first page once in the web UI.
2. `git clone https://github.com/<user>/<repo>.wiki.git`
3. Copy **all files in this folder** (`*.md`, `images/`, `code/`) into the clone — keep `Home.md`, `_Sidebar.md`, `_Footer.md` at the top level.
4. `git add . && git commit -m "OR wiki draft 1" && git push`

## Rebuild figures / rerun code
```
pip install numpy scipy matplotlib "pulp==2.9.0"
pip install sympy networkx
python code/generate_figures.py ; python code/generate_practice_figures.py ; python code/generate_ch4_figures.py ; python code/generate_ch5_figures.py ; python code/generate_ch6_figures.py ; python code/generate_ch7_figures.py   # Ch7/Ch8 chapter figures are also written by the chapter build scripts (build_ch7.py, build_ch8.py in /build)   # writes images/*.png
python code/ch01_examples.py ; python code/ch02_examples.py ; python code/ch03_examples.py
python code/ch03_research_experiment.py ; python code/ch04_examples.py ; python code/ch05_examples.py ; python code/ch05_experiment.py ; python code/ch06_examples.py ; python code/ch06_experiment.py ; python code/ch07_examples.py ; python code/ch07_experiment.py ; python code/ch08_examples.py ; python code/ch08_experiment.py ; python code/ch09_examples.py ; python code/ch10_examples.py ; python code/ch11_examples.py ; python code/ch13_examples.py ; python code/ch14_examples.py ; python code/ch15_examples.py ; python code/ch16_examples.py ; python code/ch17_examples.py ; python code/ch18_examples.py ; python code/ch19_examples.py ; python code/ch13_examples.py ; python code/ch13_experiment.py ; python code/handwritten_cards.py
```
Notes: R listings are templates (R was not available when drafting). Math uses GitHub's dollar-backtick inline syntax and math-fenced blocks; diagrams use Mermaid fences.

## Validation (draft 12)

* `python tools/check_wiki.py wiki` — structure, links, images, file integrity.
* `python tools/render_check.py wiki` — rendering: every math expression (inline and display) is parsed with KaTeX (`npm install katex`, set `KATEX_DIR`), plus GitHub pitfalls (a `|` inside math in a table row, inconsistent table columns, stray `$`, `<details>` structure, unreferenced or missing images, dead in-page anchors).
* `python code/derivation_checks.py` — numerically verifies the derivations and hand-worked numericals added to Chapters 14–19.
* The handwriting-style notebook cards of the Chapter 13 pilot were retired in draft 12: numericals are typeset step by step (`code/numerical_steps.py` renders the same data used before; `code/handwritten_cards.py` now only records them).
