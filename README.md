# OR Wiki — draft 2 (Chapters 1–4)

## Publish to a GitHub wiki
1. Enable **Wiki** in your repo settings and create the first page once in the web UI.
2. `git clone https://github.com/<user>/<repo>.wiki.git`
3. Copy **all files in this folder** (`*.md`, `images/`, `code/`) into the clone — keep `Home.md`, `_Sidebar.md`, `_Footer.md` at the top level.
4. `git add . && git commit -m "OR wiki draft 1" && git push`

## Rebuild figures / rerun code
```
pip install numpy scipy matplotlib "pulp==2.9.0"
pip install sympy
python code/generate_figures.py ; python code/generate_practice_figures.py ; python code/generate_ch4_figures.py   # writes images/*.png
python code/ch01_examples.py ; python code/ch02_examples.py ; python code/ch03_examples.py
python code/ch03_research_experiment.py ; python code/ch04_examples.py
```
Notes: R listings are templates (R was not available when drafting). Math uses GitHub's dollar-backtick inline syntax and math-fenced blocks; diagrams use Mermaid fences.
