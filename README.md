# OR Wiki — draft 1 (Chapters 1–3)

## Publish to a GitHub wiki
1. Enable **Wiki** in your repo settings and create the first page once in the web UI.
2. `git clone https://github.com/<user>/<repo>.wiki.git`
3. Copy **all files in this folder** (`*.md`, `images/`, `code/`) into the clone — keep `Home.md`, `_Sidebar.md`, `_Footer.md` at the top level.
4. `git add . && git commit -m "OR wiki draft 1" && git push`

## Rebuild figures / rerun code
```
pip install numpy scipy matplotlib "pulp==2.9.0"
python code/generate_figures.py      # writes images/*.png
python code/ch01_examples.py ; python code/ch02_examples.py ; python code/ch03_examples.py
python code/ch03_research_experiment.py
```
Notes: R listings are templates (R was not available when drafting). Math uses GitHub's `$…$` / `$$…$$`; diagrams use Mermaid fences.
