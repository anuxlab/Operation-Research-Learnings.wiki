# Introduction to Optimization — GitHub Wiki Package

This archive contains a GitHub Wiki-ready collection of Markdown pages and local visual assets.

## Contents
- `_Sidebar.md` — wiki navigation sidebar
- `Home.md` — landing page and learning paths
- Chapters 01–05 and 07–11 — theory, equations, diagrams, examples, Q&A
- `Formula-Sheet.md`, `Glossary.md`, `References-and-Further-Reading.md`
- `images/` — generated plots used inline by chapter pages

## Deploy to a GitHub Wiki
1. Create/enable the Wiki for your target repository.
2. Clone the wiki repository: `git clone https://github.com/OWNER/REPOSITORY.wiki.git`
3. Extract/copy the contents of this archive into the cloned wiki directory.
4. Commit and push: `git add . && git commit -m "Add Introduction to Optimization learning wiki" && git push`.
5. Confirm `_Sidebar.md` appears in the wiki sidebar.

GitHub natively renders LaTeX math and Mermaid diagrams in wiki Markdown. Local PNG assets are referenced with relative paths.

## Important
The supplied curriculum numbering jumps from topic 5 to topic 7. This package preserves that numbering rather than inventing a missing topic 6. The numerical examples are instructional and should be checked against course conventions.
