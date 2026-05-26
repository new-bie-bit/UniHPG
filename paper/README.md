# UniHPG Paper

## Compile

```bash
cd paper/
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Or with latexmk:
```bash
latexmk -pdf main.tex
```

## Structure

- `main.tex` — entry point, inputs all sections
- `acl.sty` — ACL review style file
- `references.bib` — bibliography (27 entries)
- `sections/` — 9 section files (abstract through ethics)
- `figures/` — 3 PNG figures (similarity distributions, UMAP)

## Requirements

- texlive (pdflatex, bibtex)
- Packages: amsmath, amssymb, multirow, placeins, tikz, graphicx, microtype, inconsolata
