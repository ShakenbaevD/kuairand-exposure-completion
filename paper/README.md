# Paper P759: final version

- `paper_final.pdf`: camera-ready paper (4 pages, IEEE conference template)
- `paper_review.pdf`: the same paper with line numbers, for matching the response letter
- `response_letter.pdf`: point-by-point response to Reviewer 1 and Reviewer 2

Build (TeX Live with IEEEtran):

```bash
cd paper
latexmk -pdf main.tex                                   # -> main.pdf (= paper_final.pdf)
pdflatex -jobname=paper_review "\def\REVIEW{1}\input{main}" && bibtex paper_review && pdflatex -jobname=paper_review "\def\REVIEW{1}\input{main}" && pdflatex -jobname=paper_review "\def\REVIEW{1}\input{main}"
latexmk -pdf response_letter.tex
```

`figures/fig_results.pdf` is produced by `python src/make_paper_figs.py . paper/figures` (also part of `python run_all.py`).
