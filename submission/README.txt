Self-contained LaTeX source for:
"Faithful Spatial Attribution via Total-Variation Input Masking, with Application
to Precipitation Forecasting"

FILES (everything needed to compile):
  main.tex                      main source
  bibliography.bib              BibTeX database
  main.bbl                      pre-compiled bibliography (arXiv does NOT run BibTeX, so this is required)
  agsm.bst                      bibliography style (author-date; for local recompiling)
  sim1_attributions.png         Fig 1  (simulation: per-method attribution maps)
  sim_lambda_grid_tvmask.png    Fig 2  (simulation: TV-Mask penalty grid, IoU + F1)
  wb_precip_mask_maps.png       Fig 3  (application: attribution maps)
  wb_precip_deletion.png        Fig 4  (application: deletion / insertion curves)
  wb_precip_lambda_heat.png     Fig 5  (application: penalty-weight sweep)
  main.pdf                      reference build (for your eyes; do NOT upload to arXiv)

TO COMPILE LOCALLY:
  pdflatex main
  bibtex   main
  pdflatex main
  pdflatex main

ARXIV UPLOAD:
  Upload everything EXCEPT main.pdf. arXiv runs pdflatex and uses main.bbl directly,
  so main.bbl must be included (it is). The .bst and .bib are included for completeness.
