# ClockLift study files

[English report](clocklift.pdf) · [LaTeX source](clocklift.tex) · [Markdown text](README.md) · [Chinese comparison](../IMPROVEMENTS.zh.pdf)

## Scope and reading order

The paper has 15 pages. Pages 1–8 cover the research question, literature, method, evaluation and findings. The bibliography spans pages 8–9. Appendix A covers lifting and conditioning, B covers horizon weighting and rounding, C covers the measured channel characteristics and D gives forecast tables. The PDF contains the vector figures.

The [project course report](../../ESE4380_CCXZ.pdf) provides background on filter banks, pretraining and the earlier forecast experiments. Its Figure V.1 illustrates reconstruction with a different transform. Its Table I contains three project configurations. Neither the figure nor the scores are attributed to ClockLift. In particular, the WPMixer reference in the new English paper comes from the published task rows below. The Chinese comparison separately identifies the repository log it uses. Differences such as ETTm1 at 96 steps for Pre-WPMixer (0.288 MSE in the course PDF and 0.298 in the development log) are kept separate.

## Evidence for the tables

[Published ETT scores](published_ett.csv) contains 240 rows, one per configuration, dataset and forecast length. The key includes the source because several methods appear in multiple settings. Each cell reports a multivariate task. Scores are rounded to the precision of the published rows. Context labels “search” and “tuned” indicate a comparison block where the CSV does not assign a single fixed input count.

| Source | Paper and locator | Columns used |
|---|---|---|
| W | [Murad et al., Table 2](https://arxiv.org/pdf/2412.17176v1#page=6), [Table 7 for WPMixer settings](https://arxiv.org/pdf/2412.17176v1#page=10) | WPMixer, TimeMixer and TSMixer |
| P | [Nie et al., Table 3](https://arxiv.org/pdf/2211.14730#page=7) and Section 4.1 | Supervised PatchTST/64 and /42, DLinear, FEDformer and Autoformer |
| I | [Liu et al., Table 10](https://arxiv.org/pdf/2310.06625#page=23) | iTransformer, PatchTST, TimesNet, DLinear, FEDformer and Autoformer at 96 inputs |
| D | [Wang et al., Table 2](https://arxiv.org/pdf/2509.25231#page=7) | WDformer at 96 inputs |

[ClockLift means](clocklift_means.csv) contains the four three-seed dataset means and the recorded overall result from the research summary. The accessible summary omits the individual forecasts, seed-level metrics and model implementation. The paper leaves those entries unreported. The two Transformer names FEDformer and WDformer follow the respective cited papers. No result is assigned to an ambiguous standalone “DFormer”.

[Channel diagnostics](ett_context.csv) gives the first Haar detail energy fraction and correlations at lags of 1–21 days. [The analysis script](ett_context.py) runs with the Python standard library. Use the four official [ETT-small CSV files at the specified revision](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small). From this directory, the following creates a separate output and compares it with the archived values.

```sh
python3 ett_context.py /path/to/ETT-small > /tmp/clocklift-context.csv
diff -u ett_context.csv /tmp/clocklift-context.csv
```

The calculation checks channel order and regular spacing in the first 360 days. It uses the same set of target days for each correlation. No model training is involved. To reconstruct a dataset mean from published_ett.csv, group by source, model and dataset and average the four horizons equally. Average the four dataset means for the macro result. Table 4 uses the displayed ClockLift dataset means for relative differences. Appendix B explains the last-digit sensitivity.

## Typesetting

The paper uses the [ICLR 2026 review format](https://iclr.cc/Conferences/2026/AuthorGuide). Extract [the official style archive](https://github.com/ICLR/Master-Template/raw/46ed6f4c6cef5b175dde23639e77d44c3463b230/iclr2026.zip) and place `iclr2026_conference.sty` beside the source. Install pdfLaTeX with Times, AMS packages, booktabs, TikZ, hyperref and latexmk. References are embedded.

```sh
latexmk -pdf -halt-on-error clocklift.tex
```

The [Chinese source](../IMPROVEMENTS.zh.tex) uses XeLaTeX, ctex and Fandol. From the parent directory run `latexmk -xelatex -halt-on-error IMPROVEMENTS.zh.tex`. The two documents have different scopes. The Chinese document discusses development choices.

The official [ICML](https://icml.cc/Conferences/2026/AuthorInstructions) and [NeurIPS](https://neurips.cc/Conferences/2026/MainTrackHandbook) templates are separate. The [research paper writing guide](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/research/research-paper-writing/SKILL.md) informed the separation of claims and controls. The repository identifies the contributors. Only the English manuscript is formatted for anonymous review.
