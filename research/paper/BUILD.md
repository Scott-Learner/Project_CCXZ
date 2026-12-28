# Building the anonymous manuscript

[Read the paper](README.md) or use [clocklift.tex](clocklift.tex) as the source of record. The GitHub preview includes navigation links that are absent from the anonymous manuscript.

The source targets the [ICLR 2026 author guide](https://iclr.cc/Conferences/2026/AuthorGuide) and its [official template](https://github.com/ICLR/Master-Template/raw/master/iclr2026.zip). Place the source in the extracted directory containing `iclr2026_conference.sty`. With a LaTeX distribution containing the Times fonts, AMS packages, booktabs and hyperref, run the following there.

```sh
latexmk -pdf -halt-on-error clocklift.tex
```

References are embedded. Two passes of pdflatex also resolve the references. No model execution or dataset access is involved. The [English PDF](clocklift.pdf) contains 5 pages including references and the appendix. Run-level implementation details listed in the reproducibility statement are outside this documentation branch.

## Chinese report

The [Chinese PDF](../IMPROVEMENTS.zh.pdf) contains 5 pages. To typeset [its source](../IMPROVEMENTS.zh.tex) from the research directory, run the following with XeLaTeX, ctex and the Fandol fonts installed.

```sh
latexmk -xelatex -halt-on-error IMPROVEMENTS.zh.tex
```

## Venue choice

The conferences have separate templates. ICLR permits nine pages of main text at submission. [ICML 2026](https://icml.cc/Conferences/2026/AuthorInstructions) permits eight and requires its own format and impact statement. [NeurIPS 2026](https://neurips.cc/Conferences/2026/MainTrackHandbook) permits nine and requires its checklist. The manuscript uses ICLR review mode. Only the compiled anonymous manuscript is intended for anonymous review. The surrounding GitHub repository identifies its contributors.

The [Research Paper Writing guide](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/research/research-paper-writing/SKILL.md) informed the separation of empirical claims, controls and limitations. Conference instructions govern formatting.
