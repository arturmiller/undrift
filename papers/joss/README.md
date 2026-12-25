# undrift, the library

A short paper in the format of the [Journal of Open Source Software](https://joss.theoj.org) (JOSS).
[Read it](https://github.com/arturmiller/undrift/releases/download/papers/undrift.pdf), or see the source in [paper.md](paper.md). Draft of December 2026, not submitted.

## Repeat it

- `uv run papers/joss/example.py` runs the code printed in the paper on 24 simulated drives, draws the
  figure and prints the two errors (0.90 m and 0.16 m). It takes 5 to 10 minutes on two cores. A test runs the
  same code on every change.
- The numbers from real drives come from [the other paper](../withheld-tuning/README.md).
- The times per IMU reading come from `uv run examples/compare.py 8`.
- GitHub builds the PDF with the tool of JOSS on every change. With
  Docker: `docker run --rm -v $PWD/papers/joss:/data -e JOURNAL=joss openjournals/inara`

## Before a submission

What JOSS [asks for](https://joss.readthedocs.io/en/latest/submitting.html) and is still missing:

- [ ] More than six months of public history with ongoing development. The repository has been
      public since 23 December 2026, so the end of June 2027 at the earliest.
- [ ] Evidence that the library is used for research
- [ ] Releases, and a CONTRIBUTING file
- [ ] The author has reviewed code and text, and the AI usage disclosure says so
- [ ] Affiliation, ORCID and a statement on financial support
