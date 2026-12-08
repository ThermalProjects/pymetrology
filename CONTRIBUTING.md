# Contributing to pymetrology

Thank you for your interest in pymetrology. Bug reports, questions,
documentation fixes and code contributions are welcome.

## Reporting a bug or asking a question

Open an issue at <https://github.com/ThermalProjects/pymetrology/issues> and
use the matching template. For a bug, include:

- the pymetrology, Python and NumPy versions;
- a minimal script that reproduces the problem, with a small data sample if
  the problem depends on measured data;
- the output you expected and the output you obtained.

If the problem concerns data from a specific acquisition chain, also state the
board, the ADC resolution, the reference voltage and the sampling frequency.

## Development set-up

```bash
git clone https://github.com/ThermalProjects/pymetrology.git
cd pymetrology
python -m pip install -e ".[dev]"
python -m pytest
```

All tests must pass before a pull request is merged. The continuous
integration runs the test suite on Linux, Windows and macOS with Python
3.10–3.14.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Keep each pull request focused on one change.
3. Add or update tests for any change in behaviour (see below).
4. Update the docstrings, the README and `CHANGELOG.md` when the public API
   or the behaviour changes.
5. Open a pull request and fill in the template.

## Metrological requirements

pymetrology is used to report measurement results, so every numerical function
must be traceable to a published method:

- Each function cites the clause of the document it implements, for example
  JCGM 100:2008 (GUM), JCGM 101:2008, ISO/TS 28037, IEEE Std 1241 or
  NIST SP 1065.
- Each function is tested against a worked example from that document, a
  closed-form result or reference data, with tolerances that reflect the
  agreement actually measured.
- Terminology follows the International Vocabulary of Metrology (VIM,
  JCGM 200:2012): for example *standard uncertainty*, *expanded uncertainty*,
  *coverage factor*, *measurand*.

## Code style

- Follow PEP 8 and use type hints in public functions.
- Write docstrings in NumPy style and state the units of every quantity.
- Use plain, descriptive names for parameters (for example `vref`, `bits`,
  `fs`).

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md). By
participating, you agree to abide by its terms.
