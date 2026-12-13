# Changelog

All notable changes to pymetrology are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `evaluation`: Type A and Type B evaluation of standard uncertainty with
  degrees of freedom (GUM 4.2, 4.3, G.4.2); probability distribution of each
  input quantity for the Monte Carlo method.
- `propagation`: law of propagation for uncorrelated and correlated inputs
  (GUM 5.1, 5.2), several output quantities (JCGM 102 6.2),
  Welch–Satterthwaite effective degrees of freedom and expanded uncertainty
  (GUM G.4, G.6).
- `montecarlo`: propagation of distributions (JCGM 101), probabilistically
  symmetric and shortest coverage intervals, validation of the GUM framework.
- `calibration`: least-squares calibration functions linear in their
  parameters with uncertainty in y or in x and y, chi-squared test, inverse
  evaluation (GUM H.3, ISO/TS 28037); Steinhart–Hart thermistor calibration
  with selection of the number of terms by a chi-squared rule.
- Verification tests against GUM H.1, H.2 and H.3 and JCGM 101 9.2.
- Community guidelines: CONTRIBUTING, CODE_OF_CONDUCT, issue and pull
  request templates.
- Design note `docs/design/uncertainty.md`.

### Changed

- SciPy is now a dependency.
- Python 3.9 is no longer supported.

## [0.1.0]

### Added

- `adc`: resolution, quantisation uncertainty, static noise and sine-fit ENOB
  of analogue-to-digital converters.
