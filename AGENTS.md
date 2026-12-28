# Maintaining the Muse Triad release documentation

Use **Muse Triad** for the project, **Muse Glimmer 1.5 30B** for the model and the original release names for historical builds. Keep the [logo](docs/assets/triad.svg) and [project banner](docs/assets/muse-triad.svg) consistent.

The front-page chart and table require equal counts and at least two observations per build. Keep unbalanced and single observations in the benchmark archive. Test the public CLI and update SETUP.md when the installation path changes.

When you change the recommended release, measured performance, hardware requirements or serving behavior, update the project page in the same change. Use [the benchmark protocol](docs/BENCHMARKS.md#updating-the-results).

- Keep the original Scream measurements and earlier release evidence intact. Distinguish upstream features from fork-specific changes and identify the baseline, date and prompt mix for every comparison.
- Add anonymized timing records for a verified release and regenerate the README table and chart with `python3 tools/render_benchmarks.py`. Run the same command with `--check`. Never fill a missing result with a projection or present a prior build's result as a new measurement.
- Record test coverage, regressions, resource costs and rollback in [release history](docs/RELEASES.md). Update setup and engineering notes when their assumptions change. If verification is incomplete, keep the last measured release on the front page and label new behavior experimental.
- Keep credentials, user conversations, raw operational logs, weights, local machine identifiers and host administration scripts outside the repository. A documentation update does not authorize a deployment, a new benchmark on a shared server or a change in visibility.
