# Results

Every number in the README or anywhere else appears here first, with the command that produced it.

| Date | Commit | Data (history / alerts) | Metric | Value | Command |
|---|---|---|---|---|---|
| 2026-12-29 | before first commit | `2761b1a2` / `37db1f29` | PSI, December against March to May: amount / hour / category | 0.000 / 0.000 / 0.001 (stable) | `make drift` |
| 2026-12-29 | before first commit | `2761b1a2` / `37db1f29` | PSI, December with amounts in cents: amount / hour / category | 7.698 / 0.000 / 0.001 (amount: drift) | `make drift` |
| 2026-12-30 | before first commit | none (tests use fixtures) | Tests, line coverage | 26 passed, 83.4% (gate 80%) | `make test` |
| 2026-12-30 | before first commit | none | Container: size, health route with no AWS credentials | 796 MB, `/ping` returns `Healthy` | `make smoke-image` |
| 2026-12-30 | before first commit | `2761b1a2` / `37db1f29` | Container: MCP tools over stdio on the mounted data | 3 tools listed, `get_alert` returns the alert | `docker run` with `data/` mounted, `tools_client()` |

No agent results yet: `make eval` needs a personal AWS profile with Bedrock model access.

## Method notes

- **Data:** synthetic Sparkov card transactions, built by `make data` from `../aws_ml` (500 labeled alerts, the 90 days of card history before each). Hash: first 8 characters of the file's SHA-256.
- **Eval cases:** 20 alerts from the holdout cards, 10 fraud and 10 legitimate, fixed seed (`evals.pick_cases`).
- **Flagged:** a decision of `block` or `verify`. Recall and precision count flagged cases against the label.
- **Invented numbers:** a number in a reason that matches no number in the alert facts, the card history or the guidelines, allowing for rounding. It catches made-up numbers, not real numbers used wrongly.
- **Judge:** a separate model sees the facts and the case, never the label, and answers pass or fail with one sentence.
- **Agreement:** the judge against your own pass/fail labels on the same cases, as a share and as Cohen's kappa.
- **PSI:** quantile bins of the reference period (10 for amount and hour), category shares for category. Below 0.1 stable, 0.1 to 0.25 watch, above 0.25 drift.
- **Why December is stable:** the synthetic data has no seasonal shift, so only an injected change (amounts in cents) shows drift.
