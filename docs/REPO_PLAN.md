# Repository plan

How experimentation work is organized across GitHub repos.

## Target structure

| Repo | Scope | Status |
|---|---|---|
| **experimentation_ab_testing** (this repo) | Randomized controlled experiments (A/B tests): design, analysis, sequential monitoring, apps | Active |
| **causal_inference_observational** | Uncontrolled / quasi-experiments: diff-in-diff, synthetic control, propensity scores, market matching, regression discontinuity, Bayesian structural time series | Active; diff-in-diff and propensity scores done, rest in its `docs/ROADMAP.md` |
| **sample-size-calculator-ab-test** | Test planning tools: Streamlit power calculator and MCP server, both deployed as Databricks Apps | Active; keep (was to be archived) |
| **Experimentation_guide** | Docs and reading list covering both areas; links to the code repos | Existing, to refresh |

### This repo's layout

```
src/abtest/                   core library, single source of truth for the math
apps/sequential_monitor/      Dash app (copied from sequential_testing_tool)
apps/sample_size_calculator/  Dash app (copied from sample-size-calculator-ab-test)
tests/                        library tests
docs/                         plans and notes
```

## Migration steps

1. [x] Copy `sequential_testing_tool` and `sample-size-calculator-ab-test` into `apps/` unchanged.
2. [ ] Rewire both apps to import `abtest` instead of their own copies of the math
       (`apps/sequential_monitor/core/`, `apps/sample_size_calculator/calculator.py`);
       move any method the library lacks (e.g. continuous-metric mSPRT, Bayesian t-posterior) into `src/abtest/`.
3. [ ] Bring the apps under ruff and pytest.
4. [x] Create `causal_inference_observational` with the same layout (`src/causal/`, `tests/`, CI, CLAUDE.md).
5. [ ] Refresh `Experimentation_guide` README to point to the code repos.
6. [ ] Later: archive the old repos with a "moved to ..." note
       (`sequential_testing_tool`, `All_in_R`). Not `sample-size-calculator-ab-test`: its Databricks
       Apps deploy from that repo.
       Check `All_in_R/r_in_a_nutshell.pdf` before keeping it public (likely copyrighted book).

Untouched: `sc-agent-skills-files` (course material, unrelated).

## Open decision: sample size math

Sample size is implemented three times, so results can drift apart:

| Implementation | Used by |
|---|---|
| `src/abtest/sample_size.py` (this repo) | The `abtest` library |
| `calculator.py` | The Dash app, here in `apps/sample_size_calculator/` and in `sample-size-calculator-ab-test` |
| `power_core.py` in `sample-size-calculator-ab-test` | The Streamlit app and the MCP server (copy kept in sync by a test) |

Step 2 covers only the Dash app. Still to decide: whether `power_core.py` moves into `abtest`, or stays
separate with a test that the two agree. `power_core.py` needs `statsmodels`; `abtest` depends only on
numpy and scipy.
