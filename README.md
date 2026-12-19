# ForecastForge

ForecastForge is a local probabilistic forecasting lab for regularly spaced numeric time series. It builds lag and calendar features, runs a walk-forward holdout, trains quantile regressors, and widens the forecast band with a conformal residual calibration step.

## Docker

```sh
docker build -t forecastforge .
mkdir -p reports
docker run --rm -v "$PWD/samples:/data:ro" -v "$PWD/reports:/reports" forecastforge /data/demand.csv --timestamp timestamp --value value --horizon 7 --output /reports/report.json
```

## Input and method

The CSV needs a timestamp column and a numeric value column. Timestamps are sorted and expected to be regularly spaced. The model uses lag 1, lag 7, a rolling mean, trend position, and weekly sine/cosine terms. A median Gradient Boosting model produces the central forecast; quantile models and a conformal residual quantile produce the interval.

The final report includes a held-out walk-forward MAE, MAPE, interval coverage, and the next horizon. These metrics are only meaningful for a series with enough history and a stable sampling cadence. Forecast intervals are empirical uncertainty bands, not guarantees.

The included data is synthetic and intended to exercise the pipeline, not establish production accuracy.

## Browser preview

Open `index.html` for a static preview. It reads a local CSV and shows cadence, trend, range, and a short data-quality checklist. The full model runs through Python or Docker.

## License

MIT. See [LICENSE](LICENSE).

---

## Architecture & Repository Map

```mermaid
flowchart TD
    root["forecastforge"]
    root --> n0["samples/ (2 files): Project file"]
    root --> n1[".github/ (1 files): GitHub Actions workflows"]
    root --> n2["reports/ (1 files): Evaluation"]
    root --> n3[".dockerignore: Project file"]
    root --> n4[".nojekyll: Project file"]
    root --> n5["app.js: JavaScript module"]
    root --> ci[".github Workflows (CI)"]
```

## Project Overview

| Attribute | Details |
| --- | --- |
| **Repository** | `forecastforge` |
| **Status** | Active repository |
| **Files (tracked scope)** | 15 |
| **Primary Languages** | HTML (1), CSS (1), Python (1), JavaScript (1) |
| **Tests** | None detected |
| **CI / Workflows** | GitHub Actions |
| **License** | Present (`LICENSE`) |

## Repository Structure

| Path | Type | Files | Purpose |
| --- | --- | ---: | --- |
| `.github/` | Directory | 1 | GitHub Actions workflows and templates |
| `reports/` | Directory | 1 | Evaluation and audit reports |
| `samples/` | Directory | 2 | Project directory |
| `.dockerignore` | File | 1 | Project file |
| `.gitignore` | File | 1 | Git ignore rules |
| `.nojekyll` | File | 1 | Project file |
| `app.js` | File | 1 | JavaScript module |
| `Dockerfile` | File | 1 | Container image definition |
| `forecastforge.py` | File | 1 | Python source module |
| `index.html` | File | 1 | Web application entry page |
| `LICENSE` | File | 1 | License terms |
| `README.md` | File | 1 | Project documentation |
| `requirements.txt` | File | 1 | Python dependency manifest |
| `styles.css` | File | 1 | Stylesheet |

## Quick Reference Commands

| Task | Command |
| --- | --- |
| **Install dependencies** | `pip install -r requirements.txt` |
| **Local preview** | `python3 -m http.server 8000` |
