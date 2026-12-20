# XGB-MPC: Efficient and Secure Vertical Federated XGBoost Training with Multi-Party Computation

This directory contains the experiment code for XGB-MPC, its no-index ablation, SGBoost, SGBoost+, EzBoost and plaintext XGBoost. The launcher uses the recorded experiment profiles in `config/suites.json`. It does not download data or install system packages.

## Quick start

Preview the schedule without training or creating experiment outputs:

```bash
python3 run.py all --plan-only
```

Run all commands from the directory containing `run.py`. Bank, Credit Card and California Housing are included in `data/raw/`. **SUSY is not bundled.** Before running `all`, `main`, `plaintext` or `susy500`, download the original `SUSY.csv.gz` from the UCI Machine Learning Repository and place it in `data/raw/` without decompressing it. The `sgboost`, `ablation`, `credit` and `housing` stages do not require SUSY.

To set up Python on Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.26,<3' \
    'scikit-learn==1.7.1' \
    'xgboost==3.1.0' \
    'tenseal==0.3.16' \
    'pycryptodome>=3.20' \
    'pandas>=2.1' \
    'matplotlib>=3.8'
```

To run only the plaintext classification baselines, use `python run.py plaintext`. For the full benchmark, install the native dependencies listed below first. The launcher builds the experiment binaries and runs all eight stages in order:

```bash
python run.py all
```

This is a full benchmark, not a smoke test. The network profiles run serially on Linux, sharing eight logical CPUs across roles. Each job has a 36 GiB sampled process-tree memory limit and an 86,400-second timeout. The 500-tree experiment alone transfers about 1 TB of application data between local processes. Use a dedicated host with sufficient memory and disk space.

## Inputs and native dependencies

- Keep `bank-full.csv`, `default of credit card clients.csv`, `SUSY.csv.gz` and `california_housing.csv` in `data/raw/`. The launcher checks the exact file hashes in `config/inputs.json`. The Credit input is CSV, not an Excel workbook. Housing is a headerless 20,640-row CSV with eight features followed by the target. SUSY uses the original compressed five-million-row file; the runner samples 1,250,000 rows with seed 42 before splitting.
- Use Python 3.12, CMake, a C++17 compiler with OpenMP, Boost headers and OpenFHE 1.4.2. Set `OpenFHE_DIR` to the directory containing `OpenFHEConfig.cmake` if it is not on the CMake search path. The Linux benchmark used OpenFHE built with `WITH_OPENMP=OFF` and enabled OpenMP in the XGB-MPC targets.
- For SGBoost, set `JAVA_HOME` to JDK 17. The launcher builds the adapted Java sources, not an upstream JAR. SGBoost+ is a separate BFV implementation using TenSEAL.
- For EzBoost, install Eigen3, cppzmq, ZeroMQ, OpenSSL and EzPC SCI built with `SCI_ONLY_OT=ON`. Set `SCI_DIR` to the directory containing `SCIConfig.cmake`. `config/SCI.sha256` records the experiment's SCI source hashes, not binaries. The experiment version of `src/cleartext_library_float.h` includes `<cstdint>`. SCI is not bundled.
- If plotting uses a separate environment, export `PLOT_PYTHON` as the absolute path to its Python executable with Matplotlib and NumPy installed.

## Individual stages

Use `python run.py STAGE` or add `--plan-only` to inspect a stage. For example, to preview and then run the 500-tree SUSY experiment without running the other stages:

```bash
python run.py susy500 --plan-only
python run.py susy500
```

| Command | Workload |
| --- | --- |
| `python run.py main` | 72 jobs: XGB-MPC and SGBoost+ on Bank, Credit and SUSY; EzBoost on Bank and Credit. |
| `python run.py sgboost` | 18 Java SGBoost jobs on Bank and Credit. |
| `python run.py ablation` | 18 Bank and Credit jobs with cross-feature indexing disabled but tree-level reuse retained. A separate work tree and executable are built under `artifacts/no_index_work/`. |
| `python run.py credit` | Three repeats at each of (6 levels, 3 passive parties) and (3 levels, 1 passive party). Retry only unsuccessful jobs once. The plots use the median of the three successful measurements per metric. |
| `python run.py susy500` | One 500-tree run on one million training rows, four levels, three passive parties, 100 MB/s and 10 ms one-way delay. |
| `python run.py plaintext` | Six-tree XGBoost classification on Bank, Credit and SUSY. |
| `python run.py housing` | California Housing regression using plaintext XGBoost and the separate six-role local XGB-MPC implementation. Evaluate every 20 trees through 100, verify splits and generate Fig. 5. No network timing is reported for this stage. |
| `python run.py plots` | Generate Figs. 6–8 from the completed `main`, `sgboost`, `ablation` and `credit` stages. |

The default comparison uses 20 MB/s per sender and 30 ms one-way application-layer delay. It varies levels 2–6, trees 2–6 and passive parties 1–5 around a six-tree, three-level, three-passive-party baseline. Levels include the root. Tree sweeps use cumulative checkpoints, not separate training runs. Overlapping configurations share one measurement. The fixed parameters are 16 bins, learning rate 0.3, lambda 1, gamma 0 and seed 42. Network runs use a single host, not a physical multi-host deployment.

`python run.py original-plan --plan-only` shows the original 108-job comparison schedule, which was not completed as a single suite. `all` runs the reported subset and separate SGBoost schedule instead. Subsequent profiles reuse compatible partitions from `main` when present, otherwise they prepare them from the raw inputs.

## Outputs

Network plans, job status and measured CSV files are under `artifacts/revision/<stage>/`. The controller checks source and configuration consistency on resume. Inspect failures before retrying; use a clean working directory for an independent run. Predictive metrics and numerical checks go to `artifacts/predictive/`; figures go to `artifacts/`. Do not publish this directory: intermediate files may include party inputs, private material, models and predictions.
