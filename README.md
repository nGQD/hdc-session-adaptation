# Gradient-free hyperdimensional session adaptation

Code and recorded results for **Gradient-Free Hyperdimensional Session Adaptation of a Causal Recurrent Intracortical Decoder**.

A frozen causal recurrent decoder adapts through a prior-centered correction on random phasor features. Corrections are fitted in closed form and retrieved by recording-session tag. The study compares fourteen methods starting from the same pretrained backbone on the FALCON human reaching (H1), monkey muscle activity (M1), and monkey finger movement (M2) tasks. Gradient baselines update their designated parameters; closed-form methods keep the backbone frozen.

Session-tagged methods retrieve a stored correction or model copy by session tag, and untagged methods serve all sessions with one parameter set. Conditional on the recorded sessions, at an analysis tolerance of 0.03 in the coefficient of determination and after multiplicity correction, the final held-out accuracy of the proposed method is non-inferior to session-tagged full-network and readout fine-tuning (FT-full-tag and FT-readout-tag) in all six comparisons under the primary selection, and in the four comparisons on M1 and M2 also under the duration-matched selection. Stream accuracy meets the same criterion in all six comparisons under both selections. Its adaptation uses 3.0 to 68.7 times fewer multiply-accumulate operations than FT-full-tag across tasks and selections. The records include the full accuracy, retention, cost, and measured-resource comparisons.

## Reproduce the analyses

Run commands from this repository's root. The supplied records are sufficient to regenerate the statistics, tables, figures, and supplement without neural recordings, checkpoints, or a GPU.

```sh
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-records.txt
make check-records
make analysis
```

The supplement also requires `pdflatex` with the standard LaTeX packages used in `build_supplement.py`. On Debian or Ubuntu, these are provided by `texlive-latex-extra` and `lmodern`. Matplotlib uses an installed serif font or its bundled fallback.

`make analysis` runs its stages sequentially. Individual targets are available:

| Target | Output |
| --- | --- |
| `check-records` | Validates the supplied study, source identities, recorded resource and timing measurements, and the records of the individual analyses |
| `stats` | Statistics and endpoint analyses |
| `tables` | Ten tables in `ieee_access/src/tables/` |
| `figures` | Main and supplementary plots in `ieee_access/src/figures/` |
| `supplement` | `ieee_access/supplementary_material/supplement.pdf` and its source records |

Set `PY=/path/to/python` to use another environment. The analysis uses 10,000 bootstrap resamples and the recorded random seeds. Run `make check-manifest` before `make analysis`, because `make stats` rewrites the statistics records in place. Their mixed-model estimates can differ from the supplied records in the ninth decimal place with another linear-algebra library; every table stays the same.

After `make tables`, the tests below check the generated tables and the supplement sections against the records. They need `pytest`.

```sh
.venv/bin/python -m pytest ieee_access/experiments/test_paper_tables.py ieee_access/experiments/test_analysis_tables.py ieee_access/experiments/test_supplement_sections.py
```

## Repository layout

| Directory | Contents |
| --- | --- |
| `mjcs/code/` | Decoder, training, and statistical implementation |
| `mjcs/results/` | Experiment records and data manifests |
| `mjcs/environment/` | Pinned top-level packages of the experiment environment |
| `mjcs/submission/` | Calibration-artifact fitting and causal benchmark decoder |
| `ieee_access/experiments/` | Smaller-system solver, controls, confirmed baseline search, sensitivity experiments, resource measurements, session analyses, and analysis tools |
| `ieee_access/experiments/results/revised_study/` | Authoritative stream, selection, and data-dose records for the manuscript |
| `ieee_access/experiments/results/revised_endpoint/` | Endpoint-specific non-inferiority and margin analyses |
| `ieee_access/experiments/results/tolerance_yardsticks/` | Reference scales for the 0.03 tolerance |
| `ieee_access/experiments/results/session_cost/` | Adaptation, decoding, and session-total MAC counts |
| `ieee_access/experiments/results/session_diagnostics/` | Fit, previous-correction, and state-restart diagnostics of the held-out sessions |
| `ieee_access/experiments/results/label_dose/` | Label-dose streams in the labels and duration designs |
| `ieee_access/experiments/results/label_count_dose/` | M1 label-dose streams with the labeled prefix bins kept by count |
| `ieee_access/experiments/results/overlap_segments/` | Duplicated H1 minival bins and the streams scored without them |
| `ieee_access/experiments/results/matched_selection/` | Duration-matched selection and its outer evaluation |
| `ieee_access/experiments/results/matched_endpoint/` | Non-inferiority analyses under the duration-matched selection |
| `ieee_access/experiments/results/matched_diagnostics/` | Fit diagnostics of the M2 held-out sessions at the duration-matched selection |
| `ieee_access/experiments/results/session_timing/` | Session adaptation times and per-bin decoding latency |
| `ieee_access/experiments/results/article_figures.json` | Figure numbers and captions of the manuscript, used by the supplement |

`revised_study` assembles the records behind the manuscript and lists the source and SHA-256 checksum of each. The records of the gradient methods come from the confirmation of their configurations in `baseline_robustness/` and from the training-budget and data-dose runs at the confirmed configurations in `confirmed_sensitivity/`; every other record comes from `mjcs/results/`. The adaptation-epoch curves in `mjcs/results/epochs/` (FT-full, FT-readout-tag, and Replay; 5 seeds) are plotted by `f8_epochs` in `mjcs/code/figures.py` and enter no manuscript analysis. The scripts in `ieee_access/experiments/` record the hashes of their sources. Two reruns reproduce stored records: `efficient_closed_form` refits Closed form, Closed form (zero prior), HDC, HDC (zero prior), and HDC-bound for every task and seed, with score differences of at most 1.2e-7, and `overlap_segments` reruns the 14 shared-backbone methods on H1 for every seed and reproduces each accuracy matrix of `revised_study` exactly. In `matched_selection`, the raw outer records count the adaptation MACs of the closed-form methods for the feature-space solve, and the stream records count them as the manuscript does.

## Run the experiments

The recorded workstation used Python 3.10.20, PyTorch 2.5.1 with CUDA 12.4, and an NVIDIA GeForce RTX 4080 Laptop GPU. Install the experiment environment and the benchmark loader before fitting models:

```sh
.venv/bin/python -m pip install -r mjcs/environment/requirements.lock
.venv/bin/python -m pip install falcon-challenge==1.0.2
make data
```

The study environment installed the same benchmark release in editable mode from a checkout in `falcon-challenge/`. For container builds, clone the benchmark source into `falcon-challenge/` before downloading data; see `mjcs/submission/README.txt`.

The data target downloads the draft versions of DANDI datasets 000954 (H1), 000941 (M1), and 000953 (M2) to `falcon-challenge/data/`. `mjcs/results/provenance/manifest_*.json` pins every file of the study by its SHA-256 checksum. `make cache` writes these manifests again from the downloaded files, so `git diff mjcs/results/provenance` lists any file that differs from the study data.

Download [the released checkpoints](https://github.com/nGQD/hdc-session-adaptation/releases/download/v1.0/checkpoints.tar.gz) and extract them **inside `mjcs/`**, so the files occupy `mjcs/results/checkpoints/`. The archive has SHA-256 `460031f0e4e504ff5592647a4734d8d023417b340e4dc0c0c0738619ee6dcc84`, and the experiment records identify the exact checkpoint hashes.

```sh
make experiments
make resources CPU_AFFINITY=0,2,4,6
make analysis
```

`make experiments` runs the feature controls, solver checks, confirmed gradient search, sensitivity experiments, and study assembly using the released checkpoints. It does not retrain the backbone. Runners validate and reuse completed records; to perform new fits, first move the corresponding completed result directories aside. Keep `engine.py`, `run.py`, `model.py`, and `data.py` in `mjcs/code/` and the selection files in `mjcs/results/selection/` unchanged: the confirmation plan records their hashes.

Resource measurements must run after the fitting workers have stopped. For fresh timing measurements, move the completed `ieee_access/experiments/results/resources/` directory aside before running `make resources`. The affinity above selects four distinct performance cores on the reported workstation; choose suitable logical processor IDs on another machine. The benchmark records prefix-inclusive adaptation time, GPU tensor allocations, and processor resident memory separately.

The shared-backbone records in `mjcs/results/` come from `mjcs/code/run.py`, and those of the FALCON reference decoders from `mjcs/code/falcon_baselines.py` with the commands in `mjcs/code/README_runs.txt`. To repeat the shared-backbone selection and streams:

```sh
cd mjcs
../.venv/bin/python code/run.py select
bash code/pipeline.sh h1
bash code/pipeline.sh m1
bash code/pipeline.sh m2
```

`pipeline.sh` runs the stages of one task. Both commands load the released checkpoints and reuse completed records.

The session analyses run one script each and write the folder of the same name under `ieee_access/experiments/results/`:

| Target | Output |
| --- | --- |
| `yardsticks` | `tolerance_yardsticks/` from the supplied records, after `make stats` |
| `cost` | `session_cost/` from the checkpoints |
| `diagnostics` | `session_diagnostics/` |
| `dose` | `label_dose/` |
| `count-dose` | `label_count_dose/`, after `make dose` |
| `overlap` | `overlap_segments/` |
| `matched` | `matched_selection/` and `matched_endpoint/`, after `make experiments` |
| `matched-diagnostics` | `matched_diagnostics/`, after `make matched` |
| `timing` | `session_timing/`, after `make resources` |

All targets but `yardsticks` and `cost` need the checkpoints and a GPU, and all but `timing` among them also the recordings. Like `make resources`, run `make timing` after the fitting workers have stopped, with the same `CPU_AFFINITY`. A task with T held-out sessions uses 2T fresh timing processes per method, each adapting the sessions in rotated order after a separately timed start-up pass, so every session is adapted first twice.

## Hidden-test decoder

The selected hidden-test records are H1 submission 586729, M1 submission 586750, and M2 submission 586751. M1 uses the selected 4096-dimensional code. The completed-status and artifact checks are recorded in `ieee_access/experiments/results/hidden_m1_selected/selected_hidden_test_verification.json`.

`mjcs/submission/fit_corrections.py` fits calibration corrections, and `mjcs/submission/decoder.py` runs causal inference. See `mjcs/submission/README.txt` for commands and container inputs. The [released decoder artifacts](https://github.com/nGQD/hdc-session-adaptation/releases/download/v1.0/decoder_artifacts.tar.gz) contain the selected models. Extract the archive inside `mjcs/`; use `mjcs/submission/artifacts/h1/`, `m1/`, and `m2/`. The selected M1 directory is `m1/`, with the 4096-dimensional code.

## Checksums and license

`MANIFEST.sha256` records the files in this release. Check the downloaded tree before regenerating outputs with `make check-manifest`.

Study code is distributed under [AGPL-3.0](LICENSE). The neural recordings retain their original data-use terms and are downloaded from DANDI rather than redistributed here.
