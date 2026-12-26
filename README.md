# sCT-RDT · Before the Spectrum

**How many Type Ibc supernovae can a limited follow-up programme recover?** In the primary chronological study, the physical ranker selected **29 Type Ibc events in 62 reviews** from 2,029 ZTF transients. The released Superphot+ model found the same number. A matched nested-sampling refit found 25. The paired confidence interval included zero, so the study did not establish a winner.

[Software license](#software-license) · [Latest results](https://github.com/suryap3105/sCT-RDT/blob/main/RESULTS.md) · [Branch index](#branch-index) · [Offline check](#offline-check) · [Archive recovery](#archive-recovery) · [Research history](#research-history)

This archive follows the Scaled Continuous-Time Rotary Damped Transformer (sCT-RDT), PHASE and PHASE-ZTF, the Observation-Aware Evidence Network (OANet), and the later physics-informed prioritization experiments. The last research package is titled *Before the Spectrum — A Physics-Informed Search for Rare Supernovae in Astronomical Surveys*. Some earlier packages use *Ranking the Rare*. The published code and tables describe retrospective research. A review means a model-selected place on a list. The study did not obtain 62 new spectra.

## What is on each branch

* [`main`](https://github.com/suryap3105/sCT-RDT/tree/main) is the latest snapshot. Start with `RESULTS.md` for the final analysis, `verify_results.py` for the arithmetic and the tables below for the historical estimates.
* The 97 numbered `version/` branches follow the recorded research sequence. **001 is newest**. Each contains a branch-specific `RESULTS.md`, the shared project README and the public files accumulated up to that stage. Earlier studies sometimes ran in parallel. The numbers order the research record and do not assert exact start times. Git commit dates for the import record archiving activity.
* The four `original/` branches preserve the actual March 2026 Git commits, including the previous tip of `main`. They retain their original documentation. A later object-level sampling correction superseded the early training transcripts.
* [`data`](https://github.com/suryap3105/sCT-RDT/tree/data) contains the encrypted workspace, Git LFS parts, their SHA-256 inventory and a recovery utility. It has a separate history. A public GitHub branch does not restrict access to its contents. Only the ciphertext is public.
* The 12 early PHASE versions marked **record** have no standalone implementation in the saved workspace. Their branches preserve the available account of the experiment, including grouped comparisons when the original notes reported several versions together. No missing fit or prediction has been recreated.

## Main results

A parent is a distinct physical transient. The target combines Ib, Ib/c, Ic and Ic-BL. IIb counts as a control here. The two evaluations below use different populations and selection rules. Their yields should be interpreted separately.

| Evaluation | Ranking method | Ibc found / reviews | Precision | Recall | Enrichment |
|---|---|---:|---:|---:|---:|
| Jan 2024–Jun 2026 | Physical ranker (PR, P0′) | **29 / 62** | 46.8% | 26.6% | 8.71× |
| Same 2,029 parents | Released Superphot+ | 29 / 62 | 46.8% | 26.6% | 8.71× |
| Same 2,029 parents | Matched nested refit | 25 / 62 | 40.3% | 22.9% | 7.51× |
| G7 withheld identities | PR with host features (C2) | **20 / 29** | 69.0% | 54.1% | 17.82× |
| Same 956 parents | PR | 21 / 29 | 72.4% | 56.8% | 18.71× |
| Same 956 parents | Released Superphot+ fold | 14 / 29 | 48.3% | 37.8% | 12.47× |

**Primary chronological study.** The 109 Ibc among 2,029 eligible parents give a 5.37% base rate. PR returned 10, 13 and 6 Ibc across the three periods. Its pooled enrichment interval was 5.0472× to 13.9287×. The lower endpoint narrowly exceeded the prespecified 5× threshold. No individual period cleared it. PR and the released model shared 30 review slots, including 20 Ibc. The difference against the matched nested refit was +4 Ibc (95% interval −4 to +12, p = 0.3874). The comparator refit used the same 893 supported training parents as PR. The released classifier used its own training history.

**Last controlled experiment.** G7 held out 956 identities, including 37 Ibc. The host-augmented C2 model was the prespecified primary arm. Its enrichment interval of 8.72× to 31.22× cleared both thresholds. C2 minus PR was −1 Ibc (−4 to +4). Host information and training history changed together, so the comparison cannot isolate the effect of adding hosts. G7 required two bands, overlapped development seasons and had prior aggregate exposure. It cannot establish performance in a future season.

**Latest exploratory analysis.** PR recovered 3/29 Ib, 16/47 ordinary Ic, 8/29 Ic-BL and 2/4 Ib/c in the chronological sample. One-filter recovery was 1/19 compared with 28/90 for two filters. The selected Ib-to-ordinary-Ic ratio fell from 0.62 to 0.19. Selection changes the observed mix, so these counts cannot estimate intrinsic subtype frequencies. In a separate retrospective sensitivity analysis the day-14 and day-30 versions found 18 and 27 Ibc respectively. Those rerankings use a different analysis and leave the original queues unchanged.

### Evidence on main

| File or directory | What to inspect |
|---|---|
| [Chronological queues](https://github.com/suryap3105/sCT-RDT/blob/main/host_dev/confirmation/results/queues.csv) | Use `scope=pooled` and `k=25` for the main seasonal policy. The combined capacity was 62. |
| [Decision record](https://github.com/suryap3105/sCT-RDT/blob/main/host_dev/confirmation/results/testing.json) and [paired contrasts](https://github.com/suryap3105/sCT-RDT/blob/main/host_dev/confirmation/results/paired.csv) | Prespecified tests, estimates and intervals |
| [G7 outcomes](https://github.com/suryap3105/sCT-RDT/tree/main/g7_round/release/outcomes) | Pooled estimates, paired differences, overlap, misses and contamination |
| [Exploratory audit](https://github.com/suryap3105/sCT-RDT/tree/main/posthoc_audit/tables) | Failure categories and differences between rankings |
| [Sensitivity tables](https://github.com/suryap3105/sCT-RDT/tree/main/manuscript_v3/release/results) | Refit, model-family and observing-window checks |
| [Recovery by subgroup](https://github.com/suryap3105/sCT-RDT/blob/main/results/recovery.csv) | Final figure data from the IEEE Access source package, with normalized line endings |

## Methods and scope

1. **Sequence modelling.** sCT-RDT embeds flux and passband. Normalized observation time rotates queries and keys, a damping term penalizes gaps and a learned term uses measurement error. Early studies tested class balancing, attention pooling and contiguous observation masking. The corrected PLAsTiCC sequence-only macro-F1 was 0.488 on 1,570 simulated objects. It rose to 0.705 with summaries. Transfer to real surveys exposed a large performance gap.
2. **Survey transfer.** PHASE used pulse fits, colour, uncertainty, passband coverage and timing. The experiments separated physical objects, tracked missing observations and compared models under the same observing restrictions. Later PHASE-ZTF work measured average precision and low-false-positive recovery, including failed transfer and calibration tests.
3. **Evidence and validation.** OANet tracked whether repeated measurements, rows and aliases supplied independent evidence. Its later rounds examined drift, uncertainty, catalogue agreement and limited review budgets. Earlier fixed-threshold tests and the simulated quantum experiments are separate from the final PR ranking.
4. **Physical ranking.** Competing light-curve fits describe Ia-like behaviour, radioactive diffusion, a plateau and early cooling. The redshift-blind PR recipe combines 94 descriptors with Extra Trees, LightGBM and logistic components weighted 0.45, 0.35 and 0.20. The resulting margin orders candidates. It is neither a calibrated probability nor a unique physical interpretation. G7 C2 adds host context.
5. **Evaluation.** Precision divides selected targets by filled reviews, recall divides them by all eligible targets and enrichment divides precision by eligible prevalence. The registered enrichment interval combines opposing Wilson endpoints. Exploratory bootstrap intervals address different comparisons. Comparisons should respect each study’s cohort, eligible support, trigger window and capacity.

The chronological gate admitted 108 of 109 Ibc. Of the 102 admitted Ibc with usable physical scores, 73 ranked below capacity. Across the disjoint chronological and G7 samples, all three applicable queues missed 80 of 146 Ibc. Sparse observations and IIb confusion remain important limitations. V11 remained closed.

## Offline check

Use a single-branch checkout to work with the public code and aggregate evidence. Python 3.12 and its standard library are sufficient for this check.

```sh
git clone --single-branch --branch main https://github.com/suryap3105/sCT-RDT.git
cd sCT-RDT
python verify_results.py
```

The check reads the aggregate tables, confirms the six headline yields, recomputes precision, recall and enrichment, and reconciles each breakdown with the 109 eligible Ibc and 29 recoveries. It does not train models, regenerate labels or rerun a sealed study.

### Research environments

Keep historical experiments in separate environments. Requirements vary by stage. The manuscript replay pins NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, LightGBM 4.6.0, threadpoolctl 3.8.0 and PyArrow 20.0.0. Use the supplied requirements for the relevant stage. The original code can refer to sibling folders, pinned commits, checkpoints and platform-specific paths.

For a full offline replay, restore the private workspace first. Use a disposable copy of `manuscript_v3/release`, install its `requirements.txt`, and set `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1. From that copy, run `python code/check_release.py`, then `python code/replay_fits.py` and `python code/compare_queues.py`. The last command rewrites exploratory tables. Compare them with the untouched originals. This replay begins with derived inputs. Raw survey acquisition and posterior regeneration have other dependencies documented in the restored package. Preserve the original outcome joins and frozen queues.

## Archive recovery

The encrypted snapshot contains **206,442 original files (23,905,981,863 bytes)**, including ten local Git repositories, environments, acquisition caches, study inputs, checkpoints, original reports, review materials, historical ZIPs and manuscript formats. It preserves directory entries, the original file paths and a local Python runtime junction. The root README, temporary staging and recovery key were created separately. The archive is a file-level backup. Machine-specific Windows permissions, file ownership and installed system dependencies are outside its scope.

1. Locate the separate private age identity. Keep a second copy in secure storage. The key cannot be recovered from GitHub. Never commit it or paste its contents into an issue.
2. Install Git LFS, age 1.4 or later and Python 3.12 with `zstandard`. Allow space for the LFS download, working copy and approximately 24 GB of restored files. A short local path is best on Windows.
3. In a new folder, replace the example key path below with the private key file. Use a destination that does not already exist.

```sh
git lfs install
git clone --single-branch --branch data https://github.com/suryap3105/sCT-RDT.git sct-archive
cd sct-archive
git lfs pull
python -m pip install zstandard==0.26.0
python restore.py --key /path/to/private.agekey
python restore.py --key /path/to/private.agekey --to ../restored-sct
```

The first invocation checks all encrypted parts and the internal file manifest without extracting. The second recreates the workspace and checks it again. The parts form one age-encrypted Zstandard-compressed tar stream. The restore utility expands duplicate contents to independent files and recreates the internal runtime link. Restore into a private directory and keep credentials and controlled data out of public commits. Use only trusted environments for archived models and serialized Python objects.

## Software license

Copyright © 2026 sCT-RDT contributors.

The original public source code, scripts and software configuration on `main` and the `version/` branches are licensed under the [GNU Affero General Public License, version 3 only](https://github.com/suryap3105/sCT-RDT/blob/main/LICENSE) (`AGPL-3.0-only`). The software comes without warranty to the extent permitted by law.

Commercial use is permitted. If you distribute a modified covered work, you must license it under the same terms and meet the applicable source code requirements. Under section 13, if users interact remotely with your modified version over a network, you must prominently offer those users its corresponding source at no charge.

This software license does not grant rights to research data, results tables, model weights, manuscripts, figures, photographs or the encrypted archive. Third-party materials remain subject to their own terms. The `original/` and `data` branches retain their existing notices.

## Provenance

The public snapshots contain research code and selected aggregate tables. Files containing embedded object records, private paths, correspondence details, provider data, weights, raw photometry, spectra, private review materials, manuscripts and third-party distributions are retained in the encrypted copy. This limits standalone execution of some historical scripts. Consult the original source notes, release rights review and acknowledgements before redistributing material. No archive DOI or journal decision is asserted.

The studies drew on PLAsTiCC, YSE, Pan-STARRS, SDSS, DES, CSP, CfA, [ZTF](https://www.ztf.caltech.edu/), [BTS](https://sites.astro.caltech.edu/ztf/bts/), ATLAS, [ALeRCE](https://science.alerce.online/), [Fink](https://fink-broker.org/), [TNS](https://www.wis-tns.org/), [WISeREP](https://www.wiserep.org/) and related references. The comparator is described in the [Superphot+ paper](https://doi.org/10.3847/1538-4357/ad6a4f) and [model release](https://doi.org/10.5281/zenodo.10798425). Dataset versions, pinned inputs and further credits are retained in the experiment records.

## Branch index

Open a version link to see its result summary and the available evidence at that stage. The **Added** column counts public files first included at that stage. Every imported snapshot also includes the shared README and its own result summary.

| Branch | Experiment | Added |
|---|---|---:|
| [`version/001-before-the-spectrum`](https://github.com/suryap3105/sCT-RDT/tree/version/001-before-the-spectrum) | Before the Spectrum · Subtype recovery and final results | 2 |
| [`version/002-manuscript-v3`](https://github.com/suryap3105/sCT-RDT/tree/version/002-manuscript-v3) | Third analysis · Sensitivity and replay | 21 |
| [`version/003-manuscript-v2`](https://github.com/suryap3105/sCT-RDT/tree/version/003-manuscript-v2) | Second analysis and evidence audit | 9 |
| [`version/004-manuscript-full`](https://github.com/suryap3105/sCT-RDT/tree/version/004-manuscript-full) | First consolidated analysis | 3 |
| [`version/005-posthoc-audit`](https://github.com/suryap3105/sCT-RDT/tree/version/005-posthoc-audit) | Exploratory error audit | 8 |
| [`version/006-g7-round`](https://github.com/suryap3105/sCT-RDT/tree/version/006-g7-round) | G7 · Frozen host ranking | 36 |
| [`version/007-host-exploration`](https://github.com/suryap3105/sCT-RDT/tree/version/007-host-exploration) | Delayed host comparisons | 6 |
| [`version/008-confirmation`](https://github.com/suryap3105/sCT-RDT/tree/version/008-confirmation) | Chronological confirmation | 27 |
| [`version/009-host-dev`](https://github.com/suryap3105/sCT-RDT/tree/version/009-host-dev) | Host development · H0 to H3 | 32 |
| [`version/010-tail-physical`](https://github.com/suryap3105/sCT-RDT/tree/version/010-tail-physical) | Physical ranking · P0′ | 16 |
| [`version/011-verification`](https://github.com/suryap3105/sCT-RDT/tree/version/011-verification) | Two-phase verification | 1 |
| [`version/012-validation`](https://github.com/suryap3105/sCT-RDT/tree/version/012-validation) | Chronological validation | 2 |
| [`version/013-audit`](https://github.com/suryap3105/sCT-RDT/tree/version/013-audit) | Automatic selection audit | 2 |
| [`version/014-risk-control`](https://github.com/suryap3105/sCT-RDT/tree/version/014-risk-control) | Risk control · Calibration | 18 |
| [`version/015-sparse`](https://github.com/suryap3105/sCT-RDT/tree/version/015-sparse) | Temporal ranking and admission | 2 |
| [`version/016-ibc-comparison`](https://github.com/suryap3105/sCT-RDT/tree/version/016-ibc-comparison) | Ibc comparison · Physical hypotheses | 132 |
| [`version/017-oanet-0.9`](https://github.com/suryap3105/sCT-RDT/tree/version/017-oanet-0.9) | OANet 0.9 · Probability and workload | 53 |
| [`version/018-oanet-0.8`](https://github.com/suryap3105/sCT-RDT/tree/version/018-oanet-0.8) | OANet 0.8 · Drift and dropout | 118 |
| [`version/019-observation-aware-v07-4`](https://github.com/suryap3105/sCT-RDT/tree/version/019-observation-aware-v07-4) | OANet 0.7.4 · Closure | 1 |
| [`version/020-observation-aware-v07-3`](https://github.com/suryap3105/sCT-RDT/tree/version/020-observation-aware-v07-3) | OANet 0.7.3 · Provenance | 8 |
| [`version/021-observation-aware-v07-2`](https://github.com/suryap3105/sCT-RDT/tree/version/021-observation-aware-v07-2) | OANet 0.7.2 · Shared calibration | 10 |
| [`version/022-observation-aware-v07-1`](https://github.com/suryap3105/sCT-RDT/tree/version/022-observation-aware-v07-1) | OANet 0.7.1 · Evidence review | 54 |
| [`version/023-observation-aware-v07-atlas`](https://github.com/suryap3105/sCT-RDT/tree/version/023-observation-aware-v07-atlas) | OANet 0.7 · Forced photometry | 3 |
| [`version/024-observation-aware-v07-followup`](https://github.com/suryap3105/sCT-RDT/tree/version/024-observation-aware-v07-followup) | OANet 0.7 · ATLAS follow-up | 3 |
| [`version/025-observation-aware-v07`](https://github.com/suryap3105/sCT-RDT/tree/version/025-observation-aware-v07) | OANet 0.7 · Cohort audit | 23 |
| [`version/026-observation-aware-v06`](https://github.com/suryap3105/sCT-RDT/tree/version/026-observation-aware-v06) | OANet 0.6 · Qualification | 21 |
| [`version/027-observation-aware-v05`](https://github.com/suryap3105/sCT-RDT/tree/version/027-observation-aware-v05) | OANet 0.5 · Evidence resolution | 6 |
| [`version/028-observation-aware-v04`](https://github.com/suryap3105/sCT-RDT/tree/version/028-observation-aware-v04) | OANet 0.4 · Eligibility | 11 |
| [`version/029-observation-aware-v03`](https://github.com/suryap3105/sCT-RDT/tree/version/029-observation-aware-v03) | OANet 0.3 · Evidence verification | 3 |
| [`version/030-observation-aware-v02`](https://github.com/suryap3105/sCT-RDT/tree/version/030-observation-aware-v02) | OANet 0.2 · Transfer | 13 |
| [`version/031-observation-aware-v01`](https://github.com/suryap3105/sCT-RDT/tree/version/031-observation-aware-v01) | OANet 0.1 · Pilot | 7 |
| [`version/032-v10-n8-qualification-102`](https://github.com/suryap3105/sCT-RDT/tree/version/032-v10-n8-qualification-102) | Qualification 1.0.2 · Design | 4 |
| [`version/033-v10-n8-qualification-101`](https://github.com/suryap3105/sCT-RDT/tree/version/033-v10-n8-qualification-101) | Qualification 1.0.1 | 11 |
| [`version/034-v10-n8-qualification`](https://github.com/suryap3105/sCT-RDT/tree/version/034-v10-n8-qualification) | Qualification 1.0.0 | 9 |
| [`version/035-v10-n8`](https://github.com/suryap3105/sCT-RDT/tree/version/035-v10-n8) | V10.N8 · Generalization | 15 |
| [`version/036-v10-n7-baseline`](https://github.com/suryap3105/sCT-RDT/tree/version/036-v10-n7-baseline) | V10.N7 · Locked baseline | 17 |
| [`version/037-v10-n7-review`](https://github.com/suryap3105/sCT-RDT/tree/version/037-v10-n7-review) | V10.N7 · Audit and replay | 14 |
| [`version/038-v10-n7`](https://github.com/suryap3105/sCT-RDT/tree/version/038-v10-n7) | V10.N7 · Residual optimization | 10 |
| [`version/039-v10-n6-review`](https://github.com/suryap3105/sCT-RDT/tree/version/039-v10-n6-review) | V10.N6 · Corrected verification | 6 |
| [`version/040-v10-n6`](https://github.com/suryap3105/sCT-RDT/tree/version/040-v10-n6) | V10.N6 · Low false-positive rates | 19 |
| [`version/041-v10-n5`](https://github.com/suryap3105/sCT-RDT/tree/version/041-v10-n5) | V10.N5 · Envelope identifiability | 25 |
| [`version/042-v10-n4`](https://github.com/suryap3105/sCT-RDT/tree/version/042-v10-n4) | V10.N4 · Calibration stability | 19 |
| [`version/043-v10-nppp`](https://github.com/suryap3105/sCT-RDT/tree/version/043-v10-nppp) | V10.N+++ · Missing evidence | 14 |
| [`version/044-v10-npp`](https://github.com/suryap3105/sCT-RDT/tree/version/044-v10-npp) | V10.N++ · Subtype competition | 18 |
| [`version/045-v10-nplus`](https://github.com/suryap3105/sCT-RDT/tree/version/045-v10-nplus) | V10.N+ · Temporal evidence | 19 |
| [`version/046-v10-n`](https://github.com/suryap3105/sCT-RDT/tree/version/046-v10-n) | V10.N · Information limits | 13 |
| [`version/047-v10-m`](https://github.com/suryap3105/sCT-RDT/tree/version/047-v10-m) | V10.M · Persistent misses | 18 |
| [`version/048-v10-qml`](https://github.com/suryap3105/sCT-RDT/tree/version/048-v10-qml) | V10 · Quantum kernel | 10 |
| [`version/049-v101-102l`](https://github.com/suryap3105/sCT-RDT/tree/version/049-v101-102l) | V10.1L–2L · Synthesis | 16 |
| [`version/050-v101-102k`](https://github.com/suryap3105/sCT-RDT/tree/version/050-v101-102k) | V10.1K–2K · Balancing | 17 |
| [`version/051-v104j`](https://github.com/suryap3105/sCT-RDT/tree/version/051-v104j) | V10.4J · Decision rules | 10 |
| [`version/052-v103j`](https://github.com/suryap3105/sCT-RDT/tree/version/052-v103j) | V10.3J · Hierarchy | 21 |
| [`version/053-v101-102j`](https://github.com/suryap3105/sCT-RDT/tree/version/053-v101-102j) | V10.1J–2J · Paired colours | 24 |
| [`version/054-v101-102i-validation`](https://github.com/suryap3105/sCT-RDT/tree/version/054-v101-102i-validation) | V10.I validation | 12 |
| [`version/055-v101-102i`](https://github.com/suryap3105/sCT-RDT/tree/version/055-v101-102i) | V10.1I–2I · Deferral | 14 |
| [`version/056-paper-diagnostics`](https://github.com/suryap3105/sCT-RDT/tree/version/056-paper-diagnostics) | Graph and timing diagnostics | 23 |
| [`version/057-v101-102h`](https://github.com/suryap3105/sCT-RDT/tree/version/057-v101-102h) | V10.1H–2H · Timing reference | 18 |
| [`version/058-v104g-graph`](https://github.com/suryap3105/sCT-RDT/tree/version/058-v104g-graph) | V10.4G · Graph validation | 14 |
| [`version/059-v104f-graph`](https://github.com/suryap3105/sCT-RDT/tree/version/059-v104f-graph) | V10.4F · Graph transfer | 14 |
| [`version/060-v101-102e`](https://github.com/suryap3105/sCT-RDT/tree/version/060-v101-102e) | V10.1E–2E · Safeguards | 17 |
| [`version/061-v101-102d-replication`](https://github.com/suryap3105/sCT-RDT/tree/version/061-v101-102d-replication) | V10.D replication · Second night | 20 |
| [`version/062-v101-102d`](https://github.com/suryap3105/sCT-RDT/tree/version/062-v101-102d) | V10.1D–2D · Host distance | 16 |
| [`version/063-v101-102c`](https://github.com/suryap3105/sCT-RDT/tree/version/063-v101-102c) | V10.1C–2C · Timing and quarantine | 16 |
| [`version/064-v101-102b`](https://github.com/suryap3105/sCT-RDT/tree/version/064-v101-102b) | V10.1B–2B · Repeat colour | 20 |
| [`version/065-v101-102a`](https://github.com/suryap3105/sCT-RDT/tree/version/065-v101-102a) | V10.1A–2A · Historical observations | 18 |
| [`version/066-v101-102r`](https://github.com/suryap3105/sCT-RDT/tree/version/066-v101-102r) | V10.1R–2R · Colour corrections | 18 |
| [`version/067-v104c`](https://github.com/suryap3105/sCT-RDT/tree/version/067-v104c) | V10.4C · Decision risk | 14 |
| [`version/068-v103c`](https://github.com/suryap3105/sCT-RDT/tree/version/068-v103c) | V10.3C · Coverage-specific calibration | 17 |
| [`version/069-v102c`](https://github.com/suryap3105/sCT-RDT/tree/version/069-v102c) | V10.2C · Peak colour | 17 |
| [`version/070-v102s`](https://github.com/suryap3105/sCT-RDT/tree/version/070-v102s) | V10.2S · Sparse information | 21 |
| [`version/071-v101s`](https://github.com/suryap3105/sCT-RDT/tree/version/071-v101s) | V10.1S · Sparse training | 18 |
| [`version/072-v105`](https://github.com/suryap3105/sCT-RDT/tree/version/072-v105) | V10.5 · Rejection and sensitivity | 21 |
| [`version/073-v104`](https://github.com/suryap3105/sCT-RDT/tree/version/073-v104) | V10.4 · Policy search | 13 |
| [`version/074-v103`](https://github.com/suryap3105/sCT-RDT/tree/version/074-v103) | V10.3 · Calibration | 13 |
| [`version/075-v102`](https://github.com/suryap3105/sCT-RDT/tree/version/075-v102) | V10.2 · Physical additions | 13 |
| [`version/076-v101`](https://github.com/suryap3105/sCT-RDT/tree/version/076-v101) | V10.1 · Expanded training | 16 |
| [`version/077-v10`](https://github.com/suryap3105/sCT-RDT/tree/version/077-v10) | V10 · Coverage and detection | 20 |
| [`version/078-phase-v9.9.1`](https://github.com/suryap3105/sCT-RDT/tree/version/078-phase-v9.9.1) | PHASE V9.9.1 · Fixed fit and nested selection | 12 |
| [`version/079-phase-v9.9`](https://github.com/suryap3105/sCT-RDT/tree/version/079-phase-v9.9) | PHASE V9.9 · Boundary correction | 17 |
| [`version/080-phase-v9.8`](https://github.com/suryap3105/sCT-RDT/tree/version/080-phase-v9.8) | PHASE V9.8 · Forced photometry | 21 |
| [`version/081-phase-v9.7`](https://github.com/suryap3105/sCT-RDT/tree/version/081-phase-v9.7) | PHASE V9.7 · Native ZTF | 6 |
| [`version/082-phase-v9.6`](https://github.com/suryap3105/sCT-RDT/tree/version/082-phase-v9.6) | PHASE V9.6 · Specialists | 4 |
| [`version/083-phase-v9.5`](https://github.com/suryap3105/sCT-RDT/tree/version/083-phase-v9.5) | PHASE V9.5 · Matched representations | record |
| [`version/084-phase-v9.4`](https://github.com/suryap3105/sCT-RDT/tree/version/084-phase-v9.4) | PHASE V9.4 · Observability | record |
| [`version/085-phase-v9.3`](https://github.com/suryap3105/sCT-RDT/tree/version/085-phase-v9.3) | PHASE V9.3 · Targeted repairs | record |
| [`version/086-phase-v9.2`](https://github.com/suryap3105/sCT-RDT/tree/version/086-phase-v9.2) | PHASE V9.2 · Coverage and false calls | record |
| [`version/087-phase-v9.1`](https://github.com/suryap3105/sCT-RDT/tree/version/087-phase-v9.1) | PHASE V9.1 · PS1 calibration | record |
| [`version/088-phase-v9`](https://github.com/suryap3105/sCT-RDT/tree/version/088-phase-v9) | PHASE V9 · Survey-native passbands | record |
| [`version/089-phase-v8`](https://github.com/suryap3105/sCT-RDT/tree/version/089-phase-v8) | PHASE V8 · Sparse transfer | 1 |
| [`version/090-phase-v7`](https://github.com/suryap3105/sCT-RDT/tree/version/090-phase-v7) | PHASE V7 · Phase-matched colours | 4 |
| [`version/091-phase-v6`](https://github.com/suryap3105/sCT-RDT/tree/version/091-phase-v6) | PHASE V6 · Routing | record |
| [`version/092-phase-v5`](https://github.com/suryap3105/sCT-RDT/tree/version/092-phase-v5) | PHASE V5 · Bounded colour correction | record |
| [`version/093-phase-v4`](https://github.com/suryap3105/sCT-RDT/tree/version/093-phase-v4) | PHASE V4 · Cadence constraints | record |
| [`version/094-phase-v3`](https://github.com/suryap3105/sCT-RDT/tree/version/094-phase-v3) | PHASE V3 · Insufficient evidence | record |
| [`version/095-phase-v2`](https://github.com/suryap3105/sCT-RDT/tree/version/095-phase-v2) | PHASE V2 · One-pulse and two-pulse fits | record |
| [`version/096-phase-v1`](https://github.com/suryap3105/sCT-RDT/tree/version/096-phase-v1) | PHASE V1 · Ia and II–Ibc weights | record |
| [`version/097-sct-rdt`](https://github.com/suryap3105/sCT-RDT/tree/version/097-sct-rdt) | Scaled Continuous-Time Rotary Damped Transformer | 5 |

### Original March history

* [`original/001-march-main`](https://github.com/suryap3105/sCT-RDT/tree/original/001-march-main) · Dropout, weight decay, weighted sampling and evaluation ([85de346](https://github.com/suryap3105/sCT-RDT/commit/85de34676e4f489ff5d7f64aed06700a71763bee))
* [`original/002-occlusion`](https://github.com/suryap3105/sCT-RDT/tree/original/002-occlusion) · Training-time occlusion ([f928973](https://github.com/suryap3105/sCT-RDT/commit/f928973804e5a53c3ac260f1d6d227610c3c361f))
* [`original/003-attention-pooling`](https://github.com/suryap3105/sCT-RDT/tree/original/003-attention-pooling) · Attention pooling and learned flux embeddings ([51f079a](https://github.com/suryap3105/sCT-RDT/commit/51f079a42f229263984cb0fb2d7efdbbf93ba254))
* [`original/004-class-balancing`](https://github.com/suryap3105/sCT-RDT/tree/original/004-class-balancing) · Class balancing, learning-rate schedule and ablation controls ([93b49da](https://github.com/suryap3105/sCT-RDT/commit/93b49da6e2edfd13e05b619fa08e566669c783e7))

## Research history

The 93 milestones below summarize the archived project history. Open a phase for its results. Cohorts overlap across development rounds. Their counts cannot be added. Macro-F1 and average precision (AP) increase with performance. Brier loss and false-positive rate (FPR) decrease. Confidence intervals are 95% unless specified otherwise.

<details>
<summary><strong>01 · sCT-RDT and the first telescope transfers</strong></summary>

### 01 · 25–26 March 2026 · Earliest recorded work

sCT-RDT embedded flux and passband, rotated attention queries and keys using normalized observation time, penalized long gaps and learned an error-dependent attention weight. The first recorded changes added class balancing, learning-rate scheduling, attention pooling, learned flux embeddings and contiguous occlusion. A later audit corrected sampling by physical object and required real observations, labels and fitted weights. The corrected benchmark supersedes earlier training transcripts.

### 02 · PLAsTiCC · Corrected internal test

On 1,570 simulated objects, macro-F1 was 0.431 for a forest, 0.488 for the sequence model, 0.705 with summary information and 0.782 for a rest-frame phase tree. The phase ensemble reached 0.781 internally and 0.591 on 32,738 known-class deep-drilling objects. Removing a contiguous 75% of visits cut the internal ensemble score to 0.508.

### 03 · Physical summaries and shorter windows

Pulse shapes, harmonics and host-redshift uncertainty gave a full-curve model 0.824 macro-F1 against 0.785 for a matched Avocado refit. On 10,625 wide-field objects the difference narrowed to 0.684 versus 0.665, with a paired interval including zero. Training for day 30 raised early macro-F1 from 0.301 to 0.447 on 10,284 triggered objects.

### 04 · Simulation to real data

A survey ensemble scored 0.718 on 3,462 simulated wide-field objects and 0.366 on 474 real YSE events. It assigned 209 of 316 Ia to II. A YSE-trained shape model later reached 0.480 on 540 Pan-STARRS events. The project began training on telescope data and reporting surveys individually.

### 05 · Sloan and DES

Training on 142 earlier Sloan and 1,014 Pan-STARRS objects gave macro-F1 0.772 and ordinary log loss 0.218 on 436 later Sloan events. Brightness, colour and evolution rules gave 0.759 and 0.175 on 411 DES events. Those rules recovered only 5 of 10 Ibc. A matched Superphot refit recovered 7.

### 06 · CSP and CfA

The rules and Superphot each recovered 19 of 21 Ibc among 206 CSP objects. CSP subsequently influenced development. On 74 previously unscored CfA objects the combined rules found 15 of 20 Ibc with 0.746 macro-F1. Archived Superphot found 12, a two-filter refit found 13 and Avocado found 3.

### 07 · What the telescope could actually see

Only 1 of 15 published double-peaked ZTF Ibc showed the rule-defined shoulder. A four-band candidate scored 0.582 on 13 objects and missed its only Ibc. A host-transfer trial found the sole Ibc among 23. A broad-Ic trial scored 1.0 among 12 with only one Ibc. A 20-event missing-peak test failed and a sparse-II adjustment changed none of 44 decisions. The next design distinguished absent evidence from inadequate observations.

</details>

<details>
<summary><strong>02 · PHASE through V9.9.1</strong></summary>

### 08 · V1–V4 · Evidence and observability

V1 learned separate Ia and II–Ibc weights. V2 compared one and two pulses. V3 allowed insufficient evidence. V4 tested whether cadence constrained the pulse. It corrected three Ia in a 44-object replay, retained one of two Ibc and lost one net Ibc on each held survey. V1 had lower losses on both.

### 09 · V5–V7 · Working reference

V5 used blue decline, colour and expert disagreement to bound a correction. It remained the BVri reference despite missing the macro-F1 target on both CfA and CSP and the precision target on CSP. V6 routing failed to preserve both CSP losses. V7 phase-matched colour features and its A6 alternative failed to qualify.

### 10 · V8–V9 · Sparse transfer

V8’s hybrid passed development milestones but missed the joint comparison against Superphot+ and ParSNIP on a historically enriched ZTF reserve. V9 matched survey-native passbands. Two BTS comparisons met four point comparisons, while the broader test and reserve missed their targets. V9 remained a research reference.

### 11 · V9.1–V9.4 · Coverage and calibration

The PS1 retrieval and calibration repair failed. V9.2 recovered 3 Ibc with 4 false calls and 15 misses. Only 148 independent negatives were available against a requirement of 199. V9.3 kept those counts. Its 19-object reserve contained zero Ibc and it recovered 1 of 7 scoreable PTF targets. V9.4 held the classifier fixed and varied cadence, filters, phase and host evidence.

### 12 · V9.5–V9.6 · Matched representations

Only 12 of 160 enrolled events had phenotypes, including two Ibc. The joint physical classifier missed the four-endpoint criterion against all three comparators. Identity, native-phase and fitted-curve investigations yielded no eligible fusion candidate.

### 13 · V9.7 · Native ZTF

The project studied admission across YSE, ZTF and ATLAS, then matched ZTF g and r inputs to published Superphot+ folds. Standardized precision, ordinary loss and false-positive rate replicated among seven requirements. An early 69-parent temporal sample gave one of three Ibc with no false calls.

### 14 · V9.8 · Forced photometry

Signed public forced flux, posterior fits and physical features increased eligible labelled coverage from 1,192 to 1,583 parents and from 53 to 86 Ibc. Only ordinary loss and false-positive rate replicated. The original 100-positive target remained unmet.

### 15 · V9.9 · Boundary correction

Separate chronological fitting, calibration and threshold roles were introduced. Training used 3,075 parents. A half-strength II–Ibc correction survived selection. Posterior, prior, subtype, signed-flux and Ia-boundary changes did not. On already opened later outcomes the false-call count fell from 36 to 14, with 14 Ibc recovered versus 16 before.

### 16 · V9.9.1 · Fixed fit versus selection

Four historical blocks supplied 1,001 parents and 36 Ibc. Average precision was 0.412 for F0, 0.471 for fixed B0.50 and 0.434 for nested selection. Nested gains were +0.0225 in AP [−0.0215, +0.0686] and +0.0148 in normalized partial area [−0.0561, +0.0783]. B0.50 won 61% of 500 selection resamples. Neither lower limit cleared zero. Those blocks contained no labelled IIb.

### 17 · V9.9.1 · Later common support

On the same 1,192 labelled detections with 53 Ibc, the TP and FP counts were V9.7 12/20, V9.8 16/36, posterior SP_R8 20/27, V9.9 14/14, F0 21/27 and B0.50 12/14. F0 now ranked ahead of B0.50 by AP, 0.406 versus 0.382. Including unsupported parents, V9.9 found 14 of 116 Ibc and B0.50 found 12. A separate IIb-inclusive task had 69 positives and returned 16/7.

### 18 · Cadence, new sources and the proposed prospective study

Keeping every g/r night instead of alternate nights increased AP from 0.357 to 0.479 among 398 dense parents with 15 Ibc, with uncertainty spanning zero. Searches added two eligible broad-lined Ic and no ordinary Ib or Ic. V9.9 proposed enrollment in December 2026–November 2027 and opening no earlier than 3 March 2028. The initial independent census was empty. V9.9.1 obtained no prospective promotion.

</details>

<details>
<summary><strong>03 · PHASE-ZTF V10 and the sparse-data studies</strong></summary>

### 19 · V10 · Coverage versus detection

Adding redshift, hosts and posterior features extended score support from 53 to 114 of 116 Ibc. On common support, AP dropped from 0.406 to 0.293. At their original thresholds F0 found 21 Ibc and V10 found 3. Keeping every night on 716 common objects raised F0 AP from 0.351 to 0.440 while recall at 2% FPR remained 34.5%.

### 20 · V10.1–10.2 · More training and physical additions

The extra population contained 761 cases including 61 Ibc. AP changed by −0.055 for LightGBM and −0.117 for Extra Trees. None of eleven physical feature additions cleared the consistency screen.

### 21 · V10.3–10.5 · Calibration and policy search

Coverage-specific calibration changed later AP by −0.0544 and −0.0762 for the two main model families. Neither hierarchical family advanced. Of 1,728 full-size policies, zero passed every historical numerical and coverage requirement.

### 22 · V10.1S–10.2S · Sparse reconstruction

The reconstructed population comprised 4,577 parents, 213 Ibc. The sparse subset had 1,493 parents and 83 Ibc. A second source raised sparse AP from 0.1506 to 0.1739. Recoveries remained 5 of 83 while false calls rose from 10 to 19. Physical additions later reduced false calls and log loss without extra sparse recoveries.

### 23 · V10.2C–10.4C and R · Colour and corrections

A local colour correction improved held-night colour accuracy. No coverage policy met more than three of eight gates. The hierarchy reduced false calls but lost sparse positives. After corrections, none of 67 fully supported policies passed all eight gates. The revised model found 20 of 173 Ibc with 26 false calls against 14 with 19 for its comparator.

### 24 · A–C · Acquiring more colour measurements

A added 40 sparse parents with five Ibc and 1,882 observations on existing parents. B measured repeated colour on 5 of 12 primary sparse Ibc. None of ten main interventions advanced. C identified two records for quarantine. Waiting for another precise colour sacrificed 26 classifications.

### 25 · D–E · Hosts and second-night safeguards

No host-distance policy passed all eight checks among 32 policies. Measurement availability alone reproduced part of the apparent benefit. A second-night safeguard increased repeated colour in a replication, yet neither classifier recovered a labelled sparse Ibc there. Four later repairs failed to resolve the classification loss.

### 26 · F–G · Graphs

The full neighbour graph recovered 3 of 83 sparse Ibc at 14 false calls against 9 at 12 for the prior classifier. At equal retrospective capacity both found nine. Better ranking of some events did not translate to a better list.

### 27 · H · Frozen timing reference

Avoiding a duplicate visit in the same filter within five days improved coverage. Enlarging the reference library did not add Ibc recoveries. The H classifier and five-day policy became the controls for later experiments. A parallel diagnostic note proposed evaluating the value of each extra measurement per unit of observing time.

### 28 · I–J · Deferral, paired colours and hierarchy

An expected-information schedule removed four false alerts at the cost of two Ibc. A guarded version fell back to the five-day control. The J colour specialist added one at fixed thresholds but still found nine in 21 reviews. Restricting training to complete colours proved unhelpful. A hierarchy added one broad-lined Ic and five false alerts.

### 29 · K–L · Balancing and synthesis

Additional real measurements gave the strongest ranking benefit. Exact resampling did not give a reproducible gain. Synthetic balancing reduced false calls at one threshold with no extra Ibc. Across 136 approaches, 69 sparse Ibc were never detected and 45 were always classified as Ia.

### 30 · Quantum kernel and M · Persistent misses

A simulated quantum hybrid caught two of the 69, lost four H recoveries and produced 25 false calls against 12. The M study isolated 52 cases for error analysis after accounting for previous detections and referrals. Their referral did not imply automatic recovery. The study tracked displaced identities in 200 initial and 24 exploratory policies.

</details>

<details>
<summary><strong>04 · V10.N through the historical H and B benchmarks</strong></summary>

### 31 · N · Information limits

The target was 50 of 83 sparse Ibc within 56 false calls. H ranked 19 at that retrospective budget and made 9 true and 12 false calls at its existing thresholds. Long-history ranking reached 21 at 56. A post hoc union returned 24 true and 53 false calls. Five recovered cases with recorded spectrum dates already had spectra by the final observation.

### 32 · N+ and N++ · Time and subtype competition

A replay allowed six 30-second follow-ups through day 90 and compared historical, first-available, milestone and paired-band strategies. Subtype models then shared information with their parent families. The study separated catalogue disputes and scores, and compared sequential decisions at 0, 7, 14, 30, 60 and 90 days. Actual observation-delivery times were unavailable.

### 33 · N+++ and N4 · Evidence deficits

Among 45 remaining target misses, Ia was the strongest rival for 35 and II for 10. A separate residual roster had 962 parents but only 62 three-family catalogue labels including four Ibc. Another 55 had other classifications and 845 were unclassified. Full-window recall and precision could not be established.

### 34 · N5 · Envelope identifiability

The five-way intersection for the proposed physical test was empty. The separate same-parent sparse study retained 869 events with 45 Ibc. Direct 90-day histories and the H observation schedule represented different measurement policies.

### 35 · N6 · Interpolation correction

An observation in the wrong filter could hide a long same-band gap. The corrected check used consecutive qualifying measurements in the same filter. The two-screen union exceeded both matched false-positive budgets. A half-strength residual correction instead found 15 Ibc at 18 false positives against H’s 12. Its paired gain interval was −2 to +9.

### 36 · N7 · Residual optimization

On 869 development parents, H, B, C and D respectively ranked 12, 15, 10 and 11 Ibc at 18 false calls. At ten false calls they ranked 8, 6, 8 and 9. At 32 they ranked 13, 17, 17 and 17. The budgets used known labels. B retained all 12 H successes at the 18-call comparison. This B is distinct from the V9.9.1 B0.50 model.

### 37 · N8 · Frozen thresholds and transfer

The actual fixed decisions on 45 development Ibc and 824 controls gave H 8/14, B 14/18, C 14/22 and D 11/19 in TP/FP. On the historical chronological sample of 22 Ibc and 1,121 controls they gave 1/5, 1/6, 1/6 and 0/4. Five-rotation averaging reduced B’s false calls from 18 to six relative to a single rotation with the same one true detection. H remained frozen and B remained the development benchmark.

### 38 · Qualification 1.0.0–1.0.2

The intake and verification infrastructure was prepared with an empty independent registry. Version 1.0.1 corrected calibration, identity and day-90 requirements, with 3 March 2028 the earliest possible start under that separate plan. Version 1.0.2 was a statistical design draft. Neither constituted an independent qualification or an opening of V11.

</details>

<details>
<summary><strong>05 · OANet 0.1–0.7.4 · What counts as an independent observation?</strong></summary>

### 39 · 0.1 · Hierarchical pilot

Paired dense and degraded views trained shape and evolution specialists. The hierarchy multiplied the probability of core collapse by the conditional probability of Ibc. Screening 168 CSP-I and 585 SDSS-II entries left four and 103 controls respectively, with no eligible new Ibc. The specialist combination exceeded the false-alert allowance in all three SDSS-II tests. Real Ibc sensitivity was unmeasurable.

### 40 · 0.2–0.3 · Real-data transfer

Acquisition and diagnostic replay produced no eligible training parents. Archive reconciliation identified two preliminary literature Ic candidates, including a spectral conflict, and no clear ordinary Ib. Neither release justified a new training fit.

### 41 · 0.4–0.6 · Evidence resolution

The 28 screened cases included 11 historical leads, 15 ordinary-Ib leads and two existing holds. In 0.5, 41 rows for a single source were traced to 22 timestamps over four nights. The next audit migrated 11,124 source-linked claims. No independent approvals or newly eligible parents resulted. Repeated rows and synthetic views were kept distinct from new events.

### 42 · 0.7 · Cohort audit and acquisition

None of 697 leads was independently authorized. The 28 inherited identities remained quarantined. Follow-up work added ATLAS100 material and 17 spectra. Three requested forced-photometry files were verified and twelve Ib-labelled candidates received technical reviews. No candidate was promoted on those grounds.

### 43 · 0.7.1–0.7.3 · Timing, calibration and provenance

The project traced original measurements, audited shared calibration and updated shutter-time and phase calculations for three ATLAS targets. The evidence records and technical checks remained separate from adjudication. The qualification set still had no approved parents.

### 44 · 0.7.4 · Historical closure

Replacing estimated r-band peak dates with published BTS dates on 540 matched parents left both H and B with 1 of 16 Ibc. On the full historical later panel both found 1 of 22. H had found 8 of 45 in development and B 14 of 45. The corrected Holm-adjusted p-values for the decline were 0.252 and 0.0285 respectively. Those results are conditional on the historical populations.

</details>

<details>
<summary><strong>06 · OANet 0.8–0.9 · Drift, probability quality and workload</strong></summary>

### 45 · 0.8 · Transfer investigation

Ordinary Ib and Ic accounted for 34 of 45 development positives and none of 22 later positives. The median visit count changed from ten to 19. Inputs, observation policy and aggregation also changed. The archive established differences in selection and feature construction without identifying one physical cause.

### 46 · 0.8 · Visit dropout

In adaptive rolling development, visit dropout reached AP 0.1782 [0.1369, 0.2366], a paired increase of 0.0575 [0.0276, 0.0946] against a fitted-profile comparator. Fixed-phase and two-stage variants achieved 0.1171 and 0.1495. Dropout was retained.

### 47 · 0.8 · First G7 decision and recall amendment

G7 stayed sealed at this stage. A precision-constrained policy recovered 6 of 206 Ibc with 10 false calls in 4,285 development events. An exploratory amendment retained all scores but targeted half the preceding year’s positives. It found 115 with 950 false calls. The workload rose from 16 to 1,065 reviews, or 0.37% to 24.85% of the frame.

### 48 · 0.9 · Relative photometry

Separate ATLAS and ZTF models compared a fitted-profile forest with relative-flux morphology and observation-aware forests. The latter measured flux around the brightest sampled red detection, used local uncertainty-weighted smoothing, preserved unsupported gaps, added colour and cadence information and trained on perturbed visit subsets. ATLAS training used 625 parents with 78 Ibc. ZTF used 1,054 with 42 Ibc.

### 49 · 0.9 · Probability improvement versus discovery yield

With 74 Ibc in 650 later ATLAS parents, Brier loss fell from 0.08778 to 0.08401. At 30 reviews the yield rose from 15 to 17, paired gain +2 [−4, +9]. With 107 Ibc in 2,764 ZTF parents, Brier loss fell from 0.03475 to 0.03311. Yield rose from 11 to 12, +1 [−6, +8]. Both probability improvements had positive paired lower bounds. Neither yield gain did.

### 50 · 0.9 · Survey transfer and case review

Direct ATLAS-to-ZTF transfer had Brier loss 0.07743. Exploratory adaptation with early ZTF labels reduced it to 0.03586, compared with 0.03311 locally. Expanded evidence searches corroborated 39 Ibc, including seven of 29 annual hits. Independent adjudication remained unestablished.

### 51 · 0.9 · Explanation experiment

A separate simulated entangling circuit approximated forest scores. Its full-sample mean absolute error exceeded a classical radial kernel by 0.00083 on ATLAS and 0.00037 on ZTF. Its selected-tail R² was negative on both surveys. This measured fidelity to the forest, separately from the earlier V10 quantum classifier.

</details>

<details>
<summary><strong>07 · The physical pivot · Competing explanations for each light curve</strong></summary>

### 52 · Benchmark reconstruction

The comparison separated published-fold inputs, chronological blocks, full light curves, survey-native trigger windows and an unusually narrow Ia-versus-Ibc intersection. The local empirical ensemble combined multiclass boosting, pairwise probabilities and Extra Trees. Earlier original Superphot+ outputs used a different five-class problem.

### 53 · Four physical hypotheses

The new fits compared SALT2 Type Ia surfaces, Arnett-type radioactive diffusion, a Popov-like Type II plateau and diffusion with an early shock-cooling component. The fitting objective combined residuals, measurement errors, a 4% peak-flux floor and parameter penalties. The pipeline recorded competing losses, residuals, fitted parameters, bound hits and their differences. A free-redshift fit estimated redshift internally without a supplied catalogue value.

### 54 · Fold and chronological benchmarks

Average precision without redshift on 4,372 parents with 177 Ibc was 0.424 for archived Superphot+, 0.508 empirical, 0.550 physical and 0.583 fusion. With redshift on 4,358 parents with 176 Ibc it was 0.465, 0.562, 0.608 and 0.622. On four chronological blocks with 36 Ibc among 1,001 parents, empirical, physical and fusion AP were 0.456, 0.505 and 0.522. Different class definitions and support limit comparisons.

### 55 · Why the highest AP was misleading

The Ia-versus-Ibc intersection of three archives had 1,016 parents and 83 Ibc. A dual fit achieved AP 0.935 without supplied redshift and 0.959 with spectroscopy. The restriction excluded difficult competitors and used different observation windows. These scores cannot describe a general survey stream.

### 56 · Physical validation

Synthetic recovery used 64 events per family at each of two cadences, sharing the fitting equations with the generator. A real stress panel of 96 training objects tested start dependence, priors and noise. The original fixed-redshift instability counts were SALT2 0, diffusion 47, plateau 22 and cooling 54. A refined search reduced them to 0, 0, 3 and 4. Frozen classifiers kept the original optimizer. Plateau nickel-mass error was 0.306 dex even when duration error was 0.025 dex.

### 57 · Paired redshift test

The original routed comparisons changed several factors. A structurally matched ZTF comparison on 2,764 parents gave AP 0.5016 free versus 0.5008 assisted, a difference of −0.0008 [−0.0476, +0.0519]. Among 2,171 with shared redshift support, AP changed from 0.5354 to 0.5338. Timely availability was documented for zero of 2,764 in the later audit, so assisted results remained exploratory.

</details>

<details>
<summary><strong>08 · The 65/63 to 74/39 campaign</strong></summary>

### 58 · The original 65 identities

A retrospective cutoff at the 65th highest-scoring true Ibc produced a list of 128 objects with 65 true and 63 false calls. Preserving those same 65 became a separate goal. The earlier cost rule gave 55/50, a subsequent automatic comparison 67/49, and confirmation checks 68/47. The last retained 60 of the original 65. A post hoc 36-FP cutoff in the precision study yielded only 52 TP.

### 59 · Early and late evidence

Limits, colours, competing class scores and host comparisons were combined. The list-dependent panel returned 68/46 preserving all 65. The corresponding automatic panel returned 68/37 but kept only 60. Equal totals could conceal loss of original positives.

### 60 · Extended rejection rules

Additional phase views, late plateau and red-shoulder evidence, distance checks, corroboration and stability filters moved the list-dependent panel from 68/46 to 70/29, 70/25, 70/21 and finally 70/20. All 65 original identities survived. Sparse recovery stayed at 16 of 31 while sparse false calls fell from 13 to four. Both new recoveries over 68/46 were denser cases.

### 61 · Fully automatic classifier

The new route admitted from measurements, specialist scores and diagnostics without a supplied list. An earlier version returned 66/25 and retained 60 of 65. The full version returned 71/20 and retained all 65. Six false positives were IIb. Removing supplemental redshifts gave 65/23 with 60 retained. Removing 35% of visits gave 50/29 and retained 46. Historical error analysis and extra inputs prevent a fair comparison with later blind models.

### 62 · Protected union and transfer

Protection against veto losses yielded 74/39. A wider variant gave 75/40. A diagnostic combination kept 74 at 30 false calls but lost two of the protected recoveries on the earlier 2024 snapshot. That 1,298-parent snapshot contained 52 Ibc. The full automatic, blind and protected assisted models returned 23/26, 18/23 and 26/32. It overlaps the subsequent cleared evaluation. No independent 74/20 result was established.

### 63 · Broadband hydrogen

The Hα/Hβ suppression contrast reached ROC AUC 0.547. On 34 IIb and 107 Ibc the specialist AUC changed from 0.8103 to 0.8106. The later IIb specialist achieved 0.825 overall but 0.556 inside the automatic candidate list. For peculiar Ia, AUC fell from 0.905 overall to 0.704 on that list with only two contaminants.

### 64 · Direct spectra

Rest-frame Balmer troughs, pseudo-equivalent widths and template margins were tested. On 12 IIb versus 17 Ibc, joint-trough AUC was 0.686 [0.461, 0.892] and template-margin AUC 0.907 [0.770, 1.000]. A separate selected library challenge separated 10 IIb from 32 Ibc perfectly at the first epoch. In the actual protected list spectra covered 12 of 74 positives and zero of 39 controls. A veto removed one true and zero false calls. No label was changed.

</details>

<details>
<summary><strong>09 · Risk control, temporal admission and verification</strong></summary>

### 65 · Temporal route

A local reproduction of parallel TimeModAttn used actual timestamps, blue and red streams, masks, sparse augmentation, synthetic pretraining and empirical fine-tuning. Physical fit success was unnecessary for temporal admission. The inner fit used 547 parents. Only 140 ZTF validation parents with eight Ibc chose temporal settings. Final refitting used 926 parents and 7,408 synthetic curves. The union admitted an object if either path passed.

### 66 · Day-90 admissions

On the exposed outer aggregate of 5,664 ZTF events including 242 Ibc, the assisted physical path admitted 224 Ibc and 1,477 controls, the temporal mixture 160 and 3,035, and the union 234 and 3,656. Sparse Ibc admission rose from 87 to 94 of 99. The stand-alone temporal baseline admitted zero because its transferred cutoff exceeded every outer score. This historical aggregate includes later-linked identities.

### 67 · Neyman–Pearson calibration

The protected population comprised non-Ibc controls. At 0.75% target FPR and 5% violation tolerance, the minimum was 398 independent representative calibration controls. The 2020 ZTF window supplied 474. Only ascending rank 474 qualified, with a violation bound of 0.0282. ATLAS supplied only 91. A literal 20 false calls among 2,657 controls would be 0.7527%.

### 68 · Failure of the automatic objective

On 2021–2023, 101 of 107 Ibc were admitted including all 74 protected positives. The combined assisted day-90 cutoff gave 4 TP and 1 FP. The other 70 protected cases were uncertain. Across the historical outer aggregate it gave 5 TP and 5 FP. Of the 74 protected identities, 54 had more than 20 controls ranked at least as high. One had 488. No single cutoff on that ordering could retain all 74 at 20 FP.

### 69 · Day 60 versus day 90

On the outer aggregate, day 60 gave 26/26 and day 90 gave 5/5. Both used the same 474 calibration negatives. A single control determined both maxima. The combined cutoff increased by 0.13147 and other scores changed too. No alternative horizon was promoted.

### 70 · 2024 shift and verification

The original 2024 extraction had 586 sparse objects and 81 insufficient fits among 1,298. Broker retrieval, eligibility and extraction changed. The data could not isolate survey cadence or targeting. Weighted conformal sensitivity moved 2024 coverage from 85.13% to 88.44% at nominal 90%. A stratified random draw took 818 of 6,277 parents across 72 strata. Only 17 had in-window spectral data and none had independent adjudication. Sampling weights could not repair nonresponse.

</details>

<details>
<summary><strong>10 · Physical-only ranking and the origin of P0′</strong></summary>

### 71 · Identity clearance and reference refit

The 517 previously uncertified training parents received an identifier-only check. No measured G7 match emerged. Competing names remained for two parents. They were excluded from new training but had contributed to the frozen admission pathway. Of 924 eligible 2017–2019 parents with 123 Ibc, 893 with 116 Ibc had supervised fit support. Three March 2020 controls without archived admission decisions were excluded. Calibration retained 474 controls.

### 72 · P0′, P1 and P2

P0′ refitted the existing redshift-blind recipe on the common eligible training population. It combined 94 physical descriptors with an Extra Trees rival margin, a LightGBM margin and a logistic score weighted 0.45, 0.35 and 0.20. P1 doubled positive weight. P2 used LambdaRank. In three chronological development folds their mean standardized partial areas to 1% FPR were 0.5843, 0.5655 and 0.5354.

### 73 · Power and estimation

For an assumed two extra Ibc per season at 50% overlap, planning detection probabilities were 14.9%, 9.9% and 5.4% at K of 10, 25 and 50. No budget reached 80%. The prefit rule switched the main comparison to estimation without a winner claim.

### 74 · Three seasonal capacities

Among 107 Ibc in 2,764 exposed ZTF parents, P0′ found 16, 39 and 64 in 30, 75 and 150 total reviews. P1 found 16, 39 and 61. P2 found 10, 23 and 49. P1’s standardized partial area improved by 0.0166 [0.0038, 0.0299] over P0′ without adding yield at the smaller budgets. The respective NP decisions were 3/5, 4/5 and 1/3 in TP/FP.

### 75 · Stability and calibration

Five P0′ seeds returned 16–18, 37–40 and 62–64 Ibc. Median list Jaccard overlaps were 0.690, 0.875 and 0.923. At 25 seasonal reviews the main reference found 39 of 75, or 52% precision, 39 of 107 recall and 13.43× enrichment. Removing the top calibration control alone moved the P0′ cutoff from 1.98179 to 1.60622. Diagnostic Brier loss was 0.0360 for sparse and 0.0265 for nonsparse supported objects. The subsequent comparison chose 25 seasonal reviews.

</details>

<details>
<summary><strong>11 · Hosts, matched Superphot+ and the chronological confirmation</strong></summary>

### 76 · H0 · Initial host design stopped

Coordinate-only associations with SDSS DR14 and 2MRS had different missingness patterns in training and development. The direction of Ibc versus IIb availability reversed. The project stopped that design because missingness could encode selection.

### 77 · H0b · PS1-STRM

The revised footprint covered 3,643 of 3,688 fields. The algorithm associated 3,102 events, flagged 232 ambiguous matches and found 272 unresolved sizes, 37 without a match and 45 without field evidence. Two 25-arcsecond shifts gave 654 and 641 associations. Missingness plus season yielded AUC 0.467 [0.412, 0.523]. The association gap was −1.98 points versus IIb and −7.70 versus Ia. All four registered checks passed, with a measurable residual Ia gap.

### 78 · Time safety and host definitions

PS1 imaging predated the events. The catalogue release on 8 October 2020 was later than all 2017–2019 training events. Retrospective training was authorized with that disclosure. Later features required prior release, and only individually dated pre-event galaxy spectroscopy could supersede photometric redshifts. Of 73 matched pairs, 32 hosts had smaller normalized photo-z errors. Catalogue training overlap could not be excluded.

### 79 · The five development arms

P0′ was the fixed reference. SP+ used local stochastic variational inference, abbreviated SVI. H1 added host redshift, absolute magnitude and uncertainties. H2 added colour, luminosity proxy, normalized offset and missingness. H3 averaged P0′ and SVI rank percentiles. On 2021–2023 at 25 reviews per year, their respective Ibc counts were 39, 23, 40, 39 and 35. H3 filled 74 slots. H1 and H2 gains against P0′ included zero.

### 80 · Random folds versus chronology

On the same 2021–2023 parents, ungated average precision for P0′ was 0.460 with pooled random folds and 0.409 with chronological training. SVI scored 0.311 and 0.228. Random folds included contemporary examples and a larger training population. The difference cannot be assigned to time ordering alone.

### 81 · Comparator fairness amendment

The development input audit found 83 calendar-truncated prefixes. Among 2,681 verified identical prefixes with 99 Ibc, P0′ found 37 in 75 reviews, nested Superphot+ 24, SVI 22 and cut-restricted SVI 20. Nested sampling became the matched opponent before confirmation. The two full matched models trained on the same 893 supported parents as P0′. The cut-restricted arm used 301. One externally released no-redshift fold was evaluated separately.

### 82 · Identity clearance and prespecified test

The original 2,900 candidates lost 843 G7-linked identities, 833 from 2024 and ten from 2025, plus 28 ambiguities. The final periods held 452, 1,218 and 359 parents, with 29, 62 and 18 Ibc. The 2024 extraction differed. The three budgets were 25, 25 and 12. The prior prevalence implied 78.55 expected Ibc and a 62–96 prediction interval. There were 109. Approximate conditional comparative power was 12.47%.

### 83 · Primary chronological result

P0′ returned 10, 13 and 6 Ibc across the three periods. Pooled yield was 29 in 62, precision 46.77% [34.91%, 59.02%], recall 26.61% [19.21%, 35.59%] and enrichment 8.71× [5.05×, 13.93×]. The unrounded lower bound of 5.0472 narrowly exceeded the registered 5× criterion. No period separately cleared it. P0′ admitted 108 of 109 Ibc, had physical score support for 102 admitted Ibc and left 73 below capacity.

### 84 · Seven frozen rankings

At the primary capacity, matched nested returned 25 of 62, released Superphot+ 29, SVI 15, cut-restricted SVI 20, historical combined ranking 24 and H3 26 of 59 filled. P0′ versus nested was +4 Ibc [−4, +12], p = 0.3874. No superiority claim passed. At total budgets of 25, 62 and 125, P0′ found 14, 29 and 46. Released Superphot+ found 13, 29 and 41. Nested found 10, 25 and 39. SVI found 6, 15 and 32.

### 85 · Delayed host arms

Catalogue access prevented H1 and H2 completion before the original outcome release. Separate exploratory completion preserved all seven frozen rankings. H1 returned 29 and H2 returned 32 of 62. H2 retained the original 29 and added three broad-lined Ic. Its paired gain of +3 [−2, +7] remained inconclusive. The smaller budget showed no gain and the larger one lost one.

</details>

<details>
<summary><strong>12 · G7, the error audit and the paper</strong></summary>

### 86 · Development before G7

Two admission-dependent parents and 43 ambiguities were excluded from 6,332 starting identities. The 6,287 retained parents included 385 Ibc. C1 retrained the P0′ recipe. C2 added seven host measurements without a missing-host flag. Trees handled absent host features natively and the linear branch used training medians. The fixed blind admission gate remained common.

### 87 · Rolling selection and freeze

On 4,764 rolling-origin evaluation parents with 216 Ibc, C1 found 75 and C2 found 80 in 146 reviews. C2 gained eleven and displaced six. Its +5 interval [−3, +12] included zero, but the registered selection margin was three. Sparse recovery was unchanged. Five C2 seeds returned 80, 80, 83, 82 and 81. The original seed remained fixed. The final C2 fit used 6,111 supported parents, 372 Ibc.

### 88 · Single G7 evaluation

The protocol required a label-blind quality check with ten-percentage-point limits on fit success and admission. Three queues were locked before the single outcome join. One pooled budget of 29 applied to 956 withheld objects with 37 Ibc. C2 found 20, P0′ found 21 and the released Superphot+ fold found 14. C2 precision was 69.0% [50.8%, 82.7%], recall 54.1% [38.4%, 69.0%] and enrichment 17.82× [8.72×, 31.22×]. Both the primary 3× and secondary 5× lower-bound benchmarks passed.

### 89 · Limits of the G7 claim

C2 minus P0′ was −1 [−4, +4], within noise, with no causal explanation. C2 minus the released fold was +6 [+1, +11], descriptive only. G7 required two bands and overlapped development seasons. Earlier aggregate analyses included linked identities and informed the review of ranking, admission and pipeline shift. Registry-only matches covered 28 of 37 Ibc and zero of 919 controls. The chronological result remains primary. Neither study establishes future-season transfer.

### 90 · Exploratory post hoc audit

The disjoint cohorts contained 2,985 distinct identifiers and 146 Ibc. Rolling predictions were excluded. The trios differed by cohort. All three applicable queues missed 67 of 109 confirmation Ibc and 13 of 37 G7 Ibc. Across both cohorts, 80 of 146 were missed by all and 120 by at least one. The single-band and one-to-six-observation groups each had 18 misses among 19 Ibc. Only eight parents belonged to both.

### 91 · Disagreement and spectral review

The confirmation P0′ and released lists shared 30 of 62 slots. Each found nine Ibc in its 32 exclusive places. C2 and P0′ shared 22 of 29 G7 places. Sixteen distinct selected IIb across both evaluations were reviewed descriptively. Eighty-five distinct priority objects were flagged for qualified spectral review. No label was changed. In G7, C2 recovered 16 of 28 registry-only and four of nine other Ibc. The confirmation had 43 Ibc with unknown exposure.

### 92 · Manuscripts

The first paper focused on the error audit. The subsequent 15-page IEEE conference-format manuscript consolidated the full programme with 13 sections, 36 numbered equations, 12 tables, four figures and 24 references. Its evidence index covers 124 records. The manuscript and package commits in the separate manuscript repository were fe95f5f and 133dd99.

### 93 · Review of the initial manuscript

A simulated review raised concerns about physical identifiability, interpretation of the logistic margin, power, timing, cohort exposure and independent reproduction. It was an advisory exercise. The later revisions, sensitivity analysis and subtype breakdown are described above.

</details>
