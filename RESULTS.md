# Host development · H0 to H3

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/009-host-dev) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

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

## Files added at this stage

* [`host_dev/AB_CONFIG.json`](host_dev/AB_CONFIG.json)
* [`host_dev/H0B.sql`](host_dev/H0B.sql)
* [`host_dev/H0_CONFIG.json`](host_dev/H0_CONFIG.json)
* [`host_dev/H1_CONFIG.json`](host_dev/H1_CONFIG.json)
* [`host_dev/a_cv.py`](host_dev/a_cv.py)
* [`host_dev/a_input.py`](host_dev/a_input.py)
* [`host_dev/a_results.py`](host_dev/a_results.py)
* [`host_dev/a_spp.py`](host_dev/a_spp.py)
* [`host_dev/a_svi.py`](host_dev/a_svi.py)
* [`host_dev/ab.py`](host_dev/ab.py)
* [`host_dev/audit.py`](host_dev/audit.py)
* [`host_dev/b_audit.py`](host_dev/b_audit.py)
* [`host_dev/b_match.py`](host_dev/b_match.py)
* [`host_dev/catalogue.py`](host_dev/catalogue.py)
* [`host_dev/closeout.py`](host_dev/closeout.py)
* [`host_dev/fetch.py`](host_dev/fetch.py)
* [`host_dev/host.py`](host_dev/host.py)
* [`host_dev/host_fit.py`](host_dev/host_fit.py)
* [`host_dev/host_results.py`](host_dev/host_results.py)
* [`host_dev/host_results/summary.csv`](host_dev/host_results/summary.csv)
* [`host_dev/match.py`](host_dev/match.py)
* [`host_dev/photo_screen.py`](host_dev/photo_screen.py)
* [`host_dev/prefix.py`](host_dev/prefix.py)
* [`host_dev/probe.py`](host_dev/probe.py)
* [`host_dev/render_ab.py`](host_dev/render_ab.py)
* [`host_dev/roster.py`](host_dev/roster.py)
* [`host_dev/sample_check.py`](host_dev/sample_check.py)
* [`host_dev/schema.py`](host_dev/schema.py)
* [`host_dev/spp_bridge.py`](host_dev/spp_bridge.py)
* [`host_dev/tables.py`](host_dev/tables.py)
* [`host_dev/verify.py`](host_dev/verify.py)
* [`host_dev/verify_ab.py`](host_dev/verify_ab.py)
