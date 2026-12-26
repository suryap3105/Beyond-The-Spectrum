# Scaled Continuous-Time Rotary Damped Transformer

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/097-sct-rdt) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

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

## Files added at this stage

* [`src/__init__.py`](src/__init__.py)
* [`src/models/__init__.py`](src/models/__init__.py)
* [`src/models/attention.py`](src/models/attention.py)
* [`src/models/sct_rdt.py`](src/models/sct_rdt.py)
* [`src/models/transformer.py`](src/models/transformer.py)
