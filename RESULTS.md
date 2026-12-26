# Temporal ranking and admission

[Project guide](https://github.com/suryap3105/sCT-RDT/blob/main/README.md) · [This snapshot](https://github.com/suryap3105/sCT-RDT/tree/version/015-sparse) · [All branches](https://github.com/suryap3105/sCT-RDT/branches)

## Recorded evidence

The following project milestones retain their original numbering. Some cover adjacent versions evaluated together.

### 65 · Temporal route

A local reproduction of parallel TimeModAttn used actual timestamps, blue and red streams, masks, sparse augmentation, synthetic pretraining and empirical fine-tuning. Physical fit success was unnecessary for temporal admission. The inner fit used 547 parents. Only 140 ZTF validation parents with eight Ibc chose temporal settings. Final refitting used 926 parents and 7,408 synthetic curves. The union admitted an object if either path passed.

### 66 · Day-90 admissions

On the exposed outer aggregate of 5,664 ZTF events including 242 Ibc, the assisted physical path admitted 224 Ibc and 1,477 controls, the temporal mixture 160 and 3,035, and the union 234 and 3,656. Sparse Ibc admission rose from 87 to 94 of 99. The stand-alone temporal baseline admitted zero because its transferred cutoff exceeded every outer score. This historical aggregate includes later-linked identities.

## Files added at this stage

* [`sparse/admission_recovery.csv`](sparse/admission_recovery.csv)
* [`sparse/gate_transfer.csv`](sparse/gate_transfer.csv)
