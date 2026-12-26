"""Resolve protected historical identities even when one record lacks coordinates."""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from v96_census import aliases


def unit_vectors(rows):
    ra, dec = np.deg2rad(rows.ra.to_numpy()), np.deg2rad(rows.dec.to_numpy())
    return np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])


@lru_cache(maxsize=1)
def protected():
    ledger = pd.read_csv("results/phase_v96/identity_records.csv.gz")
    blocked = ledger.role.fillna("").str.contains("eval|reserve|control|template",case=False)
    records = ledger[ledger.parent.isin(ledger.loc[blocked,"parent"])]
    names = set().union(*(aliases(r.aliases,r.parent) for r in records.itertuples()))
    coordinates = records.dropna(subset=["ra","dec"])
    return names, cKDTree(unit_vectors(coordinates))


def excluded(h):
    names, positions = protected()
    mask = np.array([bool(aliases(oid,row.parent,getattr(row,"IAUID","")) & names)
                     for oid,row in h.iterrows()], dtype=bool)
    good = np.isfinite(h.ra) & np.isfinite(h.dec)
    if good.any():
        distance, _ = positions.query(unit_vectors(h[good]))
        mask[good] |= distance <= 2*np.sin(np.deg2rad(3/3600)/2)
    return mask
