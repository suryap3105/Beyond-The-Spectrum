"""Read only the three pinned BEAMS fit archives. Never import external code."""
from collections import OrderedDict
import hashlib
import io
from pathlib import Path
import pickle
from urllib.request import urlopen
import zipfile

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[1] / "tmp" / "ibc_public"
REV = "801cc280baa905c7ded02384f3be08136c580875"
SHA = {
    "spec": "ffa4b09c3663881fdb8dcc3cd6f1c5454fdf1eb307da36588bc054c578efeca9",
    "phot": "ffd2ba14a59bff532bf166bebdee4d5ffac845de36de1e5e527e713f381980b8",
    "none": "ddb96d27799234324b92a1d310e6000a4e3dec606b99c6add1668c7c03e16a85",
}


class Record:
    pass


class Result(dict):
    pass


class Ignored:
    """Discard the Astropy table and its columns, including all raw visits."""
    def __new__(cls, *args):
        return object.__new__(cls)

    def __setstate__(self, state):
        pass


def reconstruct(cls, *args):
    if cls is Ignored:
        return Ignored()
    if cls is not np.ndarray:
        raise ValueError("Unexpected array class")
    return np._core.multiarray._reconstruct(cls, *args)


class ArchiveReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("__main__", "real_SN"): Record,
            ("sncosmo.utils", "Result"): Result,
            ("astropy.table.table", "Table"): Ignored,
            ("astropy.table.column", "Column"): Ignored,
            ("collections", "OrderedDict"): OrderedDict,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
            ("numpy.core.multiarray", "_reconstruct"): reconstruct,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError((module, name))
        return allowed[module, name]


def archive(case, download=False):
    filename = f"fitted_sne_real_050126_{case}.npz"
    path = CACHE / filename
    if not path.exists() and download:
        url = f"https://raw.githubusercontent.com/asmuzsoy/beams_ext/{REV}/{filename}"
        with urlopen(url, timeout=60) as response:
            blob = response.read(25_000_000)
    else:
        blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA[case]:
        raise ValueError(f"Unexpected archive hash for {case}")
    if not path.exists():
        CACHE.mkdir(exist_ok=True, parents=True)
        path.write_bytes(blob)
    return zipfile.ZipFile(io.BytesIO(blob))


def read_fits(case, download=False):
    rows = []
    names = set()
    with archive(case, download) as z:
        for family in ["ia", "ibc"]:
            with z.open(family + ".npy") as f:
                if np.lib.format.read_magic(f) != (1, 0):
                    raise ValueError("Unexpected array format")
                shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                objects = ArchiveReader(f).load()
                assert objects.shape == shape and dtype.hasobject
                for sn in objects:
                    assert (sn.true_class == "SN Ia") == (family == "ia")
                    if not sn.name or sn.name in names:
                        raise ValueError("Missing or duplicate identifier")
                    names.add(sn.name)
                    a, b = sn.ia_fit, sn.ibc_fit
                    rows.append(dict(y=int(family == "ibc"), z=a["z"], x0=a["x0"],
                                     x1=a["x1"], c=a["c"], salt_chi=a["chisq"],
                                     mej=b["mej"], fni=b["fni"], vej=b["vej"],
                                     arnett_chi=b["chisq"]))
    d = pd.DataFrame(rows)
    assert np.isfinite(d.to_numpy()).all()
    return d
