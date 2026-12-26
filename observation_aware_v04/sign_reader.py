"""Offline signature of one saved response. No catalog, roster, or curator program required."""
import argparse
import base64
import datetime as dt
import getpass
import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sign_response(form, packet, reader, pem, dest):
    response = json.loads(form.read_bytes())
    meta = json.loads((packet / "metadata.json").read_bytes())
    if (set(response) != {"case", "stage", "answers"} or response["stage"] != "spectral"
            or response["case"] != packet.name or meta.get("case") != packet.name
            or meta.get("status") != "spectrum available"):
        raise ValueError("Check that the response matches the folder and a spectrum is available.")
    answers = response["answers"]
    fields = {"family", "hydrogen", "helium", "subtype", "phase", "informative",
              "confidence", "alternatives", "rationale"}
    if set(answers) != fields or not all(isinstance(v, str) and v.strip() for v in answers.values()):
        raise ValueError("Incomplete response")
    files = {f: hashlib.sha256((packet / f).read_bytes()).hexdigest()
             for f in ("index.html", "metadata.json", "spectrum.csv")}
    binding = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    password = getpass.getpass("Key password (blank for unencrypted PEM) ")
    key = serialization.load_pem_private_key(pem.read_bytes(), password=password.encode() if password else None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Expected Ed25519 PEM")
    response.update(reader=reader, utc=dt.datetime.now(dt.timezone.utc).isoformat(), evidence_sha256=binding)
    signature = base64.b64encode(key.sign(encode(response))).decode("ascii")
    with dest.open("xb") as out:
        out.write(encode({"body": response, "signature": signature}) + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("form", "packet", "reader", "pem", "dest"):
        parser.add_argument(name, type=str if name == "reader" else Path)
    sign_response(**vars(parser.parse_args()))
