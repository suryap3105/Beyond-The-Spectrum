"""Local release seal. The reviewer must retain the original digest independently."""
from frozen import HERE, VERSION, load, sha, verify, verify_snapshot, digests, insist, dump, write
from rotations import recipe
import argparse

MANIFEST = HERE / "release/manifest.json"
PIN = HERE / "RELEASE.sha256"


def inventory():
    paths = [p for p in HERE.iterdir() if p.is_file() and p != PIN]
    for folder in ["templates", "archive", "evidence"]:
        paths.extend(p for p in (HERE / folder).rglob("*") if p.is_file())
    return digests(paths, HERE)


def integrity():
    verify_snapshot()
    verify(load(HERE / "evidence/identity_inputs.json"))
    insist(recipe() == load(HERE / "evidence/scoring_contract.json"), "Scoring contract changed")
    insist(load(HERE / "protocol.json")["version"] == VERSION, "Version mismatch")


def release():
    insist(not PIN.exists() and not MANIFEST.exists() and not (HERE / "study").exists(), "Already sealed or registered")
    integrity()
    dump(MANIFEST, dict(version=VERSION, files=inventory()))
    write(PIN, sha(MANIFEST))
    return sha(MANIFEST)


def check():
    digest = sha(MANIFEST)
    insist(digest == PIN.read_text().strip(), "Release digest mismatch")
    insist(load(MANIFEST) == dict(version=VERSION, files=inventory()), "Release inventory changed")
    integrity()
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "verify"])
    print(release() if parser.parse_args().action == "freeze" else check())
