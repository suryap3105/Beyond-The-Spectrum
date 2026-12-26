"""Check or restore the encrypted sCT-RDT archive. Python 3.12+, age 1.4 and zstandard."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import threading

import zstandard

ROOT = Path(__file__).resolve().parent
JUNCTION = 'oanet_0.8/.python/cpython-3.11-windows-x86_64-none'
RUNTIME = 'oanet_0.8/.python/cpython-3.11.15-windows-x86_64-none'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def receive(pipe, parts, errors):
    try:
        with pipe:
            for part in parts:
                path = ROOT / part['path']
                require(path.stat().st_size == part['bytes'], f'Check Git LFS download of {path.name}')
                digest = hashlib.sha256()
                with path.open('rb') as src:
                    while block := src.read(1024 * 1024):
                        digest.update(block)
                        pipe.write(block)
                require(digest.hexdigest() == part['sha256'], f'Corrupt part {path.name}')
    except Exception as exc:
        errors.append(exc)


def unpack(stream, dest):
    actual = {}
    manifest = None
    with tarfile.open(mode='r|', fileobj=stream, bufsize=256 * 1024) as tar:
        for item in tar:
            name = item.name
            require(manifest is None and name not in actual, 'Duplicate or unexpected item')
            rel = PurePosixPath(name)
            require(rel.parts and not rel.is_absolute() and '..' not in rel.parts
                    and ':' not in name and '\\' not in name, 'Unsafe path')
            path = dest / name if dest else None
            if name == 'ARCHIVE-MANIFEST.json':
                require(item.isfile(), 'Missing archive manifest')
                manifest = json.load(tar.extractfile(item))
                continue
            if item.isdir():
                if path:
                    path.mkdir()
                actual[name] = ('dir', 0, None)
            elif item.islnk():
                target = item.linkname
                require(target in actual and actual[target][0] == 'file', 'Invalid duplicate')
                if path:
                    shutil.copyfile(dest / target, path)
                actual[name] = actual[target]
            else:
                require(item.isfile(), 'Unexpected archive member')
                digest = hashlib.sha256()
                src = tar.extractfile(item)
                out = path.open('xb') if path else None
                try:
                    while block := src.read(1024 * 1024):
                        digest.update(block)
                        if out:
                            out.write(block)
                finally:
                    if out:
                        out.close()
                actual[name] = ('file', item.size, digest.hexdigest())
            if len(actual) % 25000 == 0:
                print(f'Checked {len(actual):,} entries', flush=True)
    while stream.read(1024 * 1024):
        pass
    require(manifest is not None, 'Missing manifest')
    n_files = n_bytes = n_links = 0
    for name, kind, size, timestamp, *hashes in manifest:
        if kind == 'link':
            require(name == JUNCTION and size.replace('\\', '/').endswith('/' + RUNTIME),
                    'Unexpected junction')
            n_links += 1
            continue
        expected = (kind, size, hashes[0] if hashes else None)
        require(actual.pop(name, None) == expected, f'Incorrect file or digest for {name}')
        if kind == 'file':
            n_files += 1
            n_bytes += size
    require(not actual and n_links == 1 and n_files == 206442 and n_bytes == 23905981863,
            'Unexpected file inventory')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key', type=Path, required=True, help='Local age identity file')
    parser.add_argument('--age', default='age', help='Path to age executable')
    parser.add_argument('--to', type=Path, help='New destination folder, omit to verify only')
    args = parser.parse_args()
    dest = args.to.resolve() if args.to else None
    require(args.key.is_file(), 'Missing private key file')
    parts = json.loads((ROOT / 'parts.json').read_text(encoding='utf-8'))
    for i, part in enumerate(parts, 1):
        require(part['path'] == f'parts/sct-rdt.tar.zst.age.{i:04d}', 'Unexpected part path')
        require((ROOT / part['path']).stat().st_size == part['bytes'], 'Run git lfs pull first')
    if dest:
        dest.mkdir(parents=True, exist_ok=False)
    errors = []
    with subprocess.Popen([args.age, '-d', '-i', args.key],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        feed = threading.Thread(target=receive, args=(proc.stdin, parts, errors), daemon=True)
        feed.start()
        try:
            with zstandard.ZstdDecompressor().stream_reader(proc.stdout, closefd=False) as stream:
                manifest = unpack(stream, dest)
            feed.join()
            if errors:
                raise errors[0]
            require(proc.wait() == 0, 'age decryption failed')
        finally:
            if proc.poll() is None:
                proc.kill()
    if dest:
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(dest / RUNTIME), str(dest / JUNCTION))
        else:
            (dest / JUNCTION).symlink_to(Path(RUNTIME).name, target_is_directory=True)
        for name, kind, size, timestamp, *rest in reversed(manifest):
            if kind != 'link':
                os.utime(dest / name, ns=(timestamp, timestamp))
    print('Verified 206,442 files and 23,905,981,863 bytes.')


if __name__ == '__main__':
    main()
