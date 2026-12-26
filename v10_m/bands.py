"""Optional public archive refresh in a new cache. No scores, roles or labels sent."""
from pathlib import Path
import csv, gzip, io, json, time, re, urllib.parse, urllib.request, hashlib
from datetime import datetime, timezone
D = Path(__file__).resolve().parent
URL = 'https://tap.alerce.online/tap/sync'


def download():
    dest = D/'archive'
    dest.mkdir(exist_ok=True)
    with (D.parent/'v101s/results/joint_parents.csv').open() as stream:
        ids = sorted({r['object_id'] for r in csv.DictReader(stream)})
    assert len(ids) == 4577 and all(re.fullmatch('ZTF[0-9]{2}[a-z]{7}', s) for s in ids)
    for n in range(0, len(ids), 180):
        group = ids[n:n+180]
        query = ('SELECT oid,mjd,fid,magpsf,sigmapsf,isdiffpos,rb,dubious FROM ztf.detection '
                 'WHERE fid=3 AND oid IN (' + ','.join("'"+s+"'" for s in group) + ')')
        path = dest/f'i{n:04}.csv.gz'
        if path.exists():
            continue
        url = URL+'?'+urllib.parse.urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',
                                                   MAXREC=100000, QUERY=query))
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=42) as reply:
                    raw = reply.read().replace(b'\r\r\n',b'\n')
                reader = csv.DictReader(io.StringIO(raw.decode()))
                assert 'oid' in reader.fieldnames, raw[:140]
                rows = list(reader)
                assert len(rows)<100000 and all(r['oid'] in group and int(r['fid'])==3 for r in rows)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2+attempt)
        path.write_bytes(gzip.compress(raw,mtime=0))
        path.with_suffix('.json').write_text(json.dumps(dict(url=URL,query=query,rows=len(rows),
            sha256=hashlib.sha256(raw).hexdigest(),utc=datetime.now(timezone.utc).isoformat()),indent=2))
        print(n,len(group),len(rows),flush=True)
        time.sleep(.5)


if __name__ == '__main__':
    download()
