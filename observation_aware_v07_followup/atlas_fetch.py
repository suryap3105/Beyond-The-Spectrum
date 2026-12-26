"""Resumable ATLAS FP acquisition, limited to the three sealed sky positions.

No account creation, saved credentials, redirects, task deletion or automatic admission.
Run without arguments to inspect readiness. Only --submit makes network requests.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse
import hashlib
import json
import math
import os
import re
import time
from urllib.parse import urlsplit
import requests
from common import ROOT, OUT, digest, rows, require, dump, write
from linkage import xyz, sep

BASE = 'https://fallingstar-data.com/forcedphot/'
JOBS = ROOT.parent/'observation_aware_v07_atlas_jobs'
PLAN_HASH = 'a4e0a7c6f01a6de89594ca31a71d1cc3fcb3d3e98663441879bbe20ce4a29a9d'


def plan():
    p = OUT/'forced_requests.csv'
    require(digest(p) == PLAN_HASH, 'Unexpected target file')
    return rows(p)


def service_url(s, task=False):
    require(isinstance(s,str) and s.startswith(BASE) and re.fullmatch(r'[a-zA-Z0-9:/_.-]+',s), 'Unexpected ATLAS URL')
    u = urlsplit(s)
    require(u.netloc=='fallingstar-data.com' and '..' not in u.path, 'External or invalid URL')
    if task:
        require(re.fullmatch(r'/forcedphot/queue/[0-9]+/',u.path), 'Unexpected task path')
    return s


class RefusedSubmission(ValueError):
    """The server explicitly declined the POST, so no task exists."""


def parse_result(data, target):
    lines = [l for l in data.decode('utf-8-sig').splitlines() if l.strip()]
    require(len(lines)>1, 'Empty ATLAS response')
    header = lines[0].lstrip('# ').split()
    needed = {'MJD','uJy','duJy','F','err','chi/N','RA','Dec','Obs'}
    require(len(set(header))==len(header) and needed <= set(header), 'Missing ATLAS columns')
    out,seen = [],set()
    for line in lines[1:]:
        fields = line.split()
        require(len(fields)==len(header), 'Wrong column count')
        r = dict(zip(header,fields))
        d = sep(xyz(r['RA'],r['Dec']),xyz(target['ra'],target['dec']))
        require(d is not None and d<=1, 'Target does not match')
        t = float(r['MJD'])
        require(math.isfinite(t) and float(target['mjd_min'])<=t<100000, 'Invalid MJD')
        f,e,c = map(float,(r['uJy'],r['duJy'],r['chi/N']))
        flags = []
        if not (math.isfinite(f) and math.isfinite(e) and e>0):
            flags.append('invalid_flux_or_error')
        if r['F'] not in ('c','o'):
            flags.append('other_band')
        if r['err']!='0' or not math.isfinite(c) or c<0 or c>10 or e>160:
            flags.append('quality')
        if r['Obs'] in seen:
            flags.append('repeated_observation')
        seen.add(r['Obs'])
        out.append(dict(**r,position_delta_arcsec=d,review_flags='|'.join(flags),admitted=False))
    return out


def request(method, url, headers, deadline, **kw):
    # Never retry an uncertain POST. A server refusal with HTTP 429 is explicit.
    for _ in range(12):
        require(time.monotonic()<deadline, 'Polling deadline reached')
        resp = requests.request(method,service_url(url),headers=headers,timeout=(15,120),
                                allow_redirects=False,**kw)
        if resp.status_code==429 or (method=='GET' and resp.status_code in (500,502,503,504)):
            delay = resp.headers.get('Retry-After','')
            seconds = max(10,int(delay)) if delay.isdigit() else 60
            require(time.monotonic()+seconds<deadline, 'Retry window exceeds deadline')
            time.sleep(seconds)
            continue
        if method=='POST' and resp.status_code in (400,401,403,422):
            raise RefusedSubmission('ATLAS HTTP '+str(resp.status_code))
        require(resp.status_code==(201 if method=='POST' else 200), 'ATLAS HTTP '+str(resp.status_code))
        return resp
    raise ValueError('Retry limit reached')


def job(root, target, token, deadline):
    folder = root/target['name']
    folder.mkdir(parents=True,exist_ok=True)
    state, raw = folder/'task.json',folder/'result.txt'
    fields = {k:target[k] for k in ('ra','dec','mjd_min')}
    auth = {'Authorization':'Token '+token,'Accept':'application/json'}
    if state.exists():
        saved = json.loads(state.read_bytes())
        require(saved['fields']==fields, 'Task target changed')
        if saved.get('status')=='refused':
            require(not raw.exists(), 'Refused task with unbound data')
            return submit_again(folder, target, fields, auth, deadline, state, raw)
        url = service_url(saved.get('url'),True)
    else:
        require(not raw.exists() and not (folder/'receipt.json').exists(), 'Orphaned data')
        # Exclusive reservation prevents a second POST after interruption or timeout.
        with state.open('x',encoding='utf8') as f:
            json.dump(dict(fields=fields,status='check queue before resubmitting'),f)
        url = submit(fields,auth,deadline,state)
    return collect(folder,target,fields,auth,deadline,raw,url)


def submit(fields,auth,deadline,state):
    try:
        result = request('POST',BASE+'queue/',auth,deadline,data=fields).json()
    except RefusedSubmission:
        dump(state,dict(fields=fields,status='refused'))
        raise
    url = service_url(result['url'],True)
    dump(state,dict(fields=fields,url=url))
    return url


def submit_again(folder,target,fields,auth,deadline,state,raw):
    retry = folder/'retry.lock'
    with retry.open('x',encoding='utf8') as f:
        json.dump(dict(fields=fields,status='check queue before resubmitting'),f)
    require(json.loads(state.read_bytes()).get('status')=='refused','Already resumed')
    retry.replace(state)
    return collect(folder,target,fields,auth,deadline,raw,submit(fields,auth,deadline,state))


def collect(folder,target,fields,auth,deadline,raw,url):
    if not raw.exists():
        while True:
            status = request('GET',url,auth,deadline).json()
            if status['finishtimestamp']:
                require(not status.get('error_msg') and status.get('result_url'), 'Task finished without usable data')
                result_url = service_url(status['result_url'])
                data = request('GET',result_url,{'Authorization':auth['Authorization']},deadline).content
                parse_result(data,target)
                tmp = folder/'download.partial'
                tmp.write_bytes(data)
                tmp.replace(raw)
                break
            time.sleep(15)
    data = raw.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    receipt = folder/'receipt.json'
    if receipt.exists():
        require(json.loads(receipt.read_bytes())['sha256']==sha,'Raw file changed')
    values = parse_result(data,target)
    write(folder/'review_only.csv',values)
    dump(receipt,dict(target=target['name'],fields=fields,sha256=sha,rows=len(values),admitted=False))
    return len(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit',action='store_true')
    args = parser.parse_args()
    token = os.environ.get('ATLAS_API_TOKEN','').strip()
    targets = plan()
    print('Prepared',len(targets),'positions. API token present:',bool(token))
    if not args.submit:
        return
    if not token:
        raise SystemExit('ATLAS_API_TOKEN unavailable. No jobs submitted.')
    deadline = time.monotonic()+3600
    failures = []
    for t in targets:
        try:
            print(t['name'],job(JOBS,t,token,deadline),'rows, pending review')
        except (requests.RequestException,ValueError,TypeError,KeyError,OSError) as exc:
            failures.append(t['name'])
            print(t['name'],type(exc).__name__,'Check the ATLAS queue and local task receipt.')
    if failures:
        raise SystemExit('Unresolved jobs for '+', '.join(failures))


if __name__ == '__main__':
    main()
