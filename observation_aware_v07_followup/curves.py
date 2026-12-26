"""Read the published ATClean pairs by column name and MJDbin, without extracting ZIP paths."""
from collections import Counter, defaultdict
from hashlib import sha256
import math
import re
from zipfile import ZipFile
from common import I, FOCUS, require, write, dump

FIELDS = 'MJD MJDbin uJy duJy stdev x2 Nclip Ngood Nexcluded Mask m dm'.split()
PATTERN = re.compile(r'LCdata/([^/]+)/\1\.([co])\.1\.00days(_zp_corr)?\.lc\.txt')
MISSING = ('None', 'NaN', 'nan', 'NA')


def number(value):
    return math.nan if value in MISSING else float(value)


def parse(b, key, comments):
    header = None
    bins = {}
    for line, s in enumerate(b.decode('utf-8').splitlines(), 1):
        s = s.strip()
        if not s:
            continue
        if s.startswith('#'):
            comments.append(dict(member=key, line=line, excluded_content=s))
            continue
        tokens = s.split()
        if header is None:
            header = ['x2' if t == 'X2norm' else t for t in tokens]
            require(sorted(header) == sorted(FIELDS), key + ' columns')
            continue
        require(len(tokens) == len(header), key + ' width')
        row = dict(zip(header, tokens))
        bucket = float(row['MJDbin'])
        require(math.isfinite(bucket) and bucket not in bins, key + ' repeated/invalid bin')
        bins[bucket] = (line, row)
    require(header is not None and bins, key + ' empty')
    return bins


def usable(r):
    t, f, e = map(number, (r['MJD'], r['uJy'], r['duJy']))
    return (int(r['Mask'], 0) == 0 and int(r['Ngood']) > 0 and math.isfinite(t)
            and abs(t - float(r['MJDbin'])) <= .5 and math.isfinite(f) and math.isfinite(e) and e > 0)


def compare(raw, corrected):
    """A common bin is not evidence of common exposure IDs."""
    delta = []
    mismatch = 0
    for t in sorted(raw.keys() & corrected.keys()):
        r, c = raw[t][1], corrected[t][1]
        if any(r[k] != c[k] for k in ('MJD', 'duJy', 'Mask', 'Ngood', 'Nclip', 'Nexcluded')):
            mismatch += 1
        d = number(c['uJy']) - number(r['uJy'])
        if math.isfinite(d):
            delta.append(d)
    low, high = (min(delta), max(delta)) if delta else (None, None)
    changed = any(abs(d) > 1e-6 for d in delta)
    return dict(common=len(raw.keys() & corrected.keys()), original_only=len(raw.keys() - corrected.keys()),
                corrected_only=len(corrected.keys() - raw.keys()), changed_context=mismatch,
                finite_pairs=len(delta), delta_min=None if low is None else round(low, 7),
                delta_max=None if high is None else round(high, 7), flux_changes=changed,
                nonconstant_delta=bool(delta and high-low > 2.01e-6))


def build(out, cat, extra=()):
    curves, exceptions, comments, focus = [], [], [], []
    by_object = defaultdict(list)
    with ZipFile(I/'LCdata.zip') as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and z.testzip() is None, 'duplicate member or CRC')
        pairs = defaultdict(dict)
        for name in names:
            if not name.startswith('LCdata/') or not name.endswith('.lc.txt'):
                continue
            m = PATTERN.fullmatch(name)
            require(m and m[1] in cat, name)
            pairs[m[1], m[2]][bool(m[3])] = name
        require(len(pairs) == 3449 and {p[0] for p in pairs} == set(cat), 'incomplete coverage')
        for (obj, band), members in sorted(pairs.items()):
            require(len(members) == 2, 'missing product')
            a, b = z.read(members[False]), z.read(members[True])
            start = len(comments)
            raw = parse(a, members[False], comments)
            corr = parse(b, members[True], comments)
            diff = compare(raw, corr)
            for t in sorted(raw.keys() ^ corr.keys()):
                src = corr if t in corr else raw
                exceptions.append(dict(name=obj, band=band, MJDbin=t, only_in=members[t in corr],
                                       line=src[t][0], diagnostic_use=False))
            good, negative, highsn, allneg = 0, 0, 0, 0
            for t, (line, r) in sorted(corr.items()):
                ok = usable(r)
                f, e = number(r['uJy']), number(r['duJy'])
                linked = t in raw
                allneg += f < 0
                good += ok
                negative += ok and f < 0
                highsn += ok and f >= 5 * e
                if obj in FOCUS or obj in extra:
                    other = raw.get(t, ('', {}))
                    focus.append(dict(name=obj, band=band, member=members[True], line=line,
                                      **{k:r[k] for k in FIELDS}, original_line=other[0],
                                      original_uJy=other[1].get('uJy',''), mask0_usable=ok,
                                      paired=linked, clock='unverified', independent=False,
                                      exposure_ids='', reference_id='', admitted=False))
            record = dict(name=obj, band=band, original=members[False], corrected=members[True],
                          original_hash=sha256(a).hexdigest(), corrected_hash=sha256(b).hexdigest(),
                          original_rows=len(raw), corrected_rows=len(corr), **diff,
                          comments_both=len(comments)-start, mask0_usable=good,
                          negative_all=allneg, negative_mask0=negative, sn5_mask0=highsn,
                          admitted=False)
            curves.append(record)
            by_object[obj].append(record)
    write(out/'curves.csv', curves)
    write(out/'variant_only.csv', exceptions)
    write(out/'comments.csv', comments)
    write(out/'atlas_focus.csv', [r for r in focus if r['name'] in FOCUS])
    if extra:
        write(out/'atlas_new_ib.csv', [r for r in focus if r['name'] not in FOCUS])
    total = {k:sum(r[k] for r in curves) for k in
             ('original_rows','corrected_rows','common','original_only','corrected_only','changed_context',
              'negative_all','mask0_usable','negative_mask0','sn5_mask0','flux_changes','nonconstant_delta')}
    total.update(events=len(by_object), pairs=len(curves), comments=len(comments),
                 unequal_length=sum(r['original_rows'] != r['corrected_rows'] for r in curves),
                 different_bins=sum(bool(r['original_only'] or r['corrected_only']) for r in curves),
                 changed_events=len({r['name'] for r in curves if r['flux_changes']}),
                 missing_cyan=sum(len(x) == 1 and x[0]['band']=='o' for x in by_object.values()),
                 focus_masks=Counter(r['name']+'/'+r['band']+'/'+r['Mask'] for r in focus if r['name'] in FOCUS))
    dump(out/'photometry.json', total)
    return focus, by_object
