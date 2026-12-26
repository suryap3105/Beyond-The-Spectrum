from evidence.common import *

def response(record,pid):
    validate('spectral_review',record)
    cfg=config('spectral_review')
    need(record['packet_id']==pid and record['classification'] in cfg['classes'],'response')
    need(record['confidence'] in ['LOW','MEDIUM','HIGH'] and
         set(record['features'])==set(cfg['features']),'review fields')
    for f in record['features'].values():
        need(type(f.get('detected'))==bool and 'alternative_identification' in f and f.get('quality'),'feature')
    if record['classification']=='INDETERMINATE':
        need(record.get('abstention_reason'),'missing abstention reason')
    return record['conflict_declaration']=='none_declared' and record['previous_exposure_declaration']=='not_previously_reviewed'

def adjudicate(pid,records):
    valid=[];readers=set()
    for r in records:
        need(r['reviewer_id'] not in readers,'repeat reviewer')
        readers.add(r['reviewer_id'])
        if response(r,pid):valid.append(r)
    answers=[r['classification'] for r in valid]
    need(len(answers)<=3,'unexpected extra review')
    if len(valid)<2:return 'PENDING'
    if answers[0]!=answers[1] and len(valid)==2:return 'THIRD_REVIEW_REQUIRED'
    if len(set(answers))>1 or 'INDETERMINATE' in answers or not all(r['phase_sufficient'] for r in valid):
        return 'DISPUTED'
    return 'SIGNED_ADJUDICATION_REQUIRED'

def requests(out,packets):
    table(out/'spectroscopy/assignments.csv',
        (dict(packet_id=r['packet_id'],packet_sha256=r['sha256'],slot=i,reviewer=None,delivery='UNASSIGNED',
         status=adjudicate(r['packet_id'],[])) for r in packets for i in [1,2]))
