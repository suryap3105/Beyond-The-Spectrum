from evidence.common import *

def build(out,data):
    p=out/'atlas_lineage'
    common='source_id metadata evidence_id retrieval_status checksum'.split()
    for asset in ['reference_image','template_asset','calibration_group','science_image']:
        table(p/(asset+'.csv'),[],common)
    table(p/'processing_run.csv',(dict(source_id=j['task'],metadata=encode(j),evidence_id=source(A/'queue.csv'),
         retrieval_status='JOB_ONLY',checksum=sha(A/'queue.csv')) for j in rows(A/'queue.csv')))
    table(p/'image_tokens.csv',(dict(obs_token=r['obs_token'],type='ATLAS_DATA_FILE',source=r['file_id'],
         evidence_id=r['evidence_id'],asset_resolution='UNKNOWN',checksum=None) for r in data))
    edges=[]
    for name in sorted({r['parent_id'] for r in data}):
        d=p/name
        subset=[r for r in data if r['parent_id']==name]
        table(d/'observations.csv',({k:r[k] for k in 'measurement_id parent_id job_id obs_token mjd filter template_regime'.split()} for r in subset))
        for kind in ['references','calibration_groups']:
            table(d/(kind+'.csv'),[],common)
        local=[];unknown=[]
        for r in subset:
            mid=r['measurement_id']
            for kind,target in [('PARENT',name),('ATLAS_FILE',r['obs_token']),('PROCESSING_REQUEST',r['job_id']),
                                ('OBSERVATION_DAY',str(int(r['mjd'])))]:
                local.append(dict(edge_id=digest(mid+kind),from_node=mid,to_node=kind+':'+target,edge_type=kind,
                    status='VERIFIED',evidence_id=r['evidence_id'],confidence='source row or integer day only',
                    reviewer='parser',created_at_utc=STAMP))
            unknown.append(dict(measurement_id=mid,evidence_id=r['evidence_id'],reference='UNKNOWN',template='UNKNOWN',
                calibration='UNKNOWN',pipeline='UNKNOWN',instrument='UNKNOWN',science_image='UNKNOWN',
                reason='No asset linkage in forced output'))
        edges.extend(local)
        table(d/'unknown_links.csv',unknown)
        table(d/'dependency_edges.csv',local)
        save(d/'lineage_report.json',dict(parent_id=name,total_measurements=len(subset),
             unique_obs_tokens=len({r['obs_token'] for r in subset}),verified_reference_links=0,
             suspected_reference_links=0,unknown_reference_links=len(unknown),verified_calibration_groups=0,
             independence_status='UNKNOWN'))
    table(p/'provenance_edge.csv',edges)
