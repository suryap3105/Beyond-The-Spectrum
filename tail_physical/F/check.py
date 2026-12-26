"""Verify recorded artifacts and spelling, without any lock, study score or truth reads."""
from guard import *
from identities import project_csv,sources,name_fields,tokens
from power import lower,wilson

def spelling():
    rows=pd.read_csv(OUT/'ambiguities.csv',dtype=str)
    alt=rows[(rows.iau=='True')&(rows.token!=rows.parent)]
    files=sorted({src for s in alt.sources for src in s.split('|')})
    digests=pd.read_csv(OUT/'identity_sources.csv').set_index('path').sha256
    records=[]
    for path in files:
        assert path.endswith(('.csv','.csv.gz'))
        table=project_csv(path)
        assert sources[-1]['sha256']==digests[path]
        table=table[[k for k in table if k in name_fields]]
        for record in table.itertuples(name=None,index=False):
            fields={k:v for k,v in zip(table.columns,record) if v and tokens(v)}
            identifiers=set().union(*(tokens(s) for s in fields.values()))
            for ident in identifiers.intersection(lookup):
                parent=lookup[ident]
                assert identifiers<=allkeys[parent]
                records.append(dict(parent=parent,alternate=ident,source=path,
                    raw_link=' / '.join(k+'='+v for k,v in fields.items())))
    result=pd.DataFrame(records).drop_duplicates().sort_values(['parent','source','raw_link'])
    save('alias_spellings.csv',result)
    assert set(result.alternate)==set(lookup)

def checks():
    for file in ['identity_check.json','trace_receipt.json','power_receipt.json']:
        receipt=json.loads((OUT/file).read_bytes())
        assert receipt['config_sha256']==CONFIG and receipt['registration']==REG
        assert hashes(receipt['outputs'])==receipt['outputs']
        for key,digest in receipt['programs'].items():
            assert sha(git('show',receipt['implementation']+':F/'+key))==digest
        assert not any(receipt[k] for k in ['fitting','scoring','evaluation'])
    f=pd.read_csv(OUT/'training_clearance.csv').set_index('manifest_row')
    assert f.index.is_unique and len(f)==926 and int((~f.prior_certified).sum())==517
    assert f.eligible.eq(f.reason.eq('clear_under_registered_keys')).all()
    assert not f.filter(regex='^g7_').any().any()
    assert f.tns_key.all() and f.position_count.gt(0).all()
    assert set(ambig.row.astype(int))==set(f[~f.eligible].index)
    e=pd.read_csv(OUT/'excluded_controls.csv')
    assert e.parent.is_unique and e.oid.is_unique and len(e)==3 and e.disposition.eq('exclude').all()
    assert old['date_only_control_count']-len(e)==cfg['NP']['eligible']==474
    d=pd.read_csv(OUT/'development_anchor.csv')
    assert (d.ibc+d.controls==d.parents).all() and d.year.between(2017,2019).all()
    assert d.parents.sum()==len(f[f.survey.eq('ZTF')&f.eligible])
    assert receipt['anchor']['Ibc']==d.ibc.sum()
    c=cfg['power']
    sample=((np.arange(c['paired_draws']*7).reshape(-1,7)*9511)%109)-32
    assert np.allclose(lower(sample,c['lower_quantile']),np.quantile(sample,c['lower_quantile'],axis=0))
    for counts in ([2,2,3,4,1],[9,0,1,5,2],[13,0,1,2,4],[1]*11):
        K=c['K']
        count=np.array(counts)
        planned=count*(np.cumsum(count)<=K)
        exact=np.zeros(len(counts),dtype=int)
        for i,b in enumerate(counts):
            if exact.sum()+b>K:break
            exact[i]=b
        assert np.array_equal(planned,exact)
    grid=pd.read_csv(OUT/'power_grid.csv')
    assert len(grid.groupby(['shared','reference_odds_multiplier']))==len(c['scenarios'])
    selected=[]
    for scenario in c['scenarios']:
        s,b=scenario['shared'],scenario['odds']
        g=grid[(grid.shared==s)&(grid.reference_odds_multiplier==b)].reset_index(drop=True)
        q=b*d.ibc.sum()/(d.controls.sum()+b*d.ibc.sum())
        assert np.allclose(q,g.reference_probability) and np.isclose(g.expected_gain_per_season.iloc[-1],(10-s)*(1-q))
        assert np.allclose(g.power,g.successes/c['trials']) and g.trials.eq(c['trials']).all()
        assert (g[['yield_pass','enrichment_pass','recall_pass']].min(axis=1)>=g.successes).all()
        assert np.allclose([wilson(x,c['trials']) for x in g.successes],g[['mc_low','mc_high']])
        where=[i for i in range(len(g)) if min(g.power.iloc[i:])>=.8]
        assert list(g.index[g.first_sustained_80])==where[:1]
        chosen={0,len(g)-1}
        if where:chosen.update([where[0],max(0,where[0]-1)])
        selected.append(g.loc[sorted(chosen)])
    table=pd.concat(selected)
    save('power_summary.csv',table)
    print(table[['shared','reference_odds_multiplier','expected_gain_per_season','power','mc_low','mc_high','first_sustained_80']].round(4).to_string(index=False))
    write('verified.json',dict(**code(),outputs=hashes(['power_summary.csv','alias_spellings.csv']),
        checks=['registered hashes','development clearance','projected alias spelling','calibration exclusions',
        'development totals','linear quantile','tie blocks','simulation proportions and crossing']))
if __name__=='__main__':
    cfg,p,old,spec=require()
    ambig=pd.read_csv(OUT/'ambiguities.csv',dtype=str)
    allkeys={k:set(v.token) for k,v in ambig.groupby('parent')}
    lookup={z.token:z.parent for z in ambig.itertuples() if z.iau=='True' and z.token!=z.parent}
    spelling()
    checks()
