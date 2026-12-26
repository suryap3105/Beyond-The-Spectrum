"""Copy fixed aggregate evidence only. No scores, input or outcome tables."""
import hashlib,subprocess,csv,json
from pathlib import Path
files={}
def take(folder,names):
 for name in names.split():
  p=folder+'/'+name
  k=name
  if k in files:k=folder.replace('/','_')+'_'+name
  files[k]=p
take('manuscript_full','OANet.tex history.tex physics.tex selection.tex evaluation.tex limitations.tex evidence.csv benchmarks.csv')
take('project_history','PROJECT_HISTORY.md')
take('tail_physical','E_CONFIG.json E_PREREGISTRATION.md GATE_D.md GATE_E.md E/fit.py')
take('tail_physical/E/results','queues.csv paired_differences.csv strata.csv paired_pauc.csv')
take('ibc_comparison','surfaces.py precision/validation.csv')
take('host_dev/confirmation','CONFIG.json PREREGISTRATION.md results/testing.json results/queues.csv results/population.csv results/paired.csv results/availability.csv')
take('host_dev/host_exploration/results','metrics.csv paired.csv')
take('g7_round','G7_RESULTS.md STAGE1_QUALITY.md GATE_S.md G7_PROTOCOL.md G7_ANALYSIS.md freeze/receipt.json freeze/config.json')
take('g7_round/development','summary.csv paired.csv')
take('g7_round/release/outcomes','summary.csv paired.csv contamination.csv')
take('posthoc_audit','LIMITATIONS.md')
take('posthoc_audit/tables','registry_bounds.csv registry_recall.csv taxonomy.csv pairwise_inventory.csv')
def git(folder,*args):
 return subprocess.run(['git','-C',str(folder),*args],capture_output=True).stdout
def sha(b):return hashlib.sha256(b).hexdigest()
root=Path('..')
info={}
for k,p in files.items():
 fp=root/p;b=fp.read_bytes();folder=root/p.split('/')[0]
 if (folder/'.git').exists():
  ref=git(folder,'rev-parse','HEAD').decode().strip()
  old=git(folder,'show',ref+':'+p.split('/',1)[1])
  if old.replace(b'\r\n',b'\n')!=b.replace(b'\r\n',b'\n'):print('untracked',p);ref=''
 else:ref=''
 k=k.replace('/','_')
 Path('evidence/'+k).write_bytes(b)
 info[k]=[p,sha(b),ref]
for repo in ['host_dev','tail_physical','g7_round','posthoc_audit']:
 Path('evidence/'+repo+'.dates').write_bytes(git(root/repo,'log','--format=%as %H %s','--reverse'))
Path('evidence/manifest.json').write_text(json.dumps(info,indent=1))
print(list(info))
