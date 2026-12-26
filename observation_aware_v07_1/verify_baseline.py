from evidence.common import *
import platform,importlib.metadata as metadata
PINS=('dba17189da4ad79b6d97122303e5dce4a82bf61ee5a1960ff1b96858193abdf5',
      '0120239fca7ce730f75f60fcf452e9454c913a236fdaef6d01c9f11451cadf4e',
      '0721a5a4297d4a20a48be6d82bb478c26dd25b51529544f31dc79157bef8eeb8')

def verify():
    need(sha(ROOT/'config/pins.json')=='75e8ec2d0aa69e322db26273db9083351433aa8b875ed98d7f01290bed52289f','configuration drift')
    need(sha(ROOT/'custodian/cases.dpapi')=='5d79b8e80eec3b48df284fda2621c599c6b2b955e888a1779a696dd33e443386','custodian map')
    import subprocess
    subprocess.run([str(SIG),'-I','-B','-X','utf8',str(ROOT/'signatures.py'),'environment'],check=True)
    need(platform.python_version()==BASELINE['python_version'],'Python drift')
    for n,version in BASELINE['dependency_versions'].items():
        need(metadata.version(n)==version,n)
    inputs={}
    for p,h,count in zip([V/'manifest.json',F/'inventory.json',A/'inventory.json'],PINS,[335,51,54]):
        need(sha(p)==h==BASELINE['inventory_hashes'][source(p)],p)
        files=load(p)
        need(len(files)==count,p)
        inputs[source(p)]=h
        for k,v in files.items():
            f=p.parent/k
            need(sha(f)==v,f)
            inputs[source(f)]=v
    for k,h in load(ROOT/'config/pins.json').items():
        need(sha(ROOT/k)==h,k)
        inputs['release/'+k]=h
    return inputs

if __name__=='__main__':
    print(len(verify()),'inputs verified')
