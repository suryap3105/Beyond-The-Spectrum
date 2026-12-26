from sources_j import *
import zipfile
UZ='asmuzsoy/beams_ext';TE='fedhere/GPSNtempl'
def get(k,live=False):
    a=file(UZ,'fitted_sne_real_050126_'+k+'.npz',live)
    z=zipfile.ZipFile(io.BytesIO(a))
    print(k,[(v.filename,v.file_size,z.open(v).read(73)[12:44]) for v in z.infolist()][:14],flush=True)
    return a
def run(live):
    lock()
    for k in ['README.md','fit_real_sne_new.py','compare_w_redshifts.ipynb']:
        blob=file(UZ,k,live);print(k,len(blob))
    with ThreadPoolExecutor(2) as w:list(w.map(lambda k:get(k,live),['spec','phot','none']))
if __name__=='__main__':run('live' in sys.argv)
