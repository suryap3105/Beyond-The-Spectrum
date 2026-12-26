"""Small-multiples figures from the local audit tables. Requires Pillow."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import OUT, O, A, rows, F, require
from PIL import Image, ImageDraw, ImageFont
import numpy as np

DARK='#163444'
BLUE='#126b8a'
GREY='#617487'
GRID='#d9e4ea'
ORANGE='#ad510e'
PURPLE='#894daa'
RED='#aa422f'


def panel(w,h):
    return Image.new('RGB',(w,h),'white')


def put(d,x,y,s,size=18,c=DARK,bold=False,anchor='la'):
    f=ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',size)
    d.text((x,y),s,font=f,fill=c,anchor=anchor)


def optical(out):
    data=rows(out/'traces.csv')
    grids=[g for g in rows(out/'grid_audit.csv') if g['instrument']!='NIRES']
    img=panel(1600,1510)
    d=ImageDraw.Draw(img)
    put(d,44,25,'Optical spectra of the 12 Ib candidates',38,bold=True)
    put(d,45,82,'Approximate rest wavelength in Å    /    Native flux scaled to the window median    /    Grey shows native data, blue shows smoothing',21)
    put(d,45,116,'Green ticks mark He I at 10,000 km/s for orientation. Tan bands show possible atmospheric absorption. Limits use robust percentiles.',20,GREY)
    for j,g in enumerate(grids):
        x=55+(j%2)*785
        y=171+(j//2)*218
        n=g['name']
        a=np.array([[float(r[k]) for k in ('wave','flux','smoothed')] for r in data if r['spec_id']==g['spec_id']])
        l,h=np.percentile(a[:,1],[1,99])
        X=lambda v:x+int(701*(v-5200)/2250)
        Y=lambda v:y+164-int(126*np.clip((v-l)/(h-l),0,1))
        put(d,x,y,'SN '+n,22,DARK,True)
        put(d,x+701,y,g['instrument']+'   /   '+g['spec_id'],18,GREY,anchor='ra')
        for lo,hi in [(6850,6960),(7150,7350)]:
            d.rectangle((X(lo/(1+float(g['z']))),y+36,X(hi/(1+float(g['z']))),y+166),fill='#faead1')
        for wl in range(5400,7401,400):
            d.line((X(wl),y+36,X(wl),y+166),GRID)
            put(d,X(wl),y+174,str(wl),15,GREY,anchor='ma')
        for wl in [5875.62,6678.15,7065.19]:
            u=X(wl*np.sqrt((299792.458-10000)/(299792.458+10000)))
            d.line((u,y+33,u,y+166),'#7ba993',2)
        for k,col,weight in [(1,'#becbd4',1),(2,BLUE,3)]:
            d.line([(X(v[0]),Y(v[k])) for v in a],col,weight)
        d.line((x,y+167,x+701,y+167),GRID,2)
    put(d,45,1478,'OANet 0.7    /    Technical review only    /    Original TNS and WISeREP sources in results/grid_audit.csv',17,GREY)
    return img


def atlas(out):
    from photometry import anchors
    from evidence import V,mjd
    data=rows(out/'daily.csv')
    raw=rows(out/'measurements.csv')
    epochs=rows(V/'spectroscopy/quality/acquired.csv')
    img=panel(1680,1250)
    d=ImageDraw.Draw(img)
    put(d,48,26,'ATLAS difference flux at the three priority positions',40,DARK,True)
    put(d,48,86,'Days from the first TNS detection in the archived table    /    Daily estimates in µJy    /    Separate vertical scale for each panel',23)
    put(d,48,126,'Pale dots show individual retained exposures. Error bars allow for within-day scatter. Purple lines show the listed spectral dates.',20,GREY)
    for j,(n,origin) in enumerate(anchors().items()):
        y=192+j*332
        put(d,45,y,'SN '+n,26,DARK,True)
        put(d,270,y+4,f'Origin  MJD {origin:.3f}',19,GREY)
        spec=[r for r in epochs if r['object']==n]
        put(d,1610,y+4,'   /   '.join(r['instrument']+'  +%.1f d'%(mjd(r['date_UT'])-origin) for r in spec),19,PURPLE,anchor='ra')
        for k,(band,color,label) in enumerate([('c',BLUE,'Cyan'),('o',ORANGE,'Orange')]):
            x=120+815*k
            xx=x+674
            def visible(t):
                return -20<=t-origin<=80
            g=[(float(r['time']),float(r['flux']),float(r['scaled_error'])) for r in data if
               r['name']==n and r['band']==band and r['time'] and visible(float(r['time']))]
            pts=[(float(r['MJD']),float(r['uJy'])) for r in raw if
                 r['name']==n and r['F']==band and not r['flags'] and visible(float(r['MJD']))]
            low=min([0]+[v-e for t,v,e in g]+[v for t,v in pts])
            high=max([1]+[v+e for t,v,e in g]+[v for t,v in pts])
            X=lambda t: x+round(674*(t-origin+20)/100)
            Y=lambda v: y+266-round(182*(v-low)/(high-low))
            put(d,x,y+44,label+'   /   '+str(len(g))+' daily bins',19,color,True)
            for i in range(5):
                v=low+(high-low)*i/4
                d.line((x,Y(v),xx,Y(v)),GRID)
                put(d,x-12,Y(v),'%.1f'%v,15,GREY,anchor='rm')
            for delta in range(-20,81,20):
                u=X(origin+delta)
                d.line((u,y+78,u,y+270),GRID)
                put(d,u,y+283,str(delta),17,GREY,anchor='ma')
            d.line((x,Y(0),xx,Y(0)),'#98a9b9',2)
            for r in spec:
                t=mjd(r['date_UT'])
                if visible(t):
                    d.line((X(t),y+78,X(t),y+270),PURPLE,2)
            for t,v in pts:
                a,b=X(t),Y(v)
                d.ellipse((a-2,b-2,a+2,b+2),'#bccad2')
            for t,v,e in g:
                a,b=X(t),Y(v)
                d.line((a,Y(v-e),a,Y(v+e)),color,2)
                d.ellipse((a-4,b-4,a+4,b+4),color)
    put(d,48,1205,'ATLAS  /  Tonry et al. 2018, Smith et al. 2020, Shingles et al. 2021    •    Diagnostic only. No template correction or independent phase approval.',18,GREY)
    return img


if __name__=='__main__':
    from io import BytesIO
    require(sys.argv[1:] in ([],['--check']),'plots.py [--check]')
    for file,func in [('spectra.png',optical),('priority.png',atlas)]:
        buf=BytesIO()
        func(OUT).save(buf,format='PNG')
        if sys.argv[1:]:
            require((A/file).read_bytes()==buf.getvalue(),file)
        else:
            (A/file).write_bytes(buf.getvalue())
        print(file,'OK')
