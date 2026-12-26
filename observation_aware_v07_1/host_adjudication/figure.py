"""Plot header-registered source data and catalogue marks as separate layers."""
import sys,json,csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def render(out):
    obs=read(out/'hosts/host_observation.csv')
    fields=sorted({r['parent_id'] for r in obs})
    img=Image.new('RGB',(1440,1570),'#f6f8fa')
    d=ImageDraw.Draw(img)
    def put(x,y,label,size=20,bold=False):
        font=ImageFont.truetype('C:/Windows/Fonts/arial'+('bd' if bold else '')+'.ttf',size)
        d.text((x,y),label,font=font,fill='#173349')
    put(42,22,'Host fields  /  OANet 0.7.1',34,True)
    put(42,72,'Cyan cross = event      Amber ring = proposed catalogue centre      Each image uses its own intensity stretch and native orientation.',20)
    for j,name in enumerate(fields):
        x=44+347*(j%4); y=123+346*(j//4)
        records=[r for r in obs if r['parent_id']==name]
        first=records[0]
        p=out/'hosts/planes'/(name+'.pgm')
        with Image.open(p) as a:
            w,h=a.size
            img.paste(a.convert('RGB').resize((296,296)),(x,y+31))
        put(x,y,name,20,True)
        put(x+161,y+3,first['survey'],15)
        def xy(u,v):
            return x+round((float(u)+.5)*296/w),y+31+round((float(v)+.5)*296/h)
        for r in records:
            if not r['centre_x']:continue
            a,b=xy(r['centre_x'],r['centre_y'])
            if x+5<a<x+291 and y+36<b<y+322:
                d.ellipse((a-7,b-7,a+7,b+7),outline='#ffb329',width=2)
        a,b=xy(first['x'],first['y'])
        for m in [-1,1]:
            d.line((a+m*3,b,a+m*14,b),'#00e6ff',2)
            d.line((a,b+m*3,a,b+m*14),'#00e6ff',2)
        length=round(30/float(first['arcsec_pixel'])*296/w)
        d.line((x+12,y+312,x+12+length,y+312),'white',3)
    put(44,1515,'White bars mark 30 arcsec.  Legacy Surveys DR10 r and STScI DSS red plates.  Markers do not establish host membership.',18)
    img.save(out/'hosts/fields.png')
if __name__=='__main__':render(Path(sys.argv[1]))
