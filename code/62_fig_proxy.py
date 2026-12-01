"""Supplementary figure on the orientation behaviour of the box measures, from the code of code/09_figures_gt.py
restricted to this figure, with the axis label and title in the terms of the manuscript."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patches as mp
from PIL import Image; from scipy.ndimage import rotate
sys.path.insert(0,'code'); from inventory import *
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6, 'figure.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'stix', 'font.serif': ['STIXGeneral', 'DejaVu Serif']})
COL={0:'#4477aa',1:'#ee6677',2:'#228833'}; NAME={0:'line',1:'block',2:'pit'}; BC={'Low':'#dddddd','Moderate':'#fdd49e','High':'#fc8d59','Critical':'#b30000'}
df=pd.read_csv('results/tiles_gt_inventory.csv')
# --- Figure: SAM proxy analysis (line instances)
I=pd.read_csv('results/sam_instances.csv'); M=np.load('results/sam_masks.npz')
L=I[(I.cls==0)&(I.mask_area>0)]
angles=range(0,91,5); A=[];D=[]
for r in L.itertuples():
    shp=M[r.stem+'_shape']; m=np.unpackbits(M[r.stem])[:np.prod(shp)].reshape(shp)[r.inst].astype(bool)
    ys,xs=np.where(m); sub=m[ys.min():ys.max()+1,xs.min():xs.max()+1]; pad=int(np.hypot(*sub.shape))+2
    can=np.zeros((2*pad,2*pad),bool); can[pad-sub.shape[0]//2:pad-sub.shape[0]//2+sub.shape[0],pad-sub.shape[1]//2:pad-sub.shape[1]//2+sub.shape[1]]=sub
    a=[];d=[]
    for th in angles:
        rm=rotate(can,th,order=0,reshape=False)>0; yy,xx=np.where(rm); ww,hh=xx.max()-xx.min()+1,yy.max()-yy.min()+1; a.append(ww*hh); d.append(np.hypot(ww,hh))
    A.append(np.array(a)/a[0]); D.append(np.array(d)/d[0])
A=np.array(A); D=np.array(D)
fig,ax=plt.subplots(1,3,figsize=(7.2,2.2))
ex=L.sort_values('bbox_diag',ascending=False).iloc[[5,40]]
for k,(r,a) in enumerate(zip(ex.itertuples(),ax[:2])):
    shp=M[r.stem+'_shape']; m=np.unpackbits(M[r.stem])[:np.prod(shp)].reshape(shp)[r.inst].astype(bool)
    img=np.asarray(Image.open(f'data/HighRPD/images/{r.stem}.jpg')); a.imshow(img); a.imshow(np.ma.masked_where(~m,m),cmap='autumn',alpha=0.7,vmin=0,vmax=1)
    b=read_yolo_txt(f'data/HighRPD/labels/{r.stem}.txt')[r.inst]; a.add_patch(mp.Rectangle(((b[1]-b[3]/2)*640,(b[2]-b[4]/2)*640),b[3]*640,b[4]*640,fill=False,ec=COL[0],lw=0.9)); a.axis('off')
    a.set_title(f'({"ab"[k]}) box area {r.bbox_area:.3f}, diagonal {r.bbox_diag:.2f}, mask fill {r.mask_fill:.2f}',fontsize=6.5)
th=np.array(list(angles))
for arr,c,l in [(A,'#ee6677','bounding-box area'),(D,'#4477aa','bounding-box diagonal')]:
    med=np.median(arr,0); ax[2].plot(th,med,color=c,label=l); ax[2].fill_between(th,np.percentile(arr,25,0),np.percentile(arr,75,0),color=c,alpha=0.2)
ax[2].set_xlabel('Rotation of crack mask (degrees)'); ax[2].set_ylabel('Value relative to 0 degrees'); ax[2].legend(frameon=False,fontsize=6.5); ax[2].set_title('(c) Orientation sensitivity (n=%d linear-crack masks)'%len(L),fontsize=6.5); ax[2].spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('figures/fig_proxy_orientation.pdf'); plt.savefig('figures/fig_proxy_orientation.png',dpi=200); plt.close()
