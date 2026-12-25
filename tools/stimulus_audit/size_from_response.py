#!/usr/bin/env python3
"""Stimulus diameter estimated from the cortical response (24/12/2026), for sizes the lab sheet leaves unclear.

Each condition's mean map (201118a camera, fit mask) is matched to discs of different diameters, projected through the
Schira map and blurred; small shifts are allowed. The response spreads, so the best diameter is larger than the real
one. The filled circles of 13/6 (0.3) and 23/5 (0.8), whose sizes are documented, give the calibration.
Brackets: 5-95% over 200 trial resamples.

    scripts/py tools/stimulus_audit/size_from_response.py
"""
import numpy as np,pandas as pd
from scipy.ndimage import gaussian_filter
from src.schira_encoding.io import load_session_transform,load_target_map
from src.schira_encoding.targets import warp_target_to_anchor
from src.schira_encoding.lut import SchiraLUT
from src.paths import resolve_data_path,project_root
R=project_root(); root=resolve_data_path('Data/VSD_Encoder_01/session_register/RAW_201118a',R)
lut=SchiraLUT.load('experiments/schira_and_reg_revised/lut/lut__set-revised_201118__anchor-201118a__vsd-100x100__canvas-210__input-224.npz')
m=np.load('experiments/noise_ceiling_roi/rois/global_noise_ceiling_hull__cleaned_thr0.80__reg-raw-rigid-201118a-with270618b__mask.npy').astype(bool)&lut.valid
d=pd.read_parquet('../Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046/manifest.parquet')
y0=lut.y_deg; y0=y0 if np.nanmedian(y0[m])<0 else -y0
print('field in mask x %.2f..%.2f y %.2f..%.2f'%(np.nanmin(lut.x_deg[m]),np.nanmax(lut.x_deg[m]),np.nanmin(y0[m]),np.nanmax(y0[m])))
C=[('130618c',1,'filled, KNOWN 0.3'),('130618c',2,'filled, KNOWN 0.3'),('130618d',1,'filled, KNOWN 0.3'),('130618d',2,'filled, KNOWN 0.3'),('230518b',1,'filled, KNOWN 0.8'),('230518b',2,'filled, KNOWN 0.8'),
('290518a',2,'29/5 filled white 0.3?'),('290518a',5,'29/5 filled black 0.3?'),('290518a',3,'29/5 contour white 0.3?'),('290518a',7,'29/5 contour black 0.3?'),('290518a',1,'29/5 point white 0.1?'),('290518a',4,'29/5 point black 0.1?'),
('100718a',4,'contour "0.3 radius"'),('100718b',4,'contour "0.3 radius"'),('240718b',4,'contour "0.3 diameter"'),('240718c',4,'contour "0.3 diameter"'),('270618b',4,'contour "0.3 diameter"'),
('100718b',1,'point "0.1 diameter"'),('240718b',1,'point "0.1 diameter"'),('240718c',1,'point "0.1 diameter"'),('270618b',1,'point "0.1 diameter"')]
Ds=np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9,1.,1.2,1.4]); sig=(3,5,7); sh=[(a,b) for a in range(-9,10,3) for b in range(-9,10,3)]
dist=np.where(lut.valid,np.hypot(lut.x_deg-.6,y0+.75),9.)
T={}
for s in sig:
    L=[]
    for D in Ds:
        t=gaussian_filter(np.clip((D/2+.03-dist)/.06,0,1),s)
        for a,b in sh: v=np.roll(t,(a,b),(0,1))[m]; v=v-v.mean(); L.append(v/np.linalg.norm(v))
    T[s]=np.array(L)
rng=np.random.default_rng(0); rows=[]
for s,c,l in C:
    g=d[(d.date==s)&(d.condition_num==c)]; tr=load_session_transform(session=s,anchor_session='201118a',monkey='gandalf',register_root=root)
    Y=np.stack([warp_target_to_anchor(load_target_map(resolve_data_path(p,R),(100,100)),tr)[m] for p in g.nc_path]).astype(float)
    ok=np.isfinite(Y).all(0); Y=np.where(ok,Y,0); W=rng.multinomial(len(Y),np.ones(len(Y))/len(Y),200)/len(Y); W=np.r_[np.full((1,len(Y)),1/len(Y)),W]
    B=W@Y; B-=B.mean(1,keepdims=True); B/=np.linalg.norm(B,axis=1,keepdims=True)
    rec=[f'{s} c{c}',l,len(Y)]
    for q in sig:
        r=(B@T[q].T).reshape(len(B),len(Ds),-1).max(2); best=Ds[r.argmax(1)]
        rec.append(f'{best[0]:.1f} [{np.percentile(best[1:],5):.1f}-{np.percentile(best[1:],95):.1f}] r{r[0].max():.2f}')
    rows.append(rec)
print(pd.DataFrame(rows,columns=['cond','stimulus','n']+[f'best D, blur {q}px' for q in sig]).to_string())
