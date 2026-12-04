import pickle, numpy as np, pandas as pd, json
S=pickle.load(open('work/mercati/work/occ_maps.pkl','rb'))
D=pd.read_parquet('work/mercati/work/panel.parquet')
RAW=D.copy()
FULL=['assets_rel','cash_rel','wealth_rel','n_bid','n_ask','mkt_frac','cancel','bid_dev','ask_dev','buy_q','sell_q','buy_dev','sell_dev']
for c in FULL:
    lo,hi=D[c].quantile([.01,.99]); D[c]=D[c].clip(lo,hi)
D['market']=D.slab+':'+D.mlab
out={}
for key,m in S.items():
    lab,matched=key; F=m['F']
    Wt=m['Wt']; P=((D[F].to_numpy(float)-m['mu'])/m['sd']-m['zm'])@Wt
    q=m['q']; j=m['j']; s=m['s']
    inds=[P[:,0]<q[0,0],P[:,0]>q[1,0],P[:,1]<q[0,1],P[:,1]>q[1,1]]
    inreg=inds[j]
    eab = inreg if s>0 else ~inreg
    test=~D.market.isin(set(m['tr'])).to_numpy()
    keep=D.wealth_rel.between(0.9,1.1).to_numpy() if matched else np.ones(len(D),bool)
    sel=test&keep
    prof=pd.DataFrame({c:[RAW.loc[sel&eab,c].mean(),RAW.loc[sel&~eab,c].mean()] for c in FULL},index=['in_EAB','out_EAB']).T
    load=pd.Series(Wt[:,j//2],index=F)
    out[f'{lab}|matched={matched}']=dict(region=['PC1_low','PC1_high','PC2_low','PC2_high'][j],sign=float(s),obs=round(float(m['obs']),2),
        share_in_EAB=round(float(eab[sel].mean()),3),loadings_axis=load.round(3).to_dict(),profile=prof.round(3).to_dict())
    print(key, 'region',out[f'{lab}|matched={matched}']['region'],'sign',s,'gap',round(m['obs'],2),'share',round(eab[sel].mean(),3))
    print(pd.concat([load.rename('loading_axis'),prof],axis=1).round(3))
    # periodo medio
    print('mean period in/out', D.loc[sel&eab,'period'].mean().round(2), D.loc[sel&~eab,'period'].mean().round(2))
json.dump(out,open('work/mercati/work/eab_profilo.json','w'),indent=1)
