"""Descriptive numbers that the paper quotes and no other script prints. Output: results/paper_stats.json."""
from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]
import sys, json, numpy as np, pandas as pd, csv
sys.path.insert(0,str(ROOT / "code")); sys.path.insert(0,str(ROOT / "survival"))
import os; os.chdir(ROOT / "code")
from collections import Counter
from scipy.stats import spearmanr, mannwhitneyu, norm, rankdata
import shortlist_support as S
from forward_test import window, SEEDS
out={}
e=pd.read_csv("../survival/data/modules_pubmed/gene_modules_edges.csv")
m=pd.read_csv("../survival/data/mrna_ov_tcga.csv").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID"); m=m.loc[:,~m.columns.duplicated()].apply(pd.to_numeric,errors="coerce")
ok=e.gene_a.isin(m.columns)&e.gene_b.isin(m.columns); C=m[sorted(set(e.gene_a)|set(e.gene_b))].corr()
r=np.array([C.at[a,b] for a,b in zip(e.gene_a[ok],e.gene_b[ok])])
out["tcga_tumours"]=len(m); out["weight_vs_absr"]=spearmanr(e.articles[ok],abs(r),nan_policy="omit")[0]; out["mean_r2_links"]=float(np.nanmean(r**2)); out["mean_absr"]=float(np.nanmean(abs(r)))
V=C.to_numpy(); iu=np.triu_indices(len(V),1); out["all_pairs_absr"]=float(np.nanmean(abs(V[iu]))); out["all_pairs_r2"]=float(np.nanmean(V[iu]**2))
import networkx as nx
G=nx.Graph(); G.add_edges_from(zip(e.gene_a,e.gene_b)); rng=np.random.default_rng(0); ms=[];m2=[]
for k in range(200):
    H=G.copy(); nx.double_edge_swap(H,5*H.number_of_edges(),max_tries=10**8,seed=int(rng.integers(1e9))) if k<60 else None
    if k>=60: break
    v=np.array([C.at[a,b] for a,b in H.edges()]); ms.append(np.nanmean(abs(v))); m2.append(np.nanmean(v**2))
out["rewired60_mean_absr"]=float(np.mean(ms)); out["rewired60_sd"]=float(np.std(ms)); out["rewired60_r2"]=float(np.mean(m2))
out["max_weight"]=e.sort_values("articles",ascending=False).head(12).values.tolist(); out["two_articles"]=int((e.articles==2).sum())
out["prefix_links"]=int((e.gene_a.str[:3]==e.gene_b.str[:3]).sum())
d=nx.multi_source_dijkstra_path_length(G,[s for s in SEEDS if s in G]); out["tiers"]=dict(Counter(d.values())); out["unreached"]=len(G)-len(d); out["deg_seeds"]={s:G.degree(s) for s in SEEDS if s in G}
W=window(S.records(),2022); N=np.array(W["nodes"]); sd=np.isin(N,SEEDS); k=sd[W["i"]]|sd[W["j"]]
out["seed_candidates_2022"]=[int(k.sum()),len(k),int(W["y"][k].sum()),int(W["y"].sum())]
# STRING top 100 (descriptive)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
known,have=S.string_scores(set(N)); inS=np.isin(N,list(have)); k=inS[W["i"]]&inS[W["j"]]; i,j=W["i"][k],W["j"][k]
P={p for p,v in known.items() if len(p)==2 and max(v)>=0.4}; y=np.array([frozenset((N[a],N[b])) in P for a,b in zip(i,j)]).astype(int)
for mo in S.MODELS:
    s=cross_val_predict(S.model(),W[mo][k],y,cv=StratifiedKFold(5,shuffle=True,random_state=0),method="decision_function",n_jobs=5); o=np.argsort(-s,kind="stable"); out["string_top_"+mo]={n:int(y[o[:n]].sum()) for n in (100,1000,10000)}
# S6b stratified
df=pd.read_csv("../survival/data/slides/s6_gene_r.csv"); src=open("../survival/slide_experiments.py").read(); exec(src[src.index("def stratified"):src.index("def main()")])
z,w=stratified(df.drop(columns="r").rename(columns={"r_within_subtype":"r"})); out["s6b"]=[z,w,float(norm.sf(z)),float(df[df.network==1].r_within_subtype.median())]
out["s6_top"]=df[df.network==1].sort_values("r",ascending=False).head(15)[["gene","r"]].round(3).values.tolist()
R=S.records(); out["year_articles"]=dict(sorted(Counter(x["year"] for x in R).items())); out["articles_with_pair"]=sum(bool(x["pairs"]) for x in R)
print(json.dumps(out,indent=0,default=str))
