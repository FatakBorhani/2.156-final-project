import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="/Users/leifakerley/Documents/Repo/2.156-final-project/"
OUT=R+"reports/final/figures/"
ink,muted,grid="#0b0b0b","#52514e","#e4e3df"
plt.rcParams.update({"font.family":"Arial","font.size":9,"axes.edgecolor":muted,"xtick.color":muted,"ytick.color":muted,
 "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":ink})

# final hypervolume comparison
rows=[("Leaderboard","Proxima's ALM-NGOpt entry",129.8,"#d95926"),
      ("Leaderboard","All public designs (3 field periods, 4×4)",205.5,"#a9a8a3"),
      ("Leaderboard","Full leaderboard front (all resolutions)",285.3,"#6f6e69"),
      ("Track A: dataset only","Test 10: first 50 feasible",76.5,"#86b6ef"),
      ("Track A: dataset only","Test 22: 1,018 feasible (submitted)",160.1,"#2a78d6"),
      ("Track B: from public designs","Public 4×4 + Track B's 3,864 new",208.9,"#6250d6")]
fig,ax=plt.subplots(figsize=(3.5,2.6))
y=0; yt=[]; yl=[]; last=None
for g,l,v,c in rows:
    if g!=last:
        y-=0.4; yt.append(y); yl.append("$\\bf{"+g.replace(" ","\\ ").replace(":",":")+"}$"); y-=0.9; last=g
    ax.barh(y,v,height=0.7,color=c); ax.text(v+3,y,f"{v:.1f}",va="center",fontsize=7.5,color=ink)
    yt.append(y); yl.append(l); y-=1
ax.set_yticks(yt,yl,fontsize=7.5); ax.tick_params(axis="y",length=0)
ax.axvline(129.8,color="#d95926",lw=0.8,ls=":")
ax.set_xlim(0,330); ax.set_xticks([0,100,200,300]); ax.set_xlabel("hypervolume (higher is better)")
ax.grid(axis="x",color=grid,lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT+"hv_final.png",dpi=300); plt.close(fig)

# coil field error vs aspect ratio (viability stage 4)
v=json.load(open(R+"results/feasibility_tests/viability.json"))
pts=[]
for r in v:
    c=[x for x in r["coils"].values() if x["valid"]]
    if c:
        b=min(c,key=lambda x:x["bn_mean"]); pts.append((r["aspect_ratio"],r["L_gradB"],1e3*b["bn_mean"],b["ncoils"]))
pts=np.array(pts)
fig,ax=plt.subplots(figsize=(3.5,2.4))
sc=ax.scatter(pts[:,0],pts[:,2],c=pts[:,1],cmap="Blues",vmin=2,vmax=20,s=28,edgecolors="#184f95",linewidths=0.6)
for n in (4,5,6,7):
    s=pts[pts[:,3]==n]; ax.text(s[:,0].mean(),s[:,2].max()+0.12,f"{n} coils",ha="center",fontsize=7,color=muted)
ax.axhline(3,color=muted,lw=0.8,ls="--"); ax.text(19.9,3.03,r"$3\times10^{-3}$",ha="right",va="bottom",fontsize=7,color=muted)
ax.set_ylim(0,3.4); ax.set_xlabel("aspect ratio"); ax.set_ylabel(r"coil field error ($\times10^{-3}$)")
cb=fig.colorbar(sc,ax=ax,pad=0.02); cb.set_label(r"$L_{\nabla B}$",fontsize=8); cb.ax.tick_params(labelsize=7)
ax.grid(color=grid,lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT+"coils_vs_ar.png",dpi=300); plt.close(fig)
print(len(pts))

# poster: generators, screen's prediction vs real feasible rate (values from Track B's generator study)
g=[("Blending (no model)",0.25,44),("PCA + Gaussian mixture",0.34,47),("VAE",0.55,15),("Conditional VAE",0.28,0),
   ("Diffusion from noise",0.76,2),("Diffusion edit (SDEdit)",0.43,0),("Conditional diffusion",0.47,0)]
fig,ax=plt.subplots(figsize=(6,3.6))
y=np.arange(len(g))[::-1]
ax.barh(y+0.19,[100*p for _,p,_ in g],height=0.36,color="#86b6ef",label="screen's prediction (offline)")
ax.barh(y-0.19,[r for *_,r in g],height=0.36,color="#184f95",label="real feasible rate (unscreened simulations)")
for yi,(_,p,r) in zip(y,g):
    ax.text(100*p+1.2,yi+0.19,f"{100*p:.0f}%",va="center",fontsize=8,color=muted)
    ax.text(r+1.2,yi-0.19,f"{r}%",va="center",fontsize=8,color=ink,fontweight="bold")
ax.set_yticks(y,[n for n,*_ in g],fontsize=9); ax.tick_params(axis="y",length=0)
ax.set_xlim(0,85); ax.set_xlabel("share of generated designs, %")
ax.legend(frameon=False,fontsize=8,loc="lower center",bbox_to_anchor=(0.4,1.0),ncol=2)
ax.grid(axis="x",color=grid,lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT+"generators_poster.png",dpi=300); plt.close(fig)
