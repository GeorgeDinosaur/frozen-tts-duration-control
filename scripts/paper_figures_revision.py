"""Vector figures for the three duration-control research questions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from scripts.paper_evidence import load

BLUE, TEAL, ORANGE, PURPLE = "#1E5382", "#14776C", "#A44A18", "#744990"
COLORS = [BLUE, TEAL, ORANGE, PURPLE]
LABELS = dict(s2m="S2M", rubberband="Rubber Band", atempo="atempo", post_atempo="Post + atempo")


def protocol(path):
    fig, ax = plt.subplots(figsize=(7.1, 2.05))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    columns = [
        ("RQ1 | Local exchange", "Pilot + development", "Fixed total at 0.80\nUniform, +δ, −δ\nSelect, then rerender"),
        ("RQ2 | Compression", "Development only", "Vary total frame budget\n1.00 to 0.40, two seeds\nTest phrase asymmetry"),
        ("RQ3 | Executors", "Held-out pairs", "Matched integer targets\nS2M, atempo, Rubber Band\nPost + atempo"),
    ]
    for i, (title, subtitle, body) in enumerate(columns):
        x = .015+i*.329
        ax.add_patch(FancyBboxPatch((x,.16),.31,.74,boxstyle="round,pad=.008",fc="#F3F6F9",ec="#C5D0DC"))
        ax.text(x+.018,.77,title,weight="bold",color=COLORS[i])
        ax.text(x+.018,.62,subtitle,color="#4B5157")
        ax.text(x+.018,.33,body,va="center",linespacing=1.35,fontsize=8.5)
    ax.text(.5,.02,"Shared controls: frozen model, versioned speaker reference, seeded inference, and fixed boundary pauses",
            ha="center", fontsize=9)
    fig.savefig(path,bbox_inches="tight")
    plt.close(fig)


def exchange(data, path):
    fig, (ax, bx) = plt.subplots(1,2,figsize=(7.1,2.35),layout="constrained")
    for i,d in enumerate(("4","8","16")):
        a=data["exchange"][d]
        ax.barh(i-.17,a["opposite"],.31,color=BLUE,label="Opposite exchanges" if not i else None)
        ax.barh(i+.17,a["exchange"],.31,color=ORANGE,label="Seeds at fixed allocation" if not i else None)
        total=0
        for name,col,label in (("agree",TEAL,"Same sign"),("reverse",PURPLE,"Opposite sign"),("has_zero","#C6CFD7","Zero in either group")):
            n=a["direction"].get(name,0)
            bx.barh(i,n,left=total,color=col,label=label if not i else None)
            if n: bx.text(total+n/2,i,str(n),ha="center",va="center",color="white" if col!="#C6CFD7" else "#223344")
            total+=n
    for a in (ax,bx):
        a.set(yticks=range(3),yticklabels=["4 frames (pilot)","8 frames (dev)","16 frames (dev)"])
        a.invert_yaxis()
        a.legend(loc="upper center",bbox_to_anchor=(.5,-.29),fontsize=8,frameon=False)
    ax.set_xlabel("Mean absolute utterance edit difference")
    bx.set(xlabel="Text–speaker pairs",xlim=(0,16),xticks=[0,4,8,12,16])
    fig.savefig(path)
    plt.close(fig)


def stress(data,path):
    fig, axes=plt.subplots(1,3,figsize=(7.05,2.45),layout="constrained")
    rows=list(data["stress"].values())
    ratios=[float(r) for r in data["stress"]]
    axes[0].plot(ratios,[100*r["cer"] for r in rows],"o-",color=BLUE,label="Both seeds")
    for s,col in zip(("3501","6501"), (TEAL,ORANGE)):
        axes[0].plot(ratios,[100*r["cer_by_seed"][s] for r in rows],":",color=col,label=s)
    axes[0].legend(frameon=False,fontsize=7)
    axes[0].set_ylabel("Normalized CER (%)")
    axes[1].plot(ratios,[r["mean_speaker_cosine"] for r in rows],"o-",color=TEAL)
    axes[1].set_ylabel("WeSpeaker cosine")
    axes[2].plot(ratios,[r["phrases"]["stable_asymmetry_pairs"] for r in rows],"o-",color=PURPLE)
    axes[2].axhline(8,color="#666666",ls="--",lw=.9,label="Stress gate count")
    axes[2].legend(frameon=False,fontsize=7)
    axes[2].set(ylabel="Stable asymmetry (pairs)",ylim=(0,9))
    for a in axes:
        a.axvspan(.39,.5,color="#F5E7D6",zorder=-1)
        a.set(xlabel="Duration ratio",xticks=ratios,xlim=(1.025,.375))
        a.tick_params(axis="x",labelsize=7.4)
    fig.savefig(path)
    plt.close(fig)


def executors(data,path):
    fig,axes=plt.subplots(1,3,figsize=(7.25,2.5),layout="constrained")
    ratios=[.6,.7,.8,.9]
    for j,(method,label) in enumerate(LABELS.items()):
        x=[data["cells"][str(r)][method] for r in ratios]
        axes[0].plot(ratios,[y["speaker_cosine"] for y in x],"o-",ms=3,color=COLORS[j],label=label)
        if method!="s2m":
            y=[100*v["normalized_paired"]["difference"] for v in x]
            lo,hi=zip(*[[100*z for z in v["normalized_paired"]["ci95"]] for v in x])
            axes[1].errorbar([r+(j-2)*.013 for r in ratios],y,
                              yerr=[[p-l for p,l in zip(y,lo)],[h-p for p,h in zip(y,hi)]],
                              fmt="o",ms=3,color=COLORS[j],capsize=2)
        for k, key in enumerate(("engine_seconds","pipeline_seconds")):
            axes[2].barh(k+(j-1.5)*.16,x[2][key],height=.145,color=COLORS[j])
    axes[0].legend(frameon=False,fontsize=7.2)
    axes[0].set(ylabel="WeSpeaker cosine")
    axes[1].axhline(0,color="#666666",ls="--",lw=.8)
    axes[1].set(ylabel="S2M − alternative CER (pp)")
    for a in axes[:2]:
        a.set(xlabel="Duration ratio",xticks=ratios)
    axes[2].set(xlabel="Wall time at 0.80 (s)",yticks=[0,1],yticklabels=["Input ready","From text"],xscale="log",xlim=(.023,7))
    axes[2].invert_yaxis()
    fig.savefig(path)
    plt.close(fig)


def render(evidence, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":9, "font.family":"DejaVu Sans", "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.grid":True, "grid.alpha":.17, "axes.axisbelow":True})
    protocol(out/"protocol.pdf")
    exchange(evidence,out/"exchange.pdf")
    stress(evidence,out/"stress.pdf")
    executors(evidence,out/"executors.pdf")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    render(load(a.evidence),a.out)
