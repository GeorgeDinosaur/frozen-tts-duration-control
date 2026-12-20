"""Generate the held-out primary-seed table used by the revised manuscript."""
import argparse
from pathlib import Path

from scripts.paper_evidence import load
from scripts.paper_figures_revision import LABELS


def render(summary):
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Ratio & Executor & CER (\%) & Norm. CER (\%) & Cosine & Raw MAE (ms) & Marginal (s) & From text (s) & Failed \\",
        r"\midrule",
    ]
    for ratio, cells in summary["cells"].items():
        for name in (*LABELS, "natural"):
            if name not in cells:
                continue
            cell = cells[name]
            row = (
                f"{float(ratio):.2f}", LABELS.get(name, "Natural"), f"{100*cell['original']:.2f}",
                f"{100*cell['cer']:.2f}", f"{cell['speaker_cosine']:.3f}", f"{cell['raw_mae']:.2f}",
                f"{cell['engine_seconds']:.3f}", f"{cell['pipeline_seconds']:.3f}",
                f"{cell['failures']}/{cell['n']}",
            )
            lines.append(" & ".join(row) + r" \\")
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\caption{Primary-seed held-out matrix. CER includes full-deletion penalties. Timing and cosine are computed on successful outputs. The natural anchor is synthesis at its captured frame lengths.}\label{tab:executors}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(render(load(a.summary)))
