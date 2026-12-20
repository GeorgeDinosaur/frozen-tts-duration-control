"""Recompute the manuscript's numeric evidence from the completed experiments."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

from src.metrics import paired


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_rows(directory, wrapper=None):
    rows = []
    for path in sorted(directory.glob("*.json")):
        body = load(path)
        rows.extend(body[wrapper] if wrapper else body)
    return rows


def metrics_pair(a, b, field, draws=3000, seed=991):
    left = {(r["text_id"], r["speaker_id"]): r for r in a if r["status"] == "ok"}
    right = {(r["text_id"], r["speaker_id"]): r for r in b if r["status"] == "ok"}
    obs = [(t, s, left[t,s][field] - right[t,s][field]) for t, s in sorted(left.keys() & right.keys())]
    ts = sorted({t for t,_,_ in obs})
    ss = sorted({s for _,s,_ in obs})
    rng = Random(seed)
    boot = []
    for _ in range(draws):
        tw = Counter(rng.choices(ts,k=len(ts)))
        sw = Counter(rng.choices(ss,k=len(ss)))
        weights = [(tw[t]*sw[s],d) for t,s,d in obs]
        n = sum(w for w,_ in weights)
        if n:
            boot.append(sum(w*d for w,d in weights)/n)
    boot.sort()
    mu = mean(d for _,_,d in obs)
    sd = stdev(d for _,_,d in obs)
    return dict(n=len(obs), difference=mu, ci95=[boot[int((len(boot)-1)*q)] for q in (.025,.975)],
                dz=mu/sd if sd else None,
                directions=dict(Counter("higher" if d>0 else "lower" if d<0 else "tie" for _,_,d in obs)))


def selected(pairs, delta):
    a,b = (3501,5501),(6501,6502)
    group = {}
    for r in pairs:
        if r["ratio"] == .8 and r["method"] == "s2m" and abs(r["delta"]) in (0, delta):
            group.setdefault((r["text_id"],r["speaker_id"]),{})[r["delta"],r["seed"]] = r
    rows, effects = [], []
    assert len(group) == 16
    for block in group.values():
        assert len(block) == 12 and all(r["status"] == "ok" for r in block.values())
        diff = sum(block[delta,k]["whole"]["errors"]-block[-delta,k]["whole"]["errors"] for k in a)
        pick = -delta if diff>0 else delta if diff<0 else 0
        ds = []
        for seed in b:
            for label,r in (("selected",block[pick,seed]),("uniform",block[0,seed])):
                rows.append(dict(r,method=label, stage="confirmation", errors=r["whole"]["errors"],units=r["whole"]["units"]))
            ds.append((block[pick,seed]["whole"]["errors"]-block[0,seed]["whole"]["errors"])/block[0,seed]["whole"]["units"])
        effects.append(mean(ds))
    stats = paired(rows,"selected","uniform")
    stats["dz"] = mean(effects)/stdev(effects) if stdev(effects) else None
    stats["direction_counts"] = dict(Counter("lower" if v<0 else "higher" if v>0 else "tie" for v in effects))
    return stats


def compact(row):
    keys = ("text_id", "speaker_id", "seed", "method", "delta", "ratio", "stage", "status", "normalized_units",
            "original_units", "speaker_cosine", "engine_seconds", "pipeline_seconds", "raw_duration_error_ms",
            "raw_samples", "samples", "target_samples", "engine_cuda_seconds", "pipeline_cuda_seconds",
            "t2s_calls", "s2m_calls", "waveform_calls")
    result = {k:row[k] for k in keys if k in row}
    if row["status"]=="ok":
        for scope in ("whole","raw_whole"):
            if scope in row:
                result[scope] = {k:row[scope][k] for k in ("errors","units","old_errors","old_units")}
        if "raw_whole" in row:
            result["text_changed"] = row["whole"]["hyp"] != row["raw_whole"]["hyp"]
            result["frame_correction"] = [{k:p[k] for k in ("trimmed","padded","altered_over_minus35db")}
                                          for p in row["frame_correction"]]
    return result


def extract(root):
    r = root/"remote"
    pilot = load(root/"diagnostic/night_pilot01-cer.json")
    gate = load(r/"night_run/state/pilot-gate.json")
    dev = load(root/"diagnostic/night_dev01-cer.json")
    follow = load(r/"dev_followup01/summary.json")
    stress = load(r/"h3_stress01/summary.json")
    old = pilot["normalized"]
    # Aggregate only, without transcriptions, private paths, audio or source IDs.
    amplitudes = {"4": dict(paired=old["paired"]["exchange_selected/exchange_zero"],
                            direction=dict(Counter("has_zero" if r["strict_direction_agrees"] is None else
                                                   "agree" if r["strict_direction_agrees"] else "reverse"
                                                   for r in old["directions"])),
                            exchange=old["noise"]["same_allocation_mean_abs"],
                            raw_delta=pilot["original"]["paired"]["exchange_selected/exchange_zero"],
                            opposite=old["noise"]["opposite_exchange_mean_abs"],
                            opposite_ties=old["noise"]["opposite_exchange_difference"]["0"])}
    for d,e in follow["h1"].items():
        a=e["normalized"]
        amplitudes[d] = dict(paired=a["selected_vs_uniform_confirmation"], direction=a["direction_counts"],
                             exchange=a["mean_absolute_seed_range"], opposite=a["mean_absolute_exchange"],
                             opposite_ties=a["per_seed_exchange_distribution"]["0"],
                             phrase_ties=e["local_phrase_response"]["normalized"]["per_seed_ties"],
                             raw_delta=e["original"]["selected_vs_uniform_confirmation"])
    stress_cells = {}
    for ratio,c in stress["cells"].items():
        stress_cells[ratio]={k:v for k,v in c.items() if k!="phrases"}
        stress_cells[ratio]["phrases"] = {k:v for k,v in c["phrases"].items() if k!="phrases"}
    return dict(
        h3=[compact(x) for x in group_rows(r/"h3_executor01/pairs")],
        followup=[compact(x) for x in group_rows(r/"dev_followup01/scored","records")],
        stress=stress_cells, amplitudes=amplitudes, verdict=gate["verdict"],
        pilot=dict(direction_comparable=gate["direction_comparable_pairs"],
                   direction_fraction=gate["selection_confirmation_direction_agreement"],
                   uniform_duplicate=pilot["retained_audio"]["pairwise_uniform_control_clips"]),
        dev=dict(original=dev["original"]["probes"], normalized=dev["normalized"]["probes"]),
    )


def analyze(data):
    a = data["amplitudes"]
    for delta in (8,16):
        x = selected(data["followup"],delta)
        e = a[str(delta)]["paired"]
        assert x["difference"]==e["difference"] and x["ci95"]==e["ci95"]
        a[str(delta)]["paired"] = x
    h3 = data["h3"]
    assert len(h3)==1904
    assert Counter(r["status"] for r in h3)=={"ok":1896,"failed":8}
    assert all(r["samples"]==r["target_samples"] for r in h3 if r["status"]=="ok")
    cells = {}
    for ratio in (.6,.7,.8,.9,1.):
        chosen = [r for r in h3 if r["ratio"]==ratio and r["seed"]==3501]
        cells[str(ratio)]={}
        baseline = [r for r in chosen if r["method"]=="s2m"]
        for method in sorted({r["method"] for r in chosen}):
            rows=[r for r in chosen if r["method"]==method]
            ok=[r for r in rows if r["status"]=="ok"]
            assert len(rows)==96
            x = dict(n=len(rows), failures=len(rows)-len(ok),
                     original=sum(r["whole"]["old_errors"] if r["status"]=="ok" else r["original_units"] for r in rows) /
                     sum(r["original_units"] for r in rows),
                     cer=sum(r["whole"]["errors"] if r["status"]=="ok" else r["normalized_units"] for r in rows) /
                     sum(r["normalized_units"] for r in rows),
                     raw_mae=mean(abs(r["raw_duration_error_ms"]) for r in ok),
                     raw_exact=sum(r["raw_samples"]==r["target_samples"] for r in ok),
                     altered=sum(r["text_changed"] for r in ok),
                     cer_changed=sum(r["whole"]["errors"]!=r["raw_whole"]["errors"] for r in ok))
            x["tails"] = dict(Counter(("above" if any(p["altered_over_minus35db"] for p in r["frame_correction"]) else "below"
                        if any(p["trimmed"] for p in r["frame_correction"]) else "no_trim",r["text_changed"]) for r in ok))
            x["tails"] = {f"{level}/{int(changed)}":v for (level,changed),v in x["tails"].items()}
            for f in ("speaker_cosine","engine_seconds","pipeline_seconds","engine_cuda_seconds",
                      "t2s_calls","s2m_calls","waveform_calls"):
                x[f] = mean(r[f] for r in ok)
            if method not in ("s2m","natural"):
                for field in ("speaker_cosine","engine_seconds","pipeline_seconds"):
                    x[field+"_paired"] = metrics_pair(baseline,rows,field)
                for name in ("errors","old_errors"):
                    q="normalized" if name=="errors" else "original"
                    evidence = [dict(r, errors=r["whole"][name] if r["status"]=="ok" else r[q+"_units"],
                                     units=r[q+"_units"]) for r in baseline+rows]
                    x[q+"_paired"] = paired(evidence,"s2m",method,3000,991)
                    x[q+"_paired_joint_success"] = paired(evidence,"s2m",method,3000,991,successful_only=True)
            cells[str(ratio)][method] = x
    replay=[r for r in h3 if r["ratio"]==.8 and r["method"] in ("s2m","rubberband") and r["seed"]==6501]
    assert len(replay)==32
    replay = paired([dict(r,errors=r["whole"]["errors"],units=r["normalized_units"]) for r in replay],
                    "s2m","rubberband",3000,991)
    return dict(cells=cells, exchange=a, stress=data["stress"], pilot=data["pilot"], dev=data["dev"],
                verdict=data["verdict"], replay=replay)


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--results",type=Path)
    g.add_argument("--numeric",type=Path)
    p.add_argument("--export-numeric",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=extract(a.results) if a.results else load(a.numeric)
    if a.export_numeric:
        for dataset in ("h3","followup"):
            rows=data[dataset]
            aliases={k:{v:f"{prefix}{i:03d}" for i,v in enumerate(sorted({r[k] for r in rows}),1)}
                     for k,prefix in (("text_id","T"),("speaker_id","S"))}
            for row in rows:
                for k,mapping in aliases.items():
                    row[k]=mapping[row[k]]
        write(a.export_numeric,data)
    write(a.out,analyze(data))
