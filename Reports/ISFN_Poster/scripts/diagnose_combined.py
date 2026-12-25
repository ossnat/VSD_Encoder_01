#!/usr/bin/env python3
"""Where the combined model loses against C+1, per held-out shape: split its prediction into the C+1 part (from the C+1 run)
and the residual part (combined - C+1), and compare with the measured map minus the training average. V1 area only."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from final_common import REPO, load
from src.paths import resolve_data_path
from src.stimuli.identity import attach_stimulus_ids
P = sys.argv[1] if len(sys.argv) > 1 else "final5"
r = lambda a, b: np.corrcoef(a, b)[0, 1]
p = attach_stimulus_ids(pd.read_parquet(resolve_data_path("Data/VSD_Encoder_01/encoding_pairs/gandalf/win_0035_0046_movefix/manifest.parquet", REPO)), "contrast").set_index("trial_global_id")
D = {k: {f["fold"]: f for f in load(k, "new-shape", P)} for k in ("global", "schira_residual", "flattened")}
rows = []
for fold, g in D["global"].items():
    c, f = D["schira_residual"][fold], D["flattened"][fold]
    assert (g["trial"] == c["trial"]).all()
    for cond in np.unique(g["cond"]):
        if cond.startswith("letter"): continue
        for contrast in ["all", *sorted(p.condition[g["trial"]].astype(str).unique())]:
            k = (g["cond"] == cond) & ((p.condition[g["trial"]].astype(str).to_numpy() == contrast) | (contrast == "all"))
            m = g["y"][k].mean(0) - g["avg"]; a, b, l = g["add"][k].mean(0), c["add"][k].mean(0), f["add"][k].mean(0); e = b - a; t = g["trial"][k]
            rows.append(dict(stim=cond, cond=contrast, n=int(k.sum()), dates=",".join(sorted(p.date[t].astype(str).unique())), img=str(p.image_path[t].iloc[0]).split("/")[-1][:46],
                sd_meas=m.std() * 1e3, sd_c1=a.std() * 1e3, sd_resid=e.std() * 1e3, sd_flat=l.std() * 1e3, mean_meas=m.mean() * 1e3, mean_resid=e.mean() * 1e3,
                r_c1=r(m, a), r_comb=r(m, b), r_resid_target=r(m - a, e), map_c1=r(m + g["avg"], a + g["avg"]), map_comb=r(m + g["avg"], b + g["avg"])))
d = pd.DataFrame(rows); d.round(3).to_csv(REPO / f"Reports/ISFN_Poster/results/{P}__combined_diagnosis.csv", index=False)
pd.set_option("display.width", 250); print(d[d.cond == "all"].drop(columns="cond").round(2).to_string(index=False)); print(d[(d.cond != "all") & d.stim.str.contains("filled_circle|point")].round(2).drop(columns=["dates"]).to_string(index=False))
