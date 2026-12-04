# Add the time-box record and every comparison fit to runs/subword/report.json
import json
import os

R = "/workspace/pygarble/training/runs/subword"
rep = json.load(open(f"{R}/report.json"))
fits = []
for sub in ("", "ablation", "more"):
    d = os.path.join(R, sub, "fits")
    if not os.path.isdir(d):
        continue
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            r = json.load(open(os.path.join(d, f)))
            r["run"] = "runs/subword/" + sub if sub else "runs/subword"
            if not any(
                x["variant"] == r["variant"] and x["run"] == r["run"]
                for x in fits
            ):
                fits.append(r)
p1 = {}
for sub in ("", "more"):
    p = os.path.join(R, sub, "pass1", "pass1.json")
    if os.path.exists(p):
        m = json.load(open(p))
        p1[sub or "shipped"] = {
            "seconds": m["seconds"],
            "clean_rows": sum(m["clean_rows_by_lang"].values()),
            "rows_with_positives": {
                g: s["rows"] for g, s in m["stats"].items()
            },
            "benchmark_redrawn": m["bench"],
        }
prune = {}
for sub in ("", "more"):
    p = os.path.join(R, sub, "bigfit.json")
    if os.path.exists(p):
        prune.update(json.load(open(p)).get("prune", {}))
tf = f"{R}/transformer_heldout.json"
done = {f["variant"] for f in fits}
planned = [
    "xlmr_all20",
    "xlmr_all18",
    "xlmr_pieces_shape",
    "xlmr_pieces",
    "mmbert_all20",
    "mmbert_all18",
    "mmbert_pieces_shape",
    "mmbert_pieces",
    "xlmr_100k_all18",
    "xlmr_50k_all18",
    "xlmr_50k_all20",
    "xlmr_25k_all18",
    "xlmr_50k_pieces",
    "xlmr_50k_pieces_shape",
    "sgd comparison (SGDClassifier partial_fit)",
]
rep["time_box"] = {
    "note": (
        "Box time box (lead, 2026-12-04): shipped candidate first on "
        "a uniform 7.5 percent of every corpus shard and of the store "
        "(held-out sources held out); comparisons after it on the "
        "same rows. Each LogisticRegression fit used the uniform "
        "sample of pass 1 (rows below); NB ratios from exact counts "
        "over all pass-1 rows. Shipped: runs/subword (xlmr_50k_all18, "
        "7.5 percent share). runs/subword/more is a comparison pass "
        "on a 3 percent share (its own auto-picked files there are "
        "not shipped); compare variants inside one run only."
    ),
    "pass1": p1,
    "fits": fits,
    "skipped_for_time": [v for v in planned if v not in done],
    "prune": prune,
    "transformer_heldout": json.load(open(tf)) if os.path.exists(tf) else None,
}
json.dump(rep, open(f"{R}/report.json", "w"), indent=1, ensure_ascii=False)
print(
    json.dumps(
        {
            k: v
            for k, v in rep["time_box"].items()
            if k not in ("fits", "prune")
        },
        indent=0,
    )[:3000]
)
for f in fits:
    print(
        f["variant"],
        f["rows"],
        round(f["f1"], 4),
        round(f["fpr"], 4),
        f.get("standalone_fpr"),
    )
