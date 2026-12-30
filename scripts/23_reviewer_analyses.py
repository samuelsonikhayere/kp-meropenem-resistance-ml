"""23: analyses added in response to peer review.

A. included vs excluded records at the laboratory-method step, and breakpoint standards (Tables S13, S14)
B. leave-one-country-out validation and country counts (Table S15)
C. held-out performance within sequence types shared by regions (Table S16)
D. sensitivity, specificity and false-susceptible predictions per held-out region at threshold 0.5 (Table S17)
E. learning curve: size and resistant count of the remaining test sets (Table S18)
F. MLST-grouped validation when sequence type labels from the two BV-BRC scheme names are merged (Table S19)
G. the exact carbapenemase product labels and the GES family count (Table S20)

Tables S13 to S20 are written to results/.
Needs processed/01_merged.csv, processed/06_analysis_table.csv and results/oof_predictions.csv (from script 08).
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import importlib; S = importlib.import_module("00_setup")
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

log = S.get_logger("23_reviewer_analyses")
import traceback
def _crash(t, v, tb):
    log.error("CRASH:\n" + "".join(traceback.format_exception(t, v, tb)))
sys.excepthook = _crash
out = {}

def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def pct(x, n):
    return round(100 * x / n, 1) if n else np.nan

df = S.load_table(); feats = S.feature_columns(df)
X = df[feats].values.astype("float32"); y = df["label"].values.astype(int)
region = df["region"].values
oof = pd.read_csv(S.RESULTS / "oof_predictions.csv")
assert (oof.genome_id.astype(str).values == df.genome_id.astype(str).values).all()

# ---------------------------------------------------------------- A. included vs excluded
m = pd.read_csv(S.PROCESSED / "01_merged.csv", low_memory=False)
b = m[m.resistant_phenotype.isin(S.BINARY_PHENOTYPES)].copy()
meth = b.laboratory_typing_method.fillna("")
b["group"] = np.where(meth.isin(S.VERIFIED_METHOD_TIERS.keys()), "Retained", "Excluded")
b["region"] = b.isolation_country.map(S.REGION_MAP).fillna(S.NOT_RECORDED)
b["res"] = (b.resistant_phenotype == "Resistant")
b["yr"] = pd.to_numeric(b.collection_year, errors="coerce")
ann = df.copy(); ann["yr"] = pd.to_numeric(ann.collection_year, errors="coerce")
v0 = pd.read_csv(S.PROCESSED / "02_verified_cohort.csv", low_memory=False, usecols=["genome_id", "testing_standard"], dtype={"genome_id": str})
ann = ann.drop(columns=["testing_standard"], errors="ignore").merge(v0.drop_duplicates("genome_id"), on="genome_id", how="left")

def block(g, name):
    n = len(g); rows = [("Records (n)", n), ("Resistant n", int(g.res.sum())), ("Resistant %", pct(g.res.sum(), n))]
    for r in S.REGION_ORDER:
        k = int((g.region == r).sum()); rows.append((f"Region: {r} n (%)", f"{k} ({pct(k, n)}%)"))
    yy = g.yr.dropna()
    rows += [("Collection year recorded n (%)", f"{len(yy)} ({pct(len(yy), n)}%)"),
             ("Collection year median (IQR)", f"{yy.median():.0f} ({yy.quantile(.25):.0f} to {yy.quantile(.75):.0f})" if len(yy) else ""),
             ("Collected 2016 or later, % of dated", pct((yy >= 2016).sum(), len(yy)))]
    if "testing_standard" in g:
        ts = g.testing_standard.fillna("")
        rows += [("Breakpoint standard recorded n (%)", f"{int((ts != '').sum())} ({pct((ts != '').sum(), n)}%)"),
                 ("  CLSI n", int((ts == "CLSI").sum())), ("  EUCAST n", int((ts == "EUCAST").sum()))]
    return pd.DataFrame(rows, columns=["Measure", name]).set_index("Measure")

ex = block(b[b.group == "Excluded"], "Excluded at method step (records)")
rt = block(b[b.group == "Retained"], "Retained (records, before one-per-genome)")
an = block(ann.assign(res=ann.label == 1), "Annotated modelling cohort (isolates)")
T13 = pd.concat([ex, rt, an], axis=1).reset_index()
S.save_csv(T13, "tableS13_included_vs_excluded.csv"); log.info("\n" + T13.to_string())

# breakpoint standard and year in the retained records (one record per genome, as analysed)
v = pd.read_csv(S.PROCESSED / "02_verified_cohort.csv", low_memory=False)
v["standard"] = v.testing_standard.fillna("Not recorded")
v["std_year"] = pd.to_numeric(v.testing_standard_year, errors="coerce")
rows = []
for s, g in v.groupby("standard"):
    yrs = g.std_year.dropna().astype(int).value_counts().sort_index()
    rows.append({"Breakpoint standard": s, "Isolates (verified cohort, n = %d)" % len(v): len(g),
                 "% of verified cohort": pct(len(g), len(v)),
                 "Resistant %": pct((g.resistant_phenotype == "Resistant").sum(), len(g)),
                 "Standard year recorded n": int(g.std_year.notna().sum()),
                 "Standard years (n)": "; ".join(f"{k}: {c}" for k, c in yrs.items())})
T14 = pd.DataFrame(rows); S.save_csv(T14, "tableS14_breakpoint_standard.csv"); log.info("\n" + T14.to_string())

# ---------------------------------------------------------------- B. country level
ctry = df.isolation_country.fillna("Not recorded").values
cnt = df.assign(country=ctry).groupby(["country", "region"]).label.agg(n="count", resistant="sum").reset_index()
cnt["susceptible"] = cnt.n - cnt.resistant
rows = []
for _, r in cnt.sort_values("n", ascending=False).iterrows():
    row = {"Country": r.country, "Region": r.region, "n": int(r.n), "Resistant": int(r.resistant),
           "Susceptible": int(r.susceptible), "Resistant %": pct(r.resistant, r.n)}
    if r.n >= 20 and r.country != "Not recorded":
        if min(r.resistant, r.susceptible) >= 10:
            te = ctry == r.country; tr = ~te
            for mo in S.MODELS:
                p = S.make_model(mo).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                lo, hi = S.bootstrap_auc(y[te], p)
                row[f"{mo} AUROC"] = round(float(roc_auc_score(y[te], p)), 3)
                row[f"{mo} 95% CI"] = f"{lo:.3f} to {hi:.3f}"
        else:
            row["Note"] = "fewer than 10 isolates in one class, AUROC not estimated"
        rows.append(row)
T15 = pd.DataFrame(rows); S.save_csv(T15, "tableS15_leave_one_country_out.csv"); log.info("\n" + T15.to_string())

# ---------------------------------------------------------------- C. within sequence type
stn = df.mlst.fillna("").astype(str).str.extract(r"\.(\d+)$")[0].fillna("UNKNOWN").values
rows = []
def st_row(label, mk, scope):
    row = {"Sequence type": label, "Scope": scope, "n": int(mk.sum()), "Resistant": int(y[mk].sum()), "Susceptible": int((1 - y[mk]).sum())}
    if min(row["Resistant"], row["Susceptible"]) >= 10:
        for mo in S.MODELS:
            p = oof.loc[mk, f"{mo}__loro"].values
            lo, hi = S.bootstrap_auc(y[mk], p)
            row[f"{mo} AUROC"] = round(float(roc_auc_score(y[mk], p)), 3); row[f"{mo} 95% CI"] = f"{lo:.3f} to {hi:.3f}"
    else:
        row["Note"] = "fewer than 10 isolates in one class, AUROC not estimated"
    return row
common = pd.Series(stn).value_counts(); common = common[(common >= 50) & (common.index != "UNKNOWN")].index
for st in common:
    mk = stn == st
    regs = [r for r in S.REGION_ORDER if ((region == r) & mk).sum() >= 10]
    rows.append(st_row(f"ST{st}", mk, "All regions pooled (regions with 10 or more: " + ", ".join(regs) + ")"))
    for r in S.REGION_ORDER:
        mr = mk & (region == r)
        if mr.sum() >= 20:
            rows.append(st_row(f"ST{st}", mr, f"Held-out region {r}"))
T16 = pd.DataFrame(rows); S.save_csv(T16, "tableS16_within_sequence_type.csv"); log.info("\n" + T16.to_string())

# ---------------------------------------------------------------- D. threshold metrics per held-out region
THR = 0.5
rows = []
for mo in S.MODELS:
    for r in S.ordered_regions(region):
        mk = region == r; yy = y[mk]; p = oof.loc[mk, f"{mo}__loro"].values; n = int(mk.sum())
        pos, neg = int(yy.sum()), int((1 - yy).sum())
        if min(pos, neg) < 10:
            continue
        pr = (p >= THR).astype(int)
        tp = int(((pr == 1) & (yy == 1)).sum()); fn = int(((pr == 0) & (yy == 1)).sum())
        tn = int(((pr == 0) & (yy == 0)).sum()); fp = int(((pr == 1) & (yy == 0)).sum())
        se = wilson(tp, pos); sp = wilson(tn, neg); ppv = wilson(tp, tp + fp); npv = wilson(tn, tn + fn)
        cal = S.calibration_stats(yy, p); prev = yy.mean()
        nb = tp / n - fp / n * (THR / (1 - THR)); nb_all = prev - (1 - prev) * (THR / (1 - THR))
        rows.append({"Model": mo, "Held-out region": r, "n": n, "Resistant": pos, "Susceptible": neg,
                     "TP": tp, "FN (false susceptible)": fn, "TN": tn, "FP (false resistant)": fp,
                     "Sensitivity %": pct(tp, pos), "Sensitivity 95% CI": f"{100*se[0]:.1f} to {100*se[1]:.1f}",
                     "Specificity %": pct(tn, neg), "Specificity 95% CI": f"{100*sp[0]:.1f} to {100*sp[1]:.1f}",
                     "PPV %": pct(tp, tp + fp), "NPV %": pct(tn, tn + fn),
                     "Predicted susceptible that were resistant %": pct(fn, fn + tn),
                     "Mean predicted risk": round(float(p.mean()), 3), "Observed resistance": round(float(prev), 3),
                     "Calibration intercept": round(cal["intercept"], 2), "Calibration slope": round(cal["slope"], 2),
                     "Brier": round(cal["brier"], 3), "Net benefit at 0.5": round(nb, 3), "Net benefit treat all": round(nb_all, 3)})
T17 = pd.DataFrame(rows); S.save_csv(T17, "tableS17_regional_threshold_metrics.csv"); log.info("\n" + T17.to_string())

# ---------------------------------------------------------------- E. learning curve test sets (same draws as script 21)
rows = []; rng = np.random.default_rng(S.RANDOM_SEED)
for r in ["Europe", "Oceania"]:
    idx = np.where(region == r)[0]
    for k in [x for x in [0, 25, 50, 100, 150] if x < len(idx) - 20]:
        aucs, nte, rte = [], [], []
        for rep in range(20 if k else 1):
            pick = rng.choice(idx, k, replace=False) if k else np.array([], int)
            te = np.setdiff1d(idx, pick); tr = np.concatenate([np.where(region != r)[0], pick])
            if len(set(y[te])) < 2:
                continue
            p = S.make_model("logistic_regression").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p)); nte.append(len(te)); rte.append(int(y[te].sum()))
        rows.append({"Region": r, "Local isolates added": k, "Repeats": len(aucs), "Test isolates n": nte[0],
                     "Resistant in test set, mean": round(float(np.mean(rte)), 1), "Resistant in test set, range": f"{min(rte)} to {max(rte)}",
                     "AUROC mean": round(float(np.mean(aucs)), 3), "AUROC SD": round(float(np.std(aucs)), 3) if len(aucs) > 1 else None,
                     "AUROC range": f"{min(aucs):.3f} to {max(aucs):.3f}"})
T18 = pd.DataFrame(rows); S.save_csv(T18, "tableS18_learning_curve_test_sets.csv"); log.info("\n" + T18.to_string())

# ---------------------------------------------------------------- F. MLST label sensitivity
orig = df.mlst.fillna("UNKNOWN").astype(str).values
merged = np.where(stn == "UNKNOWN", "UNKNOWN", stn)
rows = []
for name, g in [("Labels as recorded (scheme name kept)", orig), ("Sequence type number only (scheme name ignored)", merged)]:
    spl = list(GroupKFold(5).split(X, y, groups=g))
    for mo in S.MODELS:
        p = np.full(len(y), np.nan); fa = []
        for tr, te in spl:
            p[te] = S.make_model(mo).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            if len(set(y[te])) == 2:
                fa.append(roc_auc_score(y[te], p[te]))
        rows.append({"Grouping": name, "Groups": int(len(set(g))), "Model": mo,
                     "AUROC (mean of folds)": round(float(np.mean(fa)), 3), "Fold SD": round(float(np.std(fa, ddof=1)), 3),
                     "AUROC (pooled)": round(float(roc_auc_score(y, p)), 3)})
T19 = pd.DataFrame(rows); S.save_csv(T19, "tableS19_mlst_label_sensitivity.csv"); log.info("\n" + T19.to_string())
# ---------------------------------------------------------------- G. carbapenemase product labels
cc = S.carbapenemase_columns(feats)
ges = [c for c in feats if "GES" in c]
rows = [{"Product label (BV-BRC)": c, "Genomes (n)": int(df[c].sum()), "% of annotated cohort": pct(df[c].sum(), len(df)), "Counted as carbapenemase": "yes"} for c in cc]
rows = sorted(rows, key=lambda r: -r["Genomes (n)"])
for c in ges:
    rows.append({"Product label (BV-BRC)": c, "Genomes (n)": int(df[c].sum()), "% of annotated cohort": pct(df[c].sum(), len(df)), "Counted as carbapenemase": "no (variant not given in the label)"})
T20 = pd.DataFrame(rows); S.save_csv(T20, "tableS20_carbapenemase_product_labels.csv"); log.info("\n" + T20.to_string())
pre = df.mlst.fillna("").astype(str).str.replace(r"\.\d+$", "", regex=True).value_counts()
out["mlst_scheme_names"] = {k: int(v) for k, v in pre.items()}
S.write_result("23_reviewer_analyses", out)
log.info("done")
