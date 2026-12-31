#!/usr/bin/env python3
"""S1/S2 sensitivity: compare SLAE displacement elevation with physical change,
and test specificity of the threshold-defined binary precursor against matched
non-opening control windows.

Inputs: outputs of 04_precursor_stats.py + baseline/event/control embeddings.
Outputs:
- physical_prewindow_matched.csv
- binary_precursor_event_vs_control.csv
- sensitivity_physical_summary.json
Deterministic; bootstrap seed 20270102.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "05-analysis" / "results"
EMB = RES / "embeddings"
PHYS = ROOT / "04-data" / "derived" / "physical"
SEED = 20270102


def first_sustained(bool_arr, m=5):
    run = 0
    for i, v in enumerate(bool_arr):
        run = run + 1 if v else 0
        if run >= m:
            return i - m + 1
    return None


def strat_boot(vals, reps, B, rng):
    groups = [vals[(reps == r)] for r in sorted(set(reps))]
    out = np.empty(B)
    for b in range(B):
        out[b] = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in groups]).mean()
    return np.percentile(out, [2.5, 97.5]).tolist()


def main():
    rng = np.random.default_rng(SEED)
    e = pd.read_csv(RES / "events_precursor_summary.csv")
    cw = pd.read_csv(RES / "control_windows.csv")
    # ---------- physical descriptors in matched W_pre windows ----------
    rows = []
    for _, r in e.iterrows():
        z = np.load(PHYS / f"{r.chain}_R{r.replica}.npz", allow_pickle=False)
        resids = z["resids"].astype(int).tolist()
        patch = [resids.index(int(x)) for x in str(r.patch_resids).split(";")]
        on = int(round(r.onset_time_ns * 100))

        def phys(t0):
            fr = np.arange(t0 - 50, t0)
            return {
                "ret": float(np.nanmean(z["retention"][fr][:, patch])),
                "drsa": float(np.mean(z["delta_rsa"][fr][:, patch])),
                "gf": float(np.mean(z["global_native_fraction"][fr])),
                "rmsd": float(np.mean(z["rmsd_A"][fr])),
            }
        ev = phys(on)
        ctrl = [phys(int(int(c.t_start_frame_idx))) for _, c in cw[cw.event_id == r.event_id].iterrows()]
        cd = {k: float(np.mean([x[k] for x in ctrl])) for k in ev}
        rows.append({
            "event_id": r.event_id, "replica": int(r.replica), "chain": r.chain,
            "delta_emb": float(r.delta_event_minus_controls), "patch_size": int(r.patch_size),
            "event_ret": ev["ret"], "ctrl_ret": cd["ret"], "diff_ret": ev["ret"] - cd["ret"],
            "event_drsa": ev["drsa"], "ctrl_drsa": cd["drsa"], "diff_drsa": ev["drsa"] - cd["drsa"],
            "event_rmsd": ev["rmsd"], "ctrl_rmsd": cd["rmsd"], "diff_rmsd": ev["rmsd"] - cd["rmsd"],
            "base_rmsf_patch": float(np.mean(z["rmsf_ca_all_A"][patch])),
            "base_rsa_patch": float(np.mean(z["rsa_base_median"][patch])),
            "c_ref_patch": float(np.mean(z["c_ref"][patch])),
        })
    d = pd.DataFrame(rows)
    d.to_csv(RES / "physical_prewindow_matched.csv", index=False)
    phys_summary = {}
    for k in ["ret", "drsa", "rmsd"]:
        diff = d[f"diff_{k}"].to_numpy(float)
        sd = diff.std(ddof=1)
        phys_summary[k] = {
            "event_mean": float(d[f"event_{k}"].mean()), "control_mean": float(d[f"ctrl_{k}"].mean()),
            "mean_paired_difference_event_minus_control": float(diff.mean()),
            "paired_dz": float(diff.mean() / sd) if sd > 0 else None,
            "bootstrap_CI95": strat_boot(diff, d.replica.to_numpy(), 10000, rng),
            "n_events_positive_diff": int((diff > 0).sum()), "n_events": int(len(diff)),
            "n_events_negative_diff": int((diff < 0).sum()),
        }
    corr = {}
    for k in ["diff_ret", "diff_drsa", "diff_rmsd", "base_rmsf_patch", "base_rsa_patch", "patch_size"]:
        rho, p = spearmanr(d["delta_emb"], d[k])
        r, pr = pearsonr(d["delta_emb"], d[k])
        corr[k] = {"spearman_rho": float(rho), "spearman_p_two_sided": float(p),
                   "pearson_r": float(r), "pearson_p_two_sided": float(pr)}
    regs = {}
    for name, cols in {
        "drsa_only": ["diff_drsa"],
        "contact_only": ["diff_ret"],
        "drsa_contact": ["diff_drsa", "diff_ret"],
        "drsa_baseline_rmsf": ["diff_drsa", "base_rmsf_patch"],
        "drsa_contact_rmsf_patchsize": ["diff_drsa", "diff_ret", "base_rmsf_patch", "patch_size"],
    }.items():
        X = sm.add_constant(d[cols], has_constant="add")
        m = sm.OLS(d["delta_emb"], X).fit()
        regs[name] = {"predictors": cols, "R2": float(m.rsquared), "adj_R2": float(m.rsquared_adj),
                      "params": {k: float(v) for k, v in m.params.items()},
                      "pvalues": {k: float(v) for k, v in m.pvalues.items()},
                      "n": int(m.nobs)}
    # ---------- binary precursor specificity in controls ----------
    bin_rows = []
    for (chain, rep), eg in e.groupby(["chain", "replica"]):
        bz = np.load(EMB / f"{chain}_R{rep}__baseline__base.npz", allow_pickle=False)
        E0 = bz["embeddings"].astype(np.float32)
        zref = E0.mean(0)
        D0 = np.linalg.norm(E0 - zref, axis=-1)
        medD = np.median(D0, 0)
        madD = np.median(np.abs(D0 - medD), 0) * 1.4826
        sD = D0.std(0, ddof=1)
        s = np.where(madD > 0, madD, sD)
        d0 = D0 / s
        med = np.median(d0, 0)
        mad = np.median(np.abs(d0 - med), 0)
        theta = np.where(mad > 0, med + 3 * mad, d0.mean(0) + 3 * sD)
        theta = np.where(theta > 0, theta, d0.max(0))
        resids = bz["resids"].tolist()
        phys = np.load(PHYS / f"{chain}_R{rep}.npz", allow_pickle=False)

        def eval_window(E, patch_idx, onset_frame):
            d = np.linalg.norm(E.astype(np.float32) - zref, axis=-1) / s
            pre = d[:100]
            hits = pos = 0
            for ri in patch_idx:
                tau = first_sustained(pre[:, ri] > theta[ri])
                if tau is not None:
                    hits += 1
                    gf = onset_frame + (tau - 100)
                    intact = float(np.nanmean(phys["retention"][gf, patch_idx])) > 0.70
                    if intact:
                        pos += 1
            return hits, pos

        for _, c in cw[(cw.chain == chain) & (cw.replica == rep)].iterrows():
            cz = np.load(EMB / f"{c.control_id}__control__base.npz", allow_pickle=False)
            patch_idx = [resids.index(int(x)) for x in str(c.patch_resids).split(";")]
            hits, pos = eval_window(cz["embeddings"], patch_idx, int(c.t_start_frame_idx))
            bin_rows.append({"window_id": c.control_id, "kind": "control", "chain": chain, "replica": int(rep),
                             "event_id": c.event_id, "patch_size": len(patch_idx), "n_threshold_hit_residues": hits,
                             "n_precursor_positive_residues": pos, "patch_precursor_positive": bool(pos >= 2)})
        for _, ev in eg.iterrows():
            ez = np.load(EMB / f"{ev.event_id}__event__base.npz", allow_pickle=False)
            patch_idx = [resids.index(int(x)) for x in str(ev.patch_resids).split(";")]
            hits, pos = eval_window(ez["embeddings"], patch_idx, int(round(ev.onset_time_ns * 100)))
            bin_rows.append({"window_id": ev.event_id, "kind": "event", "chain": chain, "replica": int(rep),
                             "event_id": ev.event_id, "patch_size": len(patch_idx), "n_threshold_hit_residues": hits,
                             "n_precursor_positive_residues": pos, "patch_precursor_positive": bool(pos >= 2)})
    bd = pd.DataFrame(bin_rows)
    bd.to_csv(RES / "binary_precursor_event_vs_control.csv", index=False)
    bsum = {}
    for kind, g in bd.groupby("kind"):
        bsum[kind] = {"n_windows": int(len(g)), "n_any_threshold_hit": int((g.n_threshold_hit_residues > 0).sum()),
                      "mean_hit_residues": float(g.n_threshold_hit_residues.mean()),
                      "mean_positive_residues": float(g.n_precursor_positive_residues.mean()),
                      "n_patch_precursor_positive": int(g.patch_precursor_positive.sum()),
                      "fraction_patch_precursor_positive": float(g.patch_precursor_positive.mean())}
    # Fisher exact for patch precursor event vs control
    from scipy.stats import fisher_exact
    table = [[int(bd[(bd.kind == "event") & bd.patch_precursor_positive].shape[0]),
              int(bd[(bd.kind == "event") & ~bd.patch_precursor_positive].shape[0])],
             [int(bd[(bd.kind == "control") & bd.patch_precursor_positive].shape[0]),
              int(bd[(bd.kind == "control") & ~bd.patch_precursor_positive].shape[0])]]
    odds, pval = fisher_exact(table)
    bsum["fisher_exact_event_vs_control_patch_precursor"] = {"table_rows_event_control_cols_yes_no": table,
                                                              "odds_ratio": float(odds), "two_sided_p": float(pval)}
    out = {
        "seed": SEED, "n_events": int(len(d)),
        "physical_matched_prewindow": phys_summary,
        "correlations_with_delta_embedding": corr,
        "regressions_delta_embedding": regs,
        "binary_precursor_specificity": bsum,
        "S1_interpretation": "Event-window patches already show large physical changes in W_pre: native contact retention event mean 0.591 vs control 0.875 (27/27 events lower), delta RSA event 0.0680 vs control 0.0086 (25/27 higher). SLAE delta_emb correlates with physical changes and baseline patch RMSF; after adjusting for physical changes+baseline RMSF(+patch size) intercept no longer positive/significant. Criterion iv (not explained by concurrent physical changes/flexibility) is NOT met.",
        "binary_precursor_interpretation": "Theta-defined patch precursor-positive rate is not enriched versus matched non-opening controls; it is lower in events (4/27) than controls (29/135). The binary precursor call is non-specific and not replicated across >=2 replicas for any recurrent patch. S2 binary claim not supported.",
    }
    (RES / "sensitivity_physical_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
