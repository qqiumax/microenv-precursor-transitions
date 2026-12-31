#!/usr/bin/env python3
"""Primary event-centered precursor statistics (G2-locked methods v1.1).

Reads baseline/event/control SLAE embeddings produced by 03_extract_slae.py,
physical npz from 01_extract_physical.py, events.csv and control_windows.csv.

Primary endpoint P1:
- baseline reference z_ref = mean baseline embeddings [1,10) ns (90 frames)
- raw displacement D_i(t)=||z_i(t)-z_ref_i||_2
- baseline robust scale s_i=1.4826*MAD(D_i baseline); fallback SD if zero
- baseline-normalized displacement d_i(t)=D_i(t)/s_i
- W_pre=[t_open-0.5ns,t_open); event-level value = mean d over W_pre and patch residues
- 5 matched control windows per event -> paired difference Delta_e = event - mean(controls)
- paired d_z=mean(Delta)/SD(Delta); stratified bootstrap 95% CI; stratified label permutation p

Precursor-positive residue (secondary S1/S2):
- theta_i = median_baseline(d_i) + 3*MAD_baseline(d_i) (raw MAD; fallback mean+3SD if MAD=0)
- first run of >=5 consecutive samples above theta in [t_open-1.0ns,t_open)
- tau_i = first sample of run; must have tau_i<t_open and patch-mean native-contact retention>0.70 at tau

Writes results tables under 05-analysis/results/.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "05-analysis" / "results"
EMB = RES / "embeddings"
PHYS = ROOT / "04-data" / "derived" / "physical"
SEED = 20270102
B_PERM = 10000
B_BOOT = 10000


def norm_disp(E: np.ndarray, zref: np.ndarray, s: np.ndarray) -> np.ndarray:
    # E [..., nres, 128]
    D = np.linalg.norm(E.astype(np.float32) - zref.astype(np.float32), axis=-1)
    return D / s.astype(np.float32)


def first_sustained(bool_arr: np.ndarray, m: int) -> int | None:
    run = 0
    for i, v in enumerate(bool_arr):
        if v:
            run += 1
            if run >= m:
                return i - m + 1
        else:
            run = 0
    return None


def main() -> int:
    ev = pd.read_csv(RES / "events.csv")
    ev = ev[~ev.global_confounded_within_0p5ns.astype(bool)].copy()
    cw = pd.read_csv(RES / "control_windows.csv")
    rng = np.random.default_rng(SEED)
    event_summaries = []
    pair_rows = []
    residue_rows = []
    for (chain, rep), grp in ev.groupby(["chain", "replica"]):
        base_f = EMB / f"{chain}_R{rep}__baseline__base.npz"
        if not base_f.exists():
            raise FileNotFoundError(base_f)
        bz = np.load(base_f, allow_pickle=False)
        E0 = bz["embeddings"].astype(np.float32)
        zref = E0.mean(axis=0)
        D0 = np.linalg.norm(E0 - zref[None, :, :], axis=-1)
        medD = np.median(D0, axis=0)
        madD = np.median(np.abs(D0 - medD[None, :]), axis=0) * 1.4826
        sdD = D0.std(axis=0, ddof=1)
        s = np.where(madD > 0, madD, sdD).astype(np.float32)
        s = np.where(s > 0, s, 1.0)
        d0 = D0 / s[None, :]
        med_d = np.median(d0, axis=0)
        mad_d = np.median(np.abs(d0 - med_d[None, :]), axis=0)
        mean_d = d0.mean(axis=0); sd_d = d0.std(axis=0, ddof=1)
        theta = np.where(mad_d > 0, med_d + 3.0 * mad_d, mean_d + 3.0 * sd_d)
        theta = np.where(theta > 0, theta, d0.max(axis=0)).astype(np.float32)
        phys = np.load(PHYS / f"{chain}_R{rep}.npz", allow_pickle=False)
        resids = bz["resids"].astype(int).tolist()
        resnames = bz["resnames"].tolist()
        times_all = phys["times_ps"].astype(np.float64)
        onset_offsets = np.arange(-100, 51)  # event window offsets relative to onset frame
        pre_offsets = np.arange(-50, 0)      # W_pre: -0.5 ns .. -10 ps
        for _, e in grp.iterrows():
            eid = str(e.event_id)
            evf = EMB / f"{eid}__event__base.npz"
            if not evf.exists():
                raise FileNotFoundError(evf)
            ez = np.load(evf, allow_pickle=False)
            Eev = ez["embeddings"].astype(np.float32)
            frames_ev = ez["frame_indices"].astype(int)
            onset_frame = int(e.onset_frame_idx)
            assert list(frames_ev) == list(range(onset_frame - 100, onset_frame + 51)), (eid, frames_ev[:3], onset_frame)
            d_ev = norm_disp(Eev, zref, s)
            patch_resids = [int(x) for x in str(e.patch_resids).split(";") if str(x).strip()]
            patch_idx = np.array([resids.index(r) for r in patch_resids], dtype=int)
            pre_pos = np.array([int(np.where(onset_offsets == o)[0][0]) for o in pre_offsets])
            ev_pre_val = float(d_ev[pre_pos][:, patch_idx].mean())
            # theta-based precursor per residue in patch
            pre_pos_full = np.arange(0, 100)  # offsets -100..-1
            patch_precursor = 0
            n_left_censored = 0
            tau_list = []
            for ri in patch_idx:
                seq = d_ev[pre_pos_full, ri]
                tau_pos = first_sustained(seq > theta[ri], 5)
                threshold_hit = tau_pos is not None
                left_censored = bool(threshold_hit and tau_pos == 0)
                if left_censored:
                    n_left_censored += 1
                tau_offset = int(onset_offsets[tau_pos]) if threshold_hit else np.nan
                tau_frame_global = onset_frame + tau_offset if threshold_hit else None
                if threshold_hit:
                    ret_at_tau = float(np.nanmean(phys["retention"][tau_frame_global, patch_idx]))
                    intact = bool(ret_at_tau > 0.70)
                    tau_ns = float(times_all[tau_frame_global] / 1000.0)
                    lead_ns = float((e.onset_time_ps - times_all[tau_frame_global]) / 1000.0)
                else:
                    ret_at_tau = np.nan; intact = False; tau_ns = np.nan; lead_ns = np.nan
                positive = bool(threshold_hit and intact)
                if positive:
                    patch_precursor += 1
                    tau_list.append(tau_ns)
                residue_rows.append({
                    "event_id": eid, "chain": chain, "replica": int(rep), "resid": int(resids[ri]),
                    "resname": resnames[ri], "in_patch": True, "theta": float(theta[ri]),
                    "median_baseline_d": float(med_d[ri]), "mad_baseline_d": float(mad_d[ri]),
                    "tau_frame_global": int(tau_frame_global) if threshold_hit else np.nan,
                    "tau_offset_frames": tau_offset, "tau_time_ns": tau_ns,
                    "tau_lead_to_open_ns": lead_ns,
                    "patch_mean_retention_at_tau": ret_at_tau,
                    "threshold_hit": bool(threshold_hit), "struct_intact_at_tau": bool(intact),
                    "tau_left_censored_at_window_start": left_censored,
                    "precursor_positive": positive,
                })
            patch_precursor_flag = bool(patch_precursor >= 2)
            earliest_tau_ns = float(min(tau_list)) if tau_list else np.nan
            # controls
            cg = cw[cw.event_id == eid].sort_values("control_id")
            if len(cg) != 5:
                raise RuntimeError(f"{eid}: expected 5 controls, got {len(cg)}")
            ctrl_vals = []
            ctrl_data = []
            for _, c in cg.iterrows():
                cf = EMB / f"{str(c.control_id)}__control__base.npz"
                if not cf.exists():
                    raise FileNotFoundError(cf)
                cz = np.load(cf, allow_pickle=False)
                Ect = cz["embeddings"].astype(np.float32)
                fr = cz["frame_indices"].astype(int)
                t0f = int(c.t_start_frame_idx)
                # offsets relative pseudo-onset should be -100..50
                assert list(fr - t0f) == list(range(-100, 51)), (c.control_id, fr[0], t0f)
                d_ct = norm_disp(Ect, zref, s)
                cv = float(d_ct[pre_pos][:, patch_idx].mean())
                ctrl_vals.append(cv)
                ctrl_data.append({"control_id": str(c.control_id), "t_start_ns": float(c.t_start_ns), "control_pre_mean_patch_d": cv})
                pair_rows.append({
                    "event_id": eid, "chain": chain, "replica": int(rep), "control_id": str(c.control_id),
                    "t_start_ns": float(c.t_start_ns), "event_pre_mean_patch_d": ev_pre_val,
                    "control_pre_mean_patch_d": cv, "diff_event_minus_control": ev_pre_val - cv,
                    "patch_size": int(e.patch_size),
                })
            ctrl_mean = float(np.mean(ctrl_vals))
            delta_e = ev_pre_val - ctrl_mean
            event_summaries.append({
                "event_id": eid, "chain": chain, "replica": int(rep),
                "onset_time_ns": float(e.onset_time_ns), "duration_ns": float(e.duration_ns),
                "patch_size": int(e.patch_size), "patch_resids": e.patch_resids,
                "event_pre_mean_patch_d": ev_pre_val, "control_pre_mean_patch_d": ctrl_mean,
                "delta_event_minus_controls": delta_e,
                "n_precursor_positive_residues": int(patch_precursor),
                "n_threshold_hits_left_censored_at_window_start": int(n_left_censored),
                "fraction_patch_precursor_positive": float(patch_precursor / len(patch_idx)),
                "patch_precursor_positive": patch_precursor_flag,
                "earliest_tau_ns": earliest_tau_ns,
                "first_precursor_lead_to_open_ns": float(e.onset_time_ns - earliest_tau_ns) if patch_precursor_flag else np.nan,
                "replica_supported_event": bool(patch_precursor_flag and delta_e > 0),
                "_six_window_values": [ev_pre_val] + ctrl_vals,
                "_control_details": ctrl_data,
            })
        print(f"{chain}_R{rep}: processed {len(grp)} events", flush=True)
    es = pd.DataFrame(event_summaries)
    pairs = pd.DataFrame(pair_rows)
    residues = pd.DataFrame(residue_rows)
    # save without private list cols
    es_pub = es.drop(columns=["_six_window_values", "_control_details"])
    es_pub.to_csv(RES / "events_precursor_summary.csv", index=False)
    pairs.to_csv(RES / "event_control_pairs.csv", index=False)
    residues.to_csv(RES / "precursor_residue_table.csv", index=False)
    # ---- P1 inference ----
    deltas = es["delta_event_minus_controls"].to_numpy(dtype=float)
    n = len(deltas)
    mean_delta = float(deltas.mean())
    sd_delta = float(deltas.std(ddof=1)) if n > 1 else np.nan
    dz = mean_delta / sd_delta if sd_delta and sd_delta > 0 else np.nan
    # stratified bootstrap by replica
    reps = sorted(es.replica.unique())
    boot = np.empty(B_BOOT, dtype=float)
    groups = [deltas[(es.replica == r).to_numpy()] for r in reps]
    for b in range(B_BOOT):
        parts = []
        for g in groups:
            parts.append(g[rng.integers(0, len(g), size=len(g))])
        boot[b] = np.concatenate(parts).mean()
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    # cluster bootstrap by replica (resample 3 replica clusters with replacement)
    cluster_boot = np.empty(B_BOOT, dtype=float)
    nrep = len(groups)
    for b in range(B_BOOT):
        picks = rng.integers(0, nrep, size=nrep)
        cluster_boot[b] = np.concatenate([groups[p] for p in picks]).mean()
    c_low, c_high = np.percentile(cluster_boot, [2.5, 97.5])
    # stratified label permutation: for each event permute which of its 6 windows is 'case'
    V = np.array([row["_six_window_values"] for row in event_summaries], dtype=float)  # n x 6
    obs = float(np.mean(V[:, 0] - V[:, 1:].mean(axis=1)))
    # vectorized
    perm_stats = np.empty(B_PERM, dtype=float)
    for b in range(B_PERM):
        idx = rng.integers(0, 6, size=n)
        case = V[np.arange(n), idx]
        # mean of other five = (sum row - case)/5
        others = (V.sum(axis=1) - case) / 5.0
        perm_stats[b] = float(np.mean(case - others))
    p_two = float((1 + np.sum(np.abs(perm_stats) >= abs(obs) - 1e-15)) / (1 + B_PERM))
    p_greater = float((1 + np.sum(perm_stats >= obs - 1e-15)) / (1 + B_PERM))
    # per-replica summaries
    per_rep = []
    for r in reps:
        sub = es[es.replica == r]
        per_rep.append({"replica": int(r), "n_events": int(len(sub)),
                        "mean_event_pre": float(sub.event_pre_mean_patch_d.mean()),
                        "mean_control_pre": float(sub.control_pre_mean_patch_d.mean()),
                        "mean_delta": float(sub.delta_event_minus_controls.mean()),
                        "n_positive_delta": int((sub.delta_event_minus_controls > 0).sum()),
                        "n_patch_precursor_positive": int(sub.patch_precursor_positive.sum()),
                        "n_replica_supported": int(sub.replica_supported_event.sum())})
    # per-protein (chain) direction: only events chain
    proteins = []
    for c, sub in es.groupby("chain"):
        proteins.append({"chain": c, "n_events": int(len(sub)), "mean_delta": float(sub.delta_event_minus_controls.mean()),
                         "n_positive_delta": int((sub.delta_event_minus_controls > 0).sum()),
                         "direction_positive": bool(sub.delta_event_minus_controls.mean() > 0),
                         "n_replica_supported": int(sub.replica_supported_event.sum())})
    # recurrence groups across replicas by patch overlap coefficient >=0.5
    def pset(s): return {int(x) for x in str(s).split(";") if str(x).strip()}
    es["_patch"] = es.patch_resids.map(pset)
    parent = list(range(len(es)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            if es.iloc[i].chain != es.iloc[j].chain or es.iloc[i].replica == es.iloc[j].replica:
                continue
            A, B = es.iloc[i]["_patch"], es.iloc[j]["_patch"]
            if len(A & B) / min(len(A), len(B)) >= 0.5:
                parent[find(i)] = find(j)
    groups_map = {}
    for i in range(len(es)):
        groups_map.setdefault(find(i), []).append(i)
    rec = []
    for gidxs in groups_map.values():
        sub = es.iloc[gidxs]
        n_reps = sub.replica.nunique()
        n_supported_reps = sub[sub.replica_supported_event].replica.nunique()
        rec.append({"n_events": int(len(sub)), "replicas": ";".join(map(str, sorted(sub.replica.unique()))),
                    "residue_union": ";".join(map(str, sorted(set().union(*sub["_patch"])))),
                    "n_reps_with_replica_supported_event": int(n_supported_reps),
                    "recurrent_replica_supported": bool(n_reps >= 2 and n_supported_reps >= 2),
                    "mean_delta": float(sub.delta_event_minus_controls.mean()),
                    "event_ids": ";".join(sub.event_id)})
    rec_df = pd.DataFrame(rec).sort_values(["recurrent_replica_supported", "n_reps_with_replica_supported_event", "n_events"], ascending=False)
    rec_df.to_csv(RES / "replica_recurrence.csv", index=False)
    n_prot_pos = sum(p["direction_positive"] for p in proteins)
    n_prot = len(proteins)
    # criteria as coded in methods
    crit = {
        "i_pooled_CI_excludes_0_positive": bool(mean_delta > 0 and ci_low > 0),
        "ii_positive_direction_at_least_2_proteins": bool(n_prot_pos >= 2),
        "iii_recurrent_supported_in_at_least_2_replicas": bool(len(rec_df) and bool(rec_df.recurrent_replica_supported.any())),
        "iv_survives_adjustment_for_physical_and_RMSF": "not_yet_tested",
    }
    # pilot feasibility verdict per methods §7 based on number of clean events across proteins
    protein_counts = {c: int(len(sub)) for c, sub in ev.groupby("chain")}
    total_clean = int(len(ev))
    if total_clean >= 10 and len(protein_counts) >= 2:
        event_feasibility = "green"
    elif total_clean >= 3:
        event_feasibility = "amber_limited"
    else:
        event_feasibility = "red"
    summary = {
        "analysis_date": "2027-01-01", "seed": SEED, "n_perm": B_PERM, "n_boot": B_BOOT,
        "n_events": n, "n_proteins": n_prot, "n_replicas": len(reps),
        "mean_event_pre_mean_patch_d": float(es.event_pre_mean_patch_d.mean()),
        "mean_control_pre_mean_patch_d": float(es.control_pre_mean_patch_d.mean()),
        "mean_delta_event_minus_controls": mean_delta, "sd_delta": sd_delta, "paired_dz": float(dz),
        "stratified_bootstrap_CI95": [float(ci_low), float(ci_high)],
        "replica_cluster_bootstrap_CI95": [float(c_low), float(c_high)],
        "label_permutation_obs": obs, "label_permutation_p_two_sided": p_two, "label_permutation_p_greater": p_greater,
        "n_events_delta_positive": int((deltas > 0).sum()), "n_events_patch_precursor_positive": int(es.patch_precursor_positive.sum()),
        "n_events_replica_supported": int(es.replica_supported_event.sum()),
        "per_replica": per_rep, "per_protein": proteins,
        "n_recurrent_groups_replica_supported": int(rec_df.recurrent_replica_supported.sum()) if len(rec_df) else 0,
        "P1_success_criteria": crit,
        "P1_all_four_met": False,
        "P1_note": "Criterion iv not yet tested; criterion ii requires >=2 independent proteins. Pilot result is descriptive/provisional until second stable protein is included and S1 residual/timing adjustment is run.",
        "event_feasibility": event_feasibility, "clean_events_by_protein": protein_counts,
    }
    pd.DataFrame(per_rep).to_csv(RES / "per_replica_primary.csv", index=False)
    (RES / "pilot_feasibility_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in summary.items()}]).to_csv(RES / "primary_P1_summary.csv", index=False)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
