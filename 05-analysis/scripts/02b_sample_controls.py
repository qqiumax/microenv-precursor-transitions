#!/usr/bin/env python3
"""Sample matched non-opening control windows for primary events.

Implements methods v1.1 §5 (G2-locked):
- 5 controls per primary (non-global-confounded) event
- same chain/replica, same pseudo-onset grid geometry [t_start-1.0ns, t_start+0.5ns]
- t_start >=10 ns analysis start, window inside trajectory with last 0.5 ns excluded
- entire extended window [t_start-1.5ns,t_start+0.5ns] passes global criterion
  (g/g_baseline>=0.90 AND CA RMSD<=3.0 A)
- no persistent opening event (any flag) overlapping P_e during extended window
- >=2 ns away from every primary event interval [onset,end]
- fixed RNG seed 20270101, sampling without replacement per event
Outputs: 05-analysis/results/control_windows.csv
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PHYS = ROOT / "04-data" / "derived" / "physical"
RES = ROOT / "05-analysis" / "results"
SEED = 20270101
N_CONTROLS = 5
GLOBAL_REL_MIN = 0.90
RMSD_MAX = 3.0
PRE_FRAMES = 100  # 1.0 ns / 10 ps
POST_FRAMES = 50  # 0.5 ns
EXT_PRE_FRAMES = 150  # 1.5 ns


def main():
    ev = pd.read_csv(RES / "events.csv")
    out_path = RES / "control_windows.csv"
    existing = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    # Preserve already-sampled chains (their RNG stream was consumed in the original run);
    # new chains get a fresh RNG seeded with the same preregistered SEED.
    keep_chains = set(existing["chain"]) if len(existing) else set()
    rows = []
    rng = np.random.default_rng(SEED)
    for (chain, rep), grp in ev.groupby(["chain", "replica"]):
        if chain in keep_chains:
            continue
        z = np.load(PHYS / f"{chain}_R{rep}.npz", allow_pickle=False)
        n = len(z["times_ps"])
        amask = z["analysis_mask"]
        gfrac = z["global_native_fraction"].astype(np.float32)
        rmsd = z["rmsd_A"].astype(np.float32)
        gf_rel = gfrac / float(np.median(gfrac[z["baseline_all"]]))
        glob_ok = amask & (gf_rel >= GLOBAL_REL_MIN) & (rmsd <= RMSD_MAX)
        # primary events are the non-global-confounded ones
        primary = grp[~grp.global_confounded_within_0p5ns.astype(bool)].copy()
        if len(primary) == 0:
            continue
        all_events = grp.copy()
        resids = z["resids"].astype(int).tolist()
        for _, e in primary.iterrows():
            patch = {int(x) for x in str(e.patch_resids).split(";") if str(x).strip()}
            pidxs = {resids.index(x) for x in patch}
            ev_onsets = all_events.onset_frame_idx.astype(int).values
            ev_ends = all_events.end_frame_idx.astype(int).values
            ev_patches = [{int(x) for x in str(s).split(";") if str(x).strip()} for s in all_events.patch_resids]
            # candidate pseudo-onset frames: window fully inside analysis and interior end
            lo = PRE_FRAMES + 1000  # t_start-1.0ns >=10ns
            hi = n - 1 - POST_FRAMES - 50  # end <= last 0.5ns excluded boundary
            cand = []
            for t in range(lo, hi + 1):
                # extended window global criterion
                ex_s, ex_e = t - EXT_PRE_FRAMES, t + POST_FRAMES
                if ex_s < 0 or ex_e >= n or not glob_ok[ex_s:ex_e + 1].all():
                    continue
                # distance >=2ns from every primary event interval [onset,end]
                # 2ns = 200 frames; compare intervals: t must be <= onset-200 or >= end+200
                on_e = int(e.onset_frame_idx)
                if not ((t <= on_e - 200) or (t >= on_e + 200)):
                    continue
                # actually use event interval distance in frames
                ok_dist = True
                for a, b in zip(ev_onsets, ev_ends):
                    if not ((t <= int(a) - 200) or (t >= int(b) + 200)):
                        ok_dist = False; break
                if not ok_dist:
                    continue
                # no persistent opening event patch overlapping P_e whose interval intersects extended window
                bad = False
                for a, b, p2 in zip(ev_onsets, ev_ends, ev_patches):
                    if int(b) >= ex_s and int(a) <= ex_e and (p2 & patch):
                        bad = True; break
                if bad:
                    continue
                cand.append(t)
            if len(cand) < N_CONTROLS:
                raise RuntimeError(f"{e.event_id}: only {len(cand)} eligible controls")
            # sample without replacement; spread over sorted candidate grid is the available time-position stratification
            picks = rng.choice(np.array(cand, dtype=int), size=N_CONTROLS, replace=False)
            picks = sorted(int(x) for x in picks)
            for k, t in enumerate(picks, 1):
                rows.append({
                    "control_id": f"{e.event_id}_C{k}",
                    "event_id": e.event_id, "chain": chain, "replica": int(rep),
                    "t_start_frame_idx": int(t), "t_start_ps": float(z["times_ps"][t]),
                    "t_start_ns": float(z["times_ps"][t] / 1000.0),
                    "window_start_frame_idx": int(t - PRE_FRAMES),
                    "window_end_frame_idx": int(t + POST_FRAMES),
                    "window_start_ns": float(z["times_ps"][t - PRE_FRAMES] / 1000.0),
                    "window_end_ns": float(z["times_ps"][t + POST_FRAMES] / 1000.0),
                    "patch_resids": e.patch_resids, "patch_size": int(e.patch_size),
                    "n_candidates_for_event": len(cand),
                })
            print(f"{e.event_id}: sampled {N_CONTROLS} from {len(cand)} eligible candidates -> {[round(float(z['times_ps'][t]/1000),2) for t in picks]} ns", flush=True)
        print(f"{chain}_R{rep}: {len(primary)} primary events, candidate controls done", flush=True)
        _ = pidxs  # silence linters; patch index check not needed for event-level exclusion
    df = pd.DataFrame(rows)
    if len(existing):
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(out_path, index=False)
    meta = {"seed": SEED, "n_controls_per_event": N_CONTROLS, "n_controls": len(df),
            "n_events_with_controls": int(df.event_id.nunique()) if len(df) else 0,
            "parameters": {"global_rel_min": GLOBAL_REL_MIN, "rmsd_max_A": RMSD_MAX,
                           "pre_frames": PRE_FRAMES, "post_frames": POST_FRAMES,
                           "extended_pre_frames": EXT_PRE_FRAMES, "min_distance_event_frames": 200}}
    (RES / "control_windows_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
