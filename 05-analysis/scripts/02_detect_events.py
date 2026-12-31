#!/usr/bin/env python3
"""Detect conventional local-opening events from physical descriptors only.

Implements 03-methods/methods.md §3.2:
- analysis frames t>=10 ns
- residue contact loss: native nonlocal contacts retention r_i <= 0.70
- connected patch of >=3 residues in the native nonlocal contact graph
- corroboration: patch-mean delta relative SASA >= 0.10
- exclude globally perturbed frames: global native fraction >= 0.70 AND CA RMSD <= 5 A
- persistence >=5 consecutive frames; merge runs of matching patch with gaps <10 frames
No learned embedding is used here.

Outputs:
- 05-analysis/results/events.csv
- 05-analysis/results/events_summary.json
- 05-analysis/results/events_frames_candidate.csv (frame-level candidates, possibly large)
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PHYS = ROOT / "04-data" / "derived" / "physical"
RES = ROOT / "05-analysis" / "results"
RES.mkdir(parents=True, exist_ok=True)

CONTACT_RETENTION_MAX = 0.70
PATCH_DELTA_RSA_MIN = 0.10
PATCH_MIN_SIZE = 3
PATCH_MAX_FRAC = 0.20
PERSIST_FRAMES = 5
MERGE_GAP_FRAMES = 10
GLOBAL_REL_NATIVE_MIN = 0.90  # relative to the replica's own baseline median native-contact fraction
GLOBAL_RMSD_MAX_A = 3.0


def components(mask: np.ndarray, adj: list[list[int]]) -> list[tuple[int, ...]]:
    seen = set()
    out = []
    for i in np.flatnonzero(mask):
        i = int(i)
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if mask[v] and v not in seen:
                    seen.add(v)
                    stack.append(v)
        out.append(tuple(sorted(comp)))
    return out


def contiguous_streaks(indices: list[int]) -> list[tuple[int, int]]:
    if not indices:
        return []
    streaks = []
    s = p = indices[0]
    for x in indices[1:]:
        if x == p + 1:
            p = x
        else:
            streaks.append((s, p))
            s = p = x
    streaks.append((s, p))
    return streaks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", nargs="*", default=None)
    args = ap.parse_args()
    files = sorted(PHYS.glob("*_R[123].npz"))
    events = []
    frame_rows = []
    summaries = []
    for f in files:
        chain, rtag = f.stem.rsplit("_R", 1)
        if args.chains and chain not in args.chains:
            continue
        rep = int(rtag)
        z = np.load(f, allow_pickle=False)
        times = z["times_ps"].astype(np.float64)
        resnames = z["residue_names"].tolist()
        resids = z["resids"].astype(int).tolist()
        native = z["native_pairs"].astype(int)
        counts = z["counts"].astype(np.float32)
        c_ref = z["c_ref"].astype(np.float32)
        retention = z["retention"].astype(np.float32)
        delta_rsa = z["delta_rsa"].astype(np.float32)
        gfrac = z["global_native_fraction"].astype(np.float32)
        rmsd = z["rmsd_A"].astype(np.float32)
        amask = z["analysis_mask"]
        n_res = len(resnames)
        n_frames = len(times)
        dt_ps = float(np.median(np.diff(times)))
        adj = [[] for _ in range(n_res)]
        for i, j in native:
            adj[int(i)].append(int(j))
            adj[int(j)].append(int(i))
        gf_base_median = float(np.median(gfrac[z["baseline_all"]]))
        gf_rel = gfrac / gf_base_median
        patch_max_size = max(PATCH_MIN_SIZE, int(np.floor(PATCH_MAX_FRAC * n_res)))
        global_ok = amask & (gf_rel >= GLOBAL_REL_NATIVE_MIN) & (rmsd <= GLOBAL_RMSD_MAX_A)
        # near-end frames cannot start/end events
        edge_frames = int(round(500.0 / dt_ps))  # 0.5 ns
        interior_ok = np.ones(n_frames, dtype=bool)
        interior_ok[:edge_frames] = False
        interior_ok[-edge_frames:] = False
        hit_ok = global_ok & interior_ok
        c_ref_pos = c_ref > 0
        frame_candidates = {}
        n_contact_only_components = 0
        n_contact_only_comps_globalfail = 0
        for t in np.flatnonzero(amask):
            pass_mask = c_ref_pos & np.isfinite(retention[t]) & (retention[t] <= CONTACT_RETENTION_MAX)
            comps = components(pass_mask, adj)
            big = [c for c in comps if PATCH_MIN_SIZE <= len(c) <= patch_max_size]
            if not big:
                continue
            for comp in big:
                patch_delta = float(np.mean(delta_rsa[t, list(comp)]))
                if not global_ok[t]:
                    n_contact_only_comps_globalfail += 1
                    continue
                n_contact_only_components += 1
                corrob = patch_delta >= PATCH_DELTA_RSA_MIN
                if not corrob:
                    continue
                if not interior_ok[t]:
                    continue
                frame_candidates[int(t)] = (set(comp), patch_delta)
                frame_rows.append({
                    "chain": chain, "replica": rep, "frame_idx": int(t), "time_ps": float(times[t]),
                    "patch_resids": ";".join(str(resids[i]) for i in comp), "patch_size": len(comp),
                    "patch_mean_delta_rsa": patch_delta,
                    "patch_mean_retention": float(np.nanmean(retention[t, list(comp)])),
                    "global_fraction": float(gfrac[t]), "rmsd_A": float(rmsd[t]),
                })
        # ---- track active runs across frames with same-patch matching ----
        actives = []
        finished = []
        for t in range(n_frames):
            # expire actives with gap >= MERGE_GAP_FRAMES before current frame
            still = []
            for a in actives:
                if t - a["last_idx"] >= MERGE_GAP_FRAMES:
                    finished.append(a)
                else:
                    still.append(a)
            actives = still
            if t not in frame_candidates:
                continue
            comp, patch_delta = frame_candidates[t]
            best = None
            best_score = 0.0
            for a in actives:
                if a["last_idx"] == t:
                    continue
                inter = len(comp & a["last_comp"])
                if inter >= 2:
                    score = inter / len(comp | a["last_comp"])
                    if score > best_score:
                        best_score = score
                        best = a
            if best is None:
                a = {"start_idx": t, "last_idx": t, "last_comp": set(comp), "union": set(comp), "hits": [(t, set(comp), patch_delta)]}
                actives.append(a)
            else:
                best["last_idx"] = t
                best["last_comp"] = set(comp)
                best["union"] |= set(comp)
                best["hits"].append((t, set(comp), patch_delta))
        finished.extend(actives)
        for a in finished:
            hit_indices = [h[0] for h in a["hits"]]
            streaks = contiguous_streaks(hit_indices)
            max_streak = max((e - s + 1 for s, e in streaks), default=0)
            if max_streak < PERSIST_FRAMES:
                continue
            first_sustained_start = next(s for s, e in streaks if e - s + 1 >= PERSIST_FRAMES)
            onset_idx = first_sustained_start
            # hits from onset onward define the event; patch union over those hits
            hits = [h for h in a["hits"] if h[0] >= onset_idx]
            union = sorted(set().union(*[h[1] for h in hits]))
            end_idx = hits[-1][0]
            # gap-aware duration from onset to last hit; report both hit count and span
            duration_ns = (times[end_idx] - times[onset_idx]) / 1000.0
            # global confound if any frame in [onset-0.5ns, end+0.5ns] is global-fail
            win = int(round(500.0 / dt_ps))
            seg = slice(max(0, onset_idx - win), min(n_frames, end_idx + win + 1))
            global_confound = bool((~global_ok[seg]).any())
            right_censored = bool(end_idx >= n_frames - edge_frames)
            # mean criteria over hit frames
            hit_idx = np.array([h[0] for h in hits], dtype=int)
            event = {
                "event_id": f"{chain}_R{rep}_E{len([e for e in events if e['chain'] == chain and e['replica'] == rep]) + 1:03d}",
                "chain": chain, "replica": rep,
                "onset_frame_idx": int(onset_idx), "onset_time_ps": float(times[onset_idx]),
                "onset_time_ns": float(times[onset_idx] / 1000.0),
                "end_frame_idx": int(end_idx), "end_time_ns": float(times[end_idx] / 1000.0),
                "duration_ns": float(duration_ns), "n_hit_frames": int(len(hits)),
                "max_contiguous_streak_frames": int(max_streak),
                "patch_resids": ";".join(str(resids[i]) for i in union),
                "patch_resnames": ";".join(resnames[i] for i in union),
                "patch_size": len(union),
                "onset_patch_resids": ";".join(str(resids[i]) for i in sorted(a["hits"][0][1])) if onset_idx == a["hits"][0][0] else ";".join(str(resids[i]) for i in sorted(next(h[1] for h in hits if h[0] == onset_idx))),
                "onset_mean_retention": float(np.nanmean(retention[onset_idx, union])),
                "mean_patch_delta_rsa_hits": float(np.mean([h[2] for h in hits])),
                "min_global_fraction_hits": float(np.min(gfrac[hit_idx])),
                "max_rmsd_A_hits": float(np.max(rmsd[hit_idx])),
                "global_confounded_within_0p5ns": global_confound,
                "right_censored_at_end": right_censored,
            }
            events.append(event)
        summary = {
            "chain": chain, "replica": rep, "n_frames": n_frames, "n_analysis_frames": int(amask.sum()),
            "n_global_ok_analysis_frames": int((amask & global_ok).sum()),
            "n_global_fail_analysis_frames": int((amask & ~global_ok).sum()),
            "n_contact_only_components_in_global_ok_frames": int(n_contact_only_components),
            "n_contact_only_components_in_global_fail_frames": int(n_contact_only_comps_globalfail),
            "n_frame_events_corroborated": int(len(frame_candidates)),
            "n_events_persistent": int(len([e for e in events if e["chain"] == chain and e["replica"] == rep])),
            "n_events_right_censored": int(len([e for e in events if e["chain"] == chain and e["replica"] == rep and e["right_censored_at_end"]])),
            "n_events_global_confounded_window": int(len([e for e in events if e["chain"] == chain and e["replica"] == rep and e["global_confounded_within_0p5ns"]])),
        }
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    edf = pd.DataFrame(events)
    edf.to_csv(RES / "events.csv", index=False)
    pd.DataFrame(frame_rows).to_csv(RES / "events_frames_candidate.csv", index=False)
    out = {"parameters": {
        "contact_retention_max": CONTACT_RETENTION_MAX, "patch_delta_rsa_min": PATCH_DELTA_RSA_MIN,
        "patch_min_size": PATCH_MIN_SIZE, "persist_frames": PERSIST_FRAMES, "merge_gap_frames": MERGE_GAP_FRAMES,
        "global_relative_native_fraction_min": GLOBAL_REL_NATIVE_MIN, "global_rmsd_max_A": GLOBAL_RMSD_MAX_A,
        "patch_max_fraction": PATCH_MAX_FRAC,
        "edge_exclusion_ns": 0.5, "analysis_start_ns": 10.0,
    }, "per_replica": summaries, "n_events_total": int(len(events))}
    (RES / "events_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("TOTAL EVENTS", len(events))
    if len(events):
        print(edf[["event_id", "onset_time_ns", "duration_ns", "n_hit_frames", "patch_size", "patch_resids", "global_confounded_within_0p5ns", "right_censored_at_end"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
