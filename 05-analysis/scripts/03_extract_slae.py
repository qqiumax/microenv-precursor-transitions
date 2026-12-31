#!/usr/bin/env python3
"""Extract SLAE residue embeddings for prespecified baseline/event windows.

Run with the isolated SLAE venv Python (tools/venv_slae/Scripts/python.exe).
Inputs: physical npz from 01_extract_physical.py, optional events.csv from
02_detect_events.py. No outcome-dependent frame selection.

Outputs under 05-analysis/results/embeddings/:
- <chain>_R<rep>__baseline__<ckpt_stem>.npz: every-100ps baseline [1,10) ns frames
- <event_id>__event__<ckpt_stem>.npz: [t_open-1.0ns, t_open+0.5ns] every saved frame

Each npz stores embeddings float32 [n_frames_on_grid, n_res, 128], frame indices,
times_ps, residue names/resids and provenance fields. Resumable per output file.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import MDAnalysis as mda
from torch_geometric.data import Data, Batch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "SLAE"))
from SLAE.inference import load_autoencoder, encode  # noqa: E402
from SLAE.features.graph_featurizer import ProteinGraphFeaturizer  # noqa: E402
from SLAE.util.constants import PROTEIN_ATOMS_INDEX, RES_TYPE_MAP, FILL  # noqa: E402

PHYS = ROOT / "04-data" / "derived" / "physical"
OUT = ROOT / "05-analysis" / "results" / "embeddings"
OUT.mkdir(parents=True, exist_ok=True)
EVENTS = ROOT / "05-analysis" / "results" / "events.csv"
RADIUS = 8.0
PRE_NS = 1.0
POST_NS = 0.5


class Encoder:
    def __init__(self, chain: str, replica: int, checkpoint: str):
        self.chain, self.rep, self.checkpoint = chain, replica, checkpoint
        base = ROOT / "04-data" / "raw" / "atlas" / "extracted" / chain
        self.pdb = base / f"{chain}.pdb"
        self.xtc = base / f"{chain}_prod_R{replica}_fit.xtc"
        self.z = np.load(PHYS / f"{chain}_R{replica}.npz", allow_pickle=False)
        self.times_ps = self.z["times_ps"].astype(np.float64)
        self.resnames = self.z["residue_names"].tolist()
        self.resids = self.z["resids"].astype(int).tolist()
        self.u = mda.Universe(str(self.pdb), str(self.xtc))
        assert len(self.u.residues) == len(self.resids), "MDAnalysis/mdtraj residue count mismatch"
        assert [int(r.resid) for r in self.u.residues] == self.resids, "residue id order mismatch"
        assert len(self.u.trajectory) == len(self.times_ps), "frame count mismatch"
        self.kidx = {(r.segid, int(r.resid)): i for i, r in enumerate(self.u.residues)}
        self.rtype = np.array([RES_TYPE_MAP.get(str(r.resname).upper(), -1) for r in self.u.residues], dtype=np.int64)
        assert (self.rtype >= 0).all(), "unknown residue type in encoder input"
        self.rids = np.array([int(r.resid) for r in self.u.residues], dtype=np.int64)
        self.chains = np.array([r.segid for r in self.u.residues], dtype=object)
        self.res_atoms = [[] for _ in self.resids]
        for r in self.u.residues:
            i = self.kidx[(r.segid, int(r.resid))]
            for a in r.atoms:
                nm = str(a.name).strip().upper()
                # CHARMM/ATLAS terminal oxygens are OT1/OT2; map to atom37 O/OXT
                nm = {"OT1": "O", "OT2": "OXT"}.get(nm, nm)
                if nm in PROTEIN_ATOMS_INDEX:
                    self.res_atoms[i].append((PROTEIN_ATOMS_INDEX[nm], a.index, nm))
        # QC: every residue must have N,CA,C,O present; missing sidechain slots stay FILL as released featurizer expects.
        self.residue_missing_backbone = []
        for i, al in enumerate(self.res_atoms):
            names = {nm for _, _, nm in al}
            if not {"N", "CA", "C", "O"} <= names:
                self.residue_missing_backbone.append(self.resids[i])
        self.ntrain_atoms = [len(al) for al in self.res_atoms]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = dev
        self.enc, _ = load_autoencoder(str(ROOT / "tools" / "SLAE" / "checkpoints_raw" / checkpoint), device=dev)
        self.feat = ProteinGraphFeaturizer(radius=RADIUS, use_atom37=True).to(dev)
        self.enc.eval()

    @torch.no_grad()
    def run_frames(self, frame_indices: list[int], progress: bool = True) -> tuple[np.ndarray, list[float], list[float], list[float]]:
        embs = []
        times = []
        secs = []
        peaks = []
        for fi in frame_indices:
            self.u.trajectory[int(fi)]
            pos = self.u.atoms.positions
            coords = np.full((len(self.resids), 37, 3), FILL, dtype=np.float32)
            for i, al in enumerate(self.res_atoms):
                for slot, ai, _ in al:
                    coords[i, slot] = pos[ai]
            d = Data(coords=torch.from_numpy(coords), residue_type=torch.from_numpy(self.rtype),
                     chains=self.chains, residue_id=torch.from_numpy(self.rids))
            d.x = torch.zeros(len(self.resids))
            batch = Batch.from_data_list([d]).to(self.dev)
            batch = self.feat(batch)
            if self.dev == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t = time.time()
            out = encode(self.enc, batch)
            if self.dev == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t
            e = out["residue_embedding"].detach().cpu().numpy().astype(np.float32)
            assert e.shape == (len(self.resids), 128) and np.isfinite(e).all()
            embs.append(e)
            times.append(float(self.times_ps[int(fi)]))
            secs.append(dt)
            peaks.append(float(torch.cuda.max_memory_allocated() / 1e9) if self.dev == "cuda" else 0.0)
            if progress and (len(embs) % 25 == 0 or len(embs) == len(frame_indices)):
                print(f"  {self.chain}_R{self.rep} {len(embs)}/{len(frame_indices)} frames; last {dt:.3f}s peak {peaks[-1]:.2f} GB", flush=True)
        return np.stack(embs), times, secs, peaks


def provenance(chain, rep, checkpoint, tag, frame_indices, times, secs, parts, peaks, extra=None) -> dict:
    d = {
        "chain": chain, "replica": rep, "checkpoint": checkpoint, "tag": tag,
        "device": parts.dev, "gpu": torch.cuda.get_device_name(0) if parts.dev == "cuda" else None,
        "torch": torch.__version__, "radius_A": RADIUS,
        "frame_indices": [int(x) for x in frame_indices], "times_ps": [float(x) for x in times],
        "resnames": parts.resnames, "resids": parts.resids,
        "missing_backbone_resids": parts.residue_missing_backbone,
        "encode_seconds": [float(x) for x in secs], "peak_allocated_GB": [float(p) for p in (peaks if peaks is not None else [])],
        "median_encode_s": float(np.median(secs)) if secs else None,
        "max_peak_allocated_GB": float(max(peaks)) if peaks is not None and len(peaks) else None,
    }
    if extra:
        d.update(extra)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True)
    ap.add_argument("--replica", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--checkpoint", default="autoencoder.ckpt")
    ap.add_argument("--kind", choices=["baseline", "events", "controls"], required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    chain, rep = args.chain, args.replica
    ck = args.checkpoint
    stem_ck = Path(ck).stem.replace("autoencoder", "slae") if ck == "autoencoder.ckpt" else Path(ck).stem
    # concise stable ckpt tag: base for autoencoder.ckpt, pdb for autoencoder_pdb.ckpt, else stem
    ck_tag = {"autoencoder.ckpt": "base", "autoencoder_pdb.ckpt": "pdb"}.get(ck, Path(ck).stem)
    parts = Encoder(chain, rep, ck)
    if parts.residue_missing_backbone:
        print(f"WARNING residues missing N/CA/C/O in topology: {parts.residue_missing_backbone}", flush=True)
    z = parts.z
    if args.kind == "baseline":
        frames = [int(i) for i in z["baseline_sub"]]
        out = OUT / f"{chain}_R{rep}__baseline__{ck_tag}.npz"
        if out.exists() and not args.force:
            print("exists, skipping", out)
            return 0
        t0 = time.time()
        E, times, secs, peaks = parts.run_frames(frames)
        prov = provenance(chain, rep, ck, "baseline", frames, times, secs, parts, peaks)
        prov["elapsed_s"] = round(time.time() - t0, 2)
        # peaks not returned separately; store per-frame max by reusing None-safe
        np.savez_compressed(out, embeddings=E, frame_indices=np.array(frames, dtype=np.int32),
                            times_ps=np.array(times, dtype=np.float64), resids=np.array(parts.resids),
                            resnames=np.array(parts.resnames), provenance_json=np.array(json.dumps(prov)))
        (OUT / f"{chain}_R{rep}__baseline__{ck_tag}.provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
        print(f"WROTE {out} shape={E.shape} elapsed={time.time()-t0:.1f}s median={prov['median_encode_s']}s", flush=True)
        return 0
    if args.kind == "controls":
        ctrl_path = ROOT / "05-analysis" / "results" / "control_windows.csv"
        if not ctrl_path.exists():
            print("control_windows.csv missing; run 02b_sample_controls.py first", file=sys.stderr)
            return 2
        cw = pd.read_csv(ctrl_path)
        cw = cw[(cw.chain == chain) & (cw.replica == rep)]
        if len(cw) == 0:
            print(f"no control windows for {chain}_R{rep}; nothing encoded")
            return 0
        # Per-frame cache: control windows overlap heavily (20,385 window frames vs 4,134 unique
        # frames for 3mx7_A). Encode each unique trajectory frame once, then slice windows.
        required = sorted({int(f) for _, r in cw.iterrows() for f in range(int(r.window_start_frame_idx), int(r.window_end_frame_idx) + 1)})
        cache_file = OUT / f"_cache_{chain}_R{rep}__controlframes__{ck_tag}.npz"
        cache = {}
        if cache_file.exists() and not args.force:
            cz = np.load(cache_file, allow_pickle=False)
            cache = {int(fi): cz["embeddings"][k] for k, fi in enumerate(cz["frame_indices"])}
        missing = [f for f in required if f not in cache]
        print(f"controls cache: required unique frames={len(required)}, cached={len(cache)}, missing={len(missing)}", flush=True)
        BATCH = 128
        for start in range(0, len(missing), BATCH):
            need = missing[start:start + BATCH]
            Enew, times_new, secs_new, peaks_new = parts.run_frames(need, progress=True)
            for k, fi in enumerate(need):
                cache[fi] = Enew[k]
            keys = sorted(cache)
            np.savez(cache_file, embeddings=np.stack([cache[k] for k in keys]), frame_indices=np.array(keys, dtype=np.int32))
            print(f"  cache saved: {len(cache)}/{len(required)} frames, batch median={float(np.median(secs_new)):.3f}s max_peak={max(peaks_new):.2f}GB", flush=True)
        for _, row in cw.iterrows():
            cid = str(row.control_id)
            s, e = int(row.window_start_frame_idx), int(row.window_end_frame_idx)
            frames = list(range(max(0, s), min(len(parts.times_ps), e + 1)))
            out = OUT / f"{cid}__control__{ck_tag}.npz"
            if out.exists() and not args.force:
                continue
            t0 = time.time()
            E = np.stack([cache[f] for f in frames])
            times = [float(parts.times_ps[f]) for f in frames]
            prov = provenance(chain, rep, ck, f"control:{cid}", frames, times, [], parts, [],
                              extra={"control_id": cid, "event_id": str(row.event_id),
                                     "t_start_frame_idx": int(row.t_start_frame_idx),
                                     "t_start_ns": float(row.t_start_ns),
                                     "window_pre_ns": PRE_NS, "window_post_ns": POST_NS,
                                     "encoding_note": "sliced from per-frame encoded cache; timing per window not applicable",
                                     "elapsed_s": round(time.time()-t0, 2)})
            np.savez_compressed(out, embeddings=E, frame_indices=np.array(frames, dtype=np.int32),
                                times_ps=np.array(times, dtype=np.float64), resids=np.array(parts.resids),
                                resnames=np.array(parts.resnames), provenance_json=np.array(json.dumps(prov)))
            (OUT / f"{cid}__control__{ck_tag}.provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
            print(f"WROTE {out} shape={E.shape}", flush=True)
        return 0
    # events
    if not EVENTS.exists():
        print("events.csv missing", file=sys.stderr); return 2
    ev = pd.read_csv(EVENTS)
    ev = ev[(ev.chain == chain) & (ev.replica == rep)]
    # primary events exclude global-confounded within +/-0.5 ns
    ev = ev[~ev.global_confounded_within_0p5ns.astype(bool)]
    if len(ev) == 0:
        print(f"no eligible primary events for {chain}_R{rep}; nothing encoded")
        return 0
    dt_ps = float(np.median(np.diff(parts.times_ps)))
    pre = int(round(PRE_NS * 1000.0 / dt_ps))
    post = int(round(POST_NS * 1000.0 / dt_ps))
    window_map = {}
    required_set = set()
    for _, row in ev.iterrows():
        on = int(row.onset_frame_idx)
        frames = list(range(max(0, on - pre), min(len(parts.times_ps), on + post + 1)))
        window_map[str(row.event_id)] = (on, frames)
        if not (OUT / f"{str(row.event_id)}__event__{ck_tag}.npz").exists() or args.force:
            required_set.update(frames)
    if not required_set:
        print("all event windows already encoded")
        return 0
    # Per-frame cache for overlapping event windows (2qev_A: 17,365 window frames -> 11,216 unique).
    required = sorted(required_set)
    cache_file = OUT / f"_cache_{chain}_R{rep}__eventframes__{ck_tag}.npz"
    cache = {}
    if cache_file.exists() and not args.force:
        cz = np.load(cache_file, allow_pickle=False)
        cache = {int(fi): cz["embeddings"][k] for k, fi in enumerate(cz["frame_indices"])}
    missing = [f for f in required if f not in cache]
    print(f"event cache: required unique frames={len(required)}, cached={len(cache)}, missing={len(missing)}", flush=True)
    BATCH = 128
    for start in range(0, len(missing), BATCH):
        need = missing[start:start + BATCH]
        Enew, times_new, secs_new, peaks_new = parts.run_frames(need, progress=True)
        for k, fi in enumerate(need):
            cache[fi] = Enew[k]
        keys = sorted(cache)
        np.savez(cache_file, embeddings=np.stack([cache[k] for k in keys]), frame_indices=np.array(keys, dtype=np.int32))
        print(f"  event cache saved: {len(cache)}/{len(required)} frames, batch median={float(np.median(secs_new)):.3f}s max_peak={max(peaks_new):.2f}GB", flush=True)
    for _, row in ev.iterrows():
        eid = str(row.event_id)
        on, frames = window_map[eid]
        out = OUT / f"{eid}__event__{ck_tag}.npz"
        if out.exists() and not args.force:
            continue
        t0 = time.time()
        E = np.stack([cache[f] for f in frames])
        times = [float(parts.times_ps[f]) for f in frames]
        prov = provenance(chain, rep, ck, f"event:{eid}", frames, times, [], parts, [],
                          extra={"event_id": eid, "onset_frame_idx": on, "onset_time_ns": float(row.onset_time_ns),
                                 "window_pre_ns": PRE_NS, "window_post_ns": POST_NS,
                                 "encoding_note": "sliced from per-frame encoded cache; timing per window not applicable",
                                 "elapsed_s": round(time.time()-t0, 2)})
        np.savez_compressed(out, embeddings=E, frame_indices=np.array(frames, dtype=np.int32),
                            times_ps=np.array(times, dtype=np.float64), resids=np.array(parts.resids),
                            resnames=np.array(parts.resnames), provenance_json=np.array(json.dumps(prov)))
        (OUT / f"{eid}__event__{ck_tag}.provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
        print(f"WROTE {out} shape={E.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
