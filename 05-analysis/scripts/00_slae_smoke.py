#!/usr/bin/env python3
"""Reproducible SLAE smoke/benchmark on real ATLAS trajectory frames.

Run with the isolated SLAE venv Python. Builds atom37 heavy-atom tensors from
MDAnalysis frames (equivalent to AtomWorks hydrogen_policy='remove'), calls the
released featurizer and encoder in eval mode, records per-frame timing/VRAM and
writes 05-analysis/results/slae_smoke_benchmark.json.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import MDAnalysis as mda
from torch_geometric.data import Data, Batch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "SLAE"))
from SLAE.inference import load_autoencoder, encode  # noqa: E402
from SLAE.features.graph_featurizer import ProteinGraphFeaturizer  # noqa: E402
from SLAE.util.constants import PROTEIN_ATOMS_INDEX, RES_TYPE_MAP, FILL  # noqa: E402

DEFAULT_FRAMES = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 2000, 5000]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default="4xo1_A")
    ap.add_argument("--replica", type=int, default=2)
    ap.add_argument("--checkpoint", default="autoencoder.ckpt")
    ap.add_argument("--frames", type=int, nargs="*", default=DEFAULT_FRAMES)
    args = ap.parse_args()
    base = ROOT / "04-data" / "raw" / "atlas" / "extracted" / args.chain
    pdb = base / f"{args.chain}.pdb"
    xtc = base / f"{args.chain}_prod_R{args.replica}_fit.xtc"
    ckpt = ROOT / "tools" / "SLAE" / "checkpoints_raw" / args.checkpoint
    u = mda.Universe(str(pdb), str(xtc))
    keys = [(r.segid, int(r.resid)) for r in u.residues]
    kidx = {k: i for i, k in enumerate(keys)}
    n = len(keys)
    rtype = np.array([RES_TYPE_MAP.get(str(r.resname).upper(), -1) for r in u.residues], dtype=np.int64)
    rids = np.array([k[1] for k in keys], dtype=np.int64)
    chains = np.array([k[0] for k in keys], dtype=object)
    res_atoms = [[] for _ in range(n)]
    for r in u.residues:
        i = kidx[(r.segid, int(r.resid))]
        for a in r.atoms:
            nm = str(a.name).strip().upper()
            # CHARMM/ATLAS terminal oxygens are OT1/OT2; map to atom37 O/OXT
            nm = {"OT1": "O", "OT2": "OXT"}.get(nm, nm)
            if nm in PROTEIN_ATOMS_INDEX:
                res_atoms[i].append((PROTEIN_ATOMS_INDEX[nm], a.index))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_load = time.time()
    enc, _ = load_autoencoder(str(ckpt), device=dev)
    feat = ProteinGraphFeaturizer(radius=8.0, use_atom37=True).to(dev)
    load_s = time.time() - t_load
    per_frame = []
    embs = []
    t0 = time.time()
    for fi in args.frames:
        u.trajectory[fi]
        pos = u.atoms.positions
        coords = np.full((n, 37, 3), FILL, dtype=np.float32)
        for i, al in enumerate(res_atoms):
            for slot, ai in al:
                coords[i, slot] = pos[ai]
        d = Data(coords=torch.from_numpy(coords), residue_type=torch.from_numpy(rtype),
                 chains=chains, residue_id=torch.from_numpy(rids))
        d.x = torch.zeros(n)
        batch = Batch.from_data_list([d]).to(dev)
        batch = feat(batch)
        if dev == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        out = encode(enc, batch)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t
        e = out["residue_embedding"].detach().cpu().numpy()
        assert e.shape == (n, 128) and np.isfinite(e).all()
        embs.append(e)
        per_frame.append({
            "frame_idx": int(fi), "time_ps": float(u.trajectory.time), "encode_s": round(dt, 4),
            "embedding_norm_mean": float(np.linalg.norm(e, axis=1).mean()),
            "peak_allocated_GB": round(torch.cuda.max_memory_allocated() / 1e9, 4) if dev == "cuda" else None,
        })
        print(per_frame[-1], flush=True)
    E = np.stack(embs)
    D = np.linalg.norm(E - E[0], axis=2)
    result = {
        "chain": args.chain, "replica": args.replica, "checkpoint": args.checkpoint, "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "torch": torch.__version__, "n_residues": n, "embedding_dim": int(E.shape[-1]),
        "model_load_s": round(load_s, 3), "total_loop_s": round(time.time() - t0, 3),
        "median_encode_s": round(float(np.median([x["encode_s"] for x in per_frame])), 4),
        "max_peak_allocated_GB": max(x["peak_allocated_GB"] or 0 for x in per_frame),
        "per_frame": per_frame,
        "distance_from_first_frame_mean_by_frame": [float(x) for x in D.mean(axis=1)],
        "note": "Smoke benchmark only; frames chosen for timing, not an outcome analysis.",
    }
    out_path = ROOT / "05-analysis" / "results" / "slae_smoke_benchmark.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
