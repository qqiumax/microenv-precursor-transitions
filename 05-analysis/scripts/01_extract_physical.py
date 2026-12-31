#!/usr/bin/env python3
"""Extract conventional physical descriptors from ATLAS protein trajectories.

Primary inputs are read-only ATLAS protein archives already extracted to
04-data/raw/atlas/extracted/<chain>/<chain>_prod_R<r>_fit.xtc with <chain>.pdb.
Derived per-replica arrays go to 04-data/derived/physical/<chain>_R<r>.npz.

Definitions follow 03-methods/methods.md (version 2027-01-01):
- frames t>=1 ns discarded as equilibration; baseline/reference window [1,10) ns
- native nonlocal residue contacts: |i-j|>=4, closest-heavy distance <=4.5 A,
  present in >=50% of baseline subgrid frames (every 100 ps from 1 to 10 ns)
- per-residue native contact counts and relative retention
- per-residue Shrake-Rupley SASA and residue-type-normalized relative SASA
- global native-contact fraction, C-alpha RMSD, Rg, C-alpha RMSF
Coordinates are read by mdtraj in nm and converted to Angstrom for reporting.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import mdtraj as md

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "04-data" / "raw" / "atlas" / "extracted"
OUT = ROOT / "04-data" / "derived" / "physical"
OUT.mkdir(parents=True, exist_ok=True)

CONTACT_CUTOFF_A = 4.5
SEQ_SEP = 4
BASELINE_SUBGRID_PS = 100.0
DT_PS = 10.0
SASA_POINTS = 960

# Tien et al. (2013) theoretical maximal ASA (Angstrom^2), standard residues.
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True)
    ap.add_argument("--replica", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    chain, rep = args.chain, args.replica
    out_file = OUT / f"{chain}_R{rep}.npz"
    if out_file.exists() and not args.overwrite:
        print(f"exists, skipping (use --overwrite): {out_file}")
        return 0
    pdb = RAW / chain / f"{chain}.pdb"
    xtc = RAW / chain / f"{chain}_prod_R{rep}_fit.xtc"
    if not pdb.exists() or not xtc.exists():
        print(f"MISSING input: {pdb.exists()=} {xtc.exists()=}", file=sys.stderr)
        return 2
    t0 = time.time()
    traj = md.load_xtc(str(xtc), top=str(pdb))
    n_frames, n_atoms, n_res = traj.n_frames, traj.n_atoms, traj.n_residues
    times_ps = np.round(traj.time.astype(np.float64), 6)
    dt = float(np.median(np.diff(times_ps))) if n_frames > 1 else float("nan")
    resnames = [r.name for r in traj.topology.residues]
    resids = [int(r.resSeq) for r in traj.topology.residues]
    unknown = sorted(set(resnames) - set(MAX_ASA))
    if unknown:
        print(f"WARNING unknown residue types {unknown}; RSA will be NaN for them", file=sys.stderr)
    heavy = [a.index for a in traj.topology.atoms if a.element.symbol != "H"]
    ca_idx = np.array([r.atom(0).index if r.atom(0).name == "CA" else next(a.index for a in r.atoms if a.name == "CA") for r in traj.topology.residues], dtype=int)
    heavy_per_res = [sum(1 for a in r.atoms if a.element.symbol != "H") for r in traj.topology.residues]

    # --- frame masks on actual timestamps ---
    baseline_all = (times_ps >= 1000.0) & (times_ps < 10000.0)
    # [1, 10) ns: exclude the 10.0 ns boundary itself (90 frames at 100 ps spacing)
    t_grid = np.arange(1000.0, 10000.0 - 1e-6, BASELINE_SUBGRID_PS)
    baseline_sub = np.array([int(np.argmin(np.abs(times_ps - t))) for t in t_grid if np.min(np.abs(times_ps - t)) < 1e-3], dtype=int)
    analysis_mask = times_ps >= 10000.0

    # --- residue-residue contacts: all nonlocal pairs, then native set from baseline subgrid ---
    pairs_all = np.array([(i, j) for i in range(n_res) for j in range(i + SEQ_SEP, n_res)], dtype=np.int32)
    d0_nm, _ = md.compute_contacts(traj[baseline_sub], contacts=pairs_all, scheme="closest-heavy", periodic=False, ignore_nonprotein=True)
    # compute_contacts returns shape (n_frames, n_pairs) when contacts provided
    native_bool = (d0_nm.astype(np.float32) * 10.0 <= CONTACT_CUTOFF_A).mean(axis=0) >= 0.5
    native_pairs = pairs_all[native_bool]
    n_native = int(len(native_pairs))
    counts = np.zeros((n_frames, n_res), dtype=np.uint16)
    global_frac = np.zeros(n_frames, dtype=np.float32)
    if n_native:
        # incidence vector: each native pair contributes +1 to both endpoints
        pair_ends = np.concatenate([native_pairs[:, 0], native_pairs[:, 1]])
        chunk = 500
        for s in range(0, n_frames, chunk):
            e = min(s + chunk, n_frames)
            dm_nm = md.compute_contacts(traj[s:e], contacts=native_pairs, scheme="closest-heavy", periodic=False, ignore_nonprotein=True)[0]
            present = dm_nm.astype(np.float32) * 10.0 <= CONTACT_CUTOFF_A
            # accumulate per frame/residue
            for k, (i, j) in enumerate(native_pairs):
                counts[s:e, i] += present[:, k]
                counts[s:e, j] += present[:, k]
            global_frac[s:e] = present.mean(axis=1)
    c_ref = np.zeros(n_res, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(n_res):
            c_ref[i] = float(np.median(counts[baseline_sub, i]))
        retention = counts.astype(np.float32) / c_ref[None, :]
    retention[:, c_ref == 0] = np.nan

    # --- SASA (A^2), chunks ---
    sasa_nm2 = np.empty((n_frames, n_res), dtype=np.float32)
    for s in range(0, n_frames, 500):
        e = min(s + 500, n_frames)
        sasa_nm2[s:e] = md.shrake_rupley(traj[s:e], mode="residue", n_sphere_points=SASA_POINTS).astype(np.float32)
    sasa_A2 = sasa_nm2 * 100.0
    maxasa = np.array([MAX_ASA.get(r, np.nan) for r in resnames], dtype=np.float32)
    rsa = sasa_A2 / maxasa[None, :]
    sasa_base_median = np.nanmedian(sasa_A2[baseline_all], axis=0).astype(np.float32)
    rsa_base_median = np.nanmedian(rsa[baseline_all], axis=0).astype(np.float32)
    delta_rsa = rsa - rsa_base_median[None, :]

    # --- global geometry ---
    rg_A = md.compute_rg(traj).astype(np.float32) * 10.0
    rmsd_A = md.rmsd(traj, traj, frame=0, atom_indices=ca_idx, precentered=False).astype(np.float32) * 10.0
    ca = traj.xyz[:, ca_idx, :].astype(np.float64)  # nm
    mean_all = ca.mean(axis=0)
    rmsf_ca_all_A = (np.sqrt(np.mean(np.sum((ca - mean_all) ** 2, axis=2), axis=0)) * 10.0).astype(np.float32)
    mean_base = ca[baseline_all].mean(axis=0)
    rmsf_ca_base_A = (np.sqrt(np.mean(np.sum((ca[baseline_all] - mean_base) ** 2, axis=2), axis=0)) * 10.0).astype(np.float32)

    # --- save ---
    np.savez_compressed(
        out_file,
        times_ps=times_ps, residue_names=np.array(resnames, dtype="<U5"), resids=np.array(resids, dtype=np.int32),
        native_pairs=native_pairs, counts=counts, c_ref=c_ref, retention=retention.astype(np.float32),
        global_native_fraction=global_frac,
        sasa_A2=sasa_A2, rsa=rsa.astype(np.float32), delta_rsa=delta_rsa.astype(np.float32),
        sasa_base_median=sasa_base_median, rsa_base_median=rsa_base_median,
        rg_A=rg_A, rmsd_A=rmsd_A, rmsf_ca_all_A=rmsf_ca_all_A, rmsf_ca_base_A=rmsf_ca_base_A,
        baseline_all=baseline_all, baseline_sub=baseline_sub, analysis_mask=analysis_mask,
    )
    qc = {
        "chain": chain, "replica": rep, "n_atoms": n_atoms, "n_residues": n_res, "heavy_atoms": len(heavy),
        "heavy_atoms_per_residue_min": int(min(heavy_per_res)), "heavy_atoms_per_residue_max": int(max(heavy_per_res)),
        "n_frames": n_frames, "dt_ps_median": dt, "time_first_ps": float(times_ps[0]), "time_last_ps": float(times_ps[-1]),
        "n_baseline_all": int(baseline_all.sum()), "n_baseline_subgrid": int(len(baseline_sub)),
        "n_analysis_frames": int(analysis_mask.sum()), "n_nonlocal_pairs_total": int(len(pairs_all)),
        "n_native_nonlocal_pairs": n_native,
        "residues_with_zero_native_contacts": [int(resids[i]) for i in range(n_res) if c_ref[i] == 0],
        "global_native_fraction_baseline_median": float(np.median(global_frac[baseline_all])),
        "global_native_fraction_min_analysis": float(global_frac[analysis_mask].min()),
        "rg_A_mean_baseline": float(np.nanmean(rg_A[baseline_all])),
        "rg_A_mean_analysis": float(np.nanmean(rg_A[analysis_mask])),
        "rmsd_A_max_analysis": float(np.nanmax(rmsd_A[analysis_mask])),
        "rmsd_A_median_analysis": float(np.nanmedian(rmsd_A[analysis_mask])),
        "sasa_base_median_total_A2": float(np.nansum(sasa_base_median)),
        "unknown_residue_types": unknown,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT / f"{chain}_R{rep}.qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(json.dumps(qc, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
