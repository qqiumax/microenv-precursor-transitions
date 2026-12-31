# microenv-precursor-transitions — S3 methods and preregistered analysis plan

> Version: 2027-01-01 v1.1 (Asia/Shanghai). v1.0 was written before any pilot trajectory was opened or analyzed. G2 freezes this file. Changes after G2 require `rcp lock --update --reason "..."` and must be reported as deviations, not silently edited.
>
> **Pre-G2 pilot calibration note (v1.0 → v1.1, before lock).** During the S4 smoke test, only the flexible sentinel `4xo1_A` was inspected. It showed global conformational drift: baseline-median native-contact fraction ~0.91, falling to ~0.60–0.70 in R1/R3 with Cα RMSD rising to 6–8 Å; per-frame contact-loss criteria became widespread across up to half the protein rather than a local patch. This is a failure of the sentinel/global-exclusion criterion, not a test of H1. Before any stable pilot protein was opened or any SLAE trajectory embedding was extracted, we therefore (i) tightened the global-perturbation exclusion to native-contact fraction ≥90% of that replica's baseline median **and** Cα RMSD ≤3.0 Å from the starting reference; (ii) capped a local patch at ≤20% of residues (and ≥3); and (iii) invoked the prespecified flexibility expansion to add `1utg_A` (uteroglobin, 70 aa, helical-rich, 1.34 Å, metadata RMSF 1.74 Å, from the same candidate frame) as a replacement flexible sentinel. `4xo1_A` remains in the pilot as a prespecified failed sentinel and is reported separately; its global-drift frames/events are not counted as primary local openings. No opening-contact/SASA/persistence threshold was loosened, and no SLAE signal had been inspected at the time of this amendment.
>
> This plan is a **feasibility-first pilot plus conditional confirmatory expansion**. The three pilot chains are sentinel systems for testing whether events and a signal exist; they are not a prevalence sample and cannot by themselves establish a generalizable mechanism.

## 0. Data channel, compute staging and resources

| Channel | Form | Share of this project | Who does it |
|---|---|---|---|
| T0 | Pure computation on public ATLAS trajectories + public pretrained encoders (SLAE, ENSEMBITS) | 100% of the primary test | Local machine, RTX 3060 Laptop 6GB + CPU |
| T1/T2/T3 | Wet-lab / outsourcing | 0% | None; no ethics, IRB, wet-lab safety review or service contract needed |
| Conditional MD "experiment" | New targeted MD perturbation, only after a reproducible T0 statistical signal passes all frozen controls | Separate post-signal arm; not part of the primary T0 endpoint and not run now | Local GPU; user has confirmed MD is available but explicitly gated |

- **Why T0 only for the primary test:** the question is computed from existing all-atom ATLAS trajectories and a public local-environment encoder. Adding wet-lab or new MD before observing a signal would raise cost and risk without necessity. No T1/T2/T3 work is planned.
- **New MD gate:** no new MD simulation is launched until the T0 signal gate in §7 is met. If and only if it is met, a targeted perturbation arm (predicted transition initiator vs matched non-initiator, with direction and negative control fixed before simulation) will be designed as a separate confirmatory test. Its resource estimate will be approved before compute. A negative/inconclusive T0 result is reported as such; MD cannot be used to rescue an absent statistical signal.
- **Hardware/software:** Python 3.12.10; system torch 2.7.1+cu118, CUDA available. To avoid altering the system environment, SLAE inference runs in an isolated venv reusing system torch, with venv-local numpy 1.26.4 / compatible scipy and pandas. Trajectory analysis uses MDAnalysis 2.11 / mdtraj / biotite / numpy / scipy on CPU. Pulled source archives, checkpoints and raw data live under `tools/` and `04-data/raw/` and are not committed to Git.
- **Encoders:** SLAE public inference release v0.1, Apache-2.0, checkpoint `autoencoder.ckpt` (base), with `autoencoder_pdb.ckpt` as a prespecified sensitivity check. ENSEMBITS reported checkpoint `bioemu_cath_misato_lam10` as an order-invariant comparator. Exact file hashes and commits are written to `04-data/README.md` and `.rcp/manifest.json` in S4.

## 1. Pilot panel and data selection

ATLAS v2 metadata (`2024_11_18_ATLAS_info.tsv`, 1,938 entries) was downloaded on 2027-01-01 before any trajectory inspection. The candidate frame for a small, globular, single-domain pilot was fixed as:

1. length 60–150 residues;
2. X-ray resolution ≤ 2.0 Å;
3. single ECOD domain in metadata;
4. `no_contact = True` (no protein-chain, ligand, ion or nucleotide contact annotated in metadata);
5. metadata mean RMSF ≤ 2.5 Å.

This frame contained 38 entries (16 helical-rich, 1 sheet-rich, 9 mixed, 12 other). From it we chose a **three-chain sentinel panel spanning folded secondary-structure classes and the metadata flexibility range**:

| Pilot chain | Protein (organism) | Length | Sec. class (α/β/coil %) | Resolution (Å) | Metadata avg RMSF (Å) | Pilot role |
|---|---|---:|---|---:|---:|---|
| `4xo1_A` | Protein GnsA (E. coli) | 60 | mixed (45/40/15) | 1.802 | 2.31 | initial flexible mixed sentinel; failed global-stability QC in S4 smoke test, reported separately |
| `3mx7_A` | Fas apoptotic inhibitory molecule 1 (H. sapiens) | 90 | sheet-rich (0/66/34) | 1.760 | 0.80 | rigid β-sheet sentinel |
| `2qev_A` | D7-related 4 protein (A. gambiae) | 145 | helical-rich (62/1/37) | 1.998 | 0.99 | intermediate helical sentinel |
| `1utg_A` | Uteroglobin (O. cuniculus) | 70 | helical-rich (70/0/30) | 1.340 | 1.74 | replacement flexible helical sentinel added by the pre-G2 flexibility expansion |

Selection file: `04-data/raw/atlas/metadata/pilot_selected.txt`. Supplemental metadata frame log is `pilot_candidate_frame.csv`. The final flexible mixed sentinel `4xo1_A` was deliberately chosen as the most flexible **well-structured** mixed candidate in the frame (85% helix+sheet, metadata avg RMSF 2.31 Å); the only mixed candidate with higher metadata RMSF is `2yzt_A` (2.43 Å) but it is 57% coil. This is a feasibility sentinel choice made on metadata only, before trajectories. The panel does not estimate population prevalence and will not be pooled silently with a later random/stratified confirmatory set.

Each usable pilot chain contributes its **three independent 100 ns ATLAS replicates** (3 chains × 3 = 9 usable trajectories: `3mx7_A`, `2qev_A`, `1utg_A`; the failed sentinel `4xo1_A` additionally has three trajectories kept for QC/illustration only). Primary raw archives are the ATLAS `protein` trajectory archives, which contain the protein coordinates needed for SLAE/local structural descriptors. Full-solvent `total` archives (~2–2.7 GB per chain) are not downloaded for the primary test; water occupancy/coordination is an optional later descriptor only if needed. Metadata-only `analysis` archives may be downloaded for cross-checking precomputed RMSF but are not primary inputs.

## 2. Units, time grid, reference and preprocessing (fixed)

- **Replicate = trajectory** (three independent velocity-seeded ATLAS runs per chain). Frames within a trajectory are repeated measurements, never independent replicates. Residues within a protein and events within a trajectory are also clustered. The independent experimental unit for cross-protein generalization is the **protein chain**; for temporal reproducibility, agreement is evaluated across its three independent replicates.
- **Frame grid:** use actual timestamps stored in the trajectory; expected 10 ps saving for 100 ns. Do not reinterpret timestamps. Record actual frame count and dt per replica (may be 10,000 or 10,001 frames depending on whether frame 0 is included). If dt is not 10 ps or a replica is incomplete, log it; do not resample silently. Analysis uses a uniform 10 ps grid after confirming.
- **Equilibration/baseline and reference window:** discard the first 1 ns (frames with t < 1.0 ns). Define the per-replica **baseline/reference window as [1, 10) ns**. For each residue i, the reference SLAE embedding `z_i,ref` is the elementwise mean of SLAE embeddings over that window on a prespecified 100 ps subgrid (every 10th saved frame, ~90 frames). Baseline scale is the robust spread of distance-to-reference over the same subgrid. Conventional native contacts and physical reference values use the same [1,10) ns baseline. **Opening/event detection and all inferential windows start at t = 10 ns** and run to trajectory end. Events before 10 ns are not analyzed in the primary endpoint (they remain available for descriptive reporting only).
- **Residue identity:** map by author residue index and chain ID, verify against SEQRES/PDB topology and ATLAS metadata length; never join by row position. Report missing atoms/residues before analysis. Residues lacking required backbone/side-chain atoms for a descriptor are flagged; no imputation of coordinates. If >5% of residues in a chain have missing required atoms in >10% of frames, that chain fails QC for primary analysis and is reported.
- **Global reference alignment:** for RMSF/global RMSD, rigid-body align Cα atoms of the baseline reference core (residues with complete Cα in baseline) using Kabsch; for per-residue local descriptors, use the native reference structure/baseline averages rather than superposed instantaneous coordinates where appropriate. SLAE operates on raw all-atom coordinates and is SE(3)-equivariant; no alignment is applied to its input.
- **Do not randomly split frames.** All three replicas of a protein stay together in any train/test split. Cross-validation, if later used for a predictive feature model, is grouped by protein family/fold with whole proteins held out.

## 3. Conventional structural event definition (independent of SLAE/ENSEMBITS)

All structural descriptors are computed from coordinates only; no learned embedding enters their definition.

### 3.1 Descriptors (per residue i, per saved frame t)

| Descriptor | Operational definition | Role |
|---|---|---|
| Native nonlocal contact count `c_i(t)` | Number of residue pairs (i,j) with \|i−j\| ≥ 4 whose minimum heavy-atom distance is ≤ 4.5 Å in the native/reference state (pair present in ≥ 50% of baseline subgrid frames), and whose distance at time t is ≤ 4.5 Å. Native contacts are defined within a replica's own reference baseline. | Primary contact-loss criterion |
| Relative contact retention `r_i(t)` | `c_i(t) / c_i,ref`, where `c_i,ref` is the median baseline count for residue i; residues with zero baseline contacts cannot be contact-loss seeds. | Opening criterion |
| Relative SASA `SASA_i(t)` | Per-residue solvent-accessible surface area (Shrake–Rupley, probe 1.4 Å, heavy atoms) normalized by residue-type maximal ASA; change relative to baseline median `ΔSASA_i(t)`. | Corroboration / physical control |
| Backbone hydrogen bonds | DSSP-style backbone N–H···O=C hydrogen bonds per residue/frame (or equivalent geometric criterion if DSSP binary unavailable; documented before running). | Corroboration / physical control |
| Secondary structure (DSSP) | Per-residue DSSP state (helix/sheet/coil). | Confirmation/description; not mandatory for opening |
| Relative SASA/contact density/RMSF | Baseline mean RMSF, SASA, contact density. | Confounders/baselines |
| Side-chain rotamers / water coordination | χ1 rotamer state; water coordination only when full-solvent trajectories exist. | Secondary physical characterization; not primary event criterion |
| Radius of gyration / global native-contact fraction | Global compactness and overall native contact retention. | Exclude global unfolding |

### 3.2 Candidate local opening event

A candidate frame is **contact-opening** when a connected patch P of ≥3 residues in the native nonlocal-contact graph satisfies:

1. **Contact loss:** each seed residue shows ≥30% reduction in native nonlocal contacts versus its baseline reference, i.e. `r_i(t) ≤ 0.70`; and the patch-mean reduction is also ≥30%.
2. **Corroboration:** the patch shows either a substantial exposure increase (patch-mean `ΔSASA ≥ 0.10` relative to baseline, i.e. +10 percentage points of residue-type-normalized SASA) **or** loss of backbone hydrogen-bond occupancy (patch-mean native backbone H-bond occupancy drops by ≥1 bond or to <0.5 of baseline). These numerical cutoffs are starting thresholds, not biological constants.
3. **Persistence:** conditions 1–2 hold for at least **5 consecutive saved frames** (≈50 ps at 10 ps saving). Short dips below are not events.
4. **Local, not global:** exclude frames where the protein is globally perturbed, operationally relative global native-contact fraction `g(t)/median_baseline(g) < 0.90` or Cα RMSD from the starting reference structure > 3.0 Å. A local patch is capped at ≤20% of residues (floor(0.20×N); at least 3). Global-drift trajectories are reported separately and never counted as local opening. If global perturbation occurs within ±0.5 ns of an event, the event is flagged `global_confounded=1` and excluded from primary event analysis.
5. **Not terminal/artifactual:** frames within the first/last 0.5 ns of trajectory or with missing coordinates are not allowed to start/end events. Events still open at the end are right-censored and flagged.

**Onset `t_open(e)`** = first frame of the qualifying sustained run (after the 5-frame persistence is confirmed). **Patch `P_e`** = union of residues in the connected patch over that run; **duration** = elapsed time in the run. Runs are merged if they belong to the same connected patch and are separated by <10 frames (100 ps) above threshold; they are distinct events if separation is ≥10 frames or the patch changes by >50% of residues. Contact graph uses native nonlocal contact edges (|i−j|≥4) among patch residues; sequence-adjacent residues are not automatically graph-connected. Report patch size, residue list, seed properties, global QC flags.

These thresholds are frozen after the pilot and before any held-out evaluation. If pilot yields almost no events, **do not lower thresholds until everything becomes an opening event**; treat scarcity as a result about 300 K/100 ns sampling and use the prespecified contingency in §7.

### 3.3 Physical descriptor timing (to show whether SLAE adds anything beyond ordinary structure)

For each residue in an event patch and matched control, define first-sustained-change times using the same rule for conventional descriptors where applicable:
- contact-retention onset: first frame when `r_i` falls below 0.80 and stays below until opening onset (a graded sub-threshold contact change);
- SASA onset: first frame when `ΔSASA_i` exceeds its baseline 95th percentile plus persists 5 frames;
- backbone H-bond loss onset: first frame when native H-bond occupancy drops to <0.5 baseline persistently;
- RMSF/local flexibility is a baseline property, not a time-series onset.

These timing measures test the strongest confound: **SLAE embedding displacement may simply be an early continuous proxy for the same contact/SASA change** (SLAE authors report R²=0.55 with contact/SASA variability). We will compare SLAE precursor onset against these physical onsets and report the lead/lag explicitly. A claim that SLAE captures a distinct pre-opening microenvironment requires its displacement shift not to be merely simultaneous with/redundant to contact/SASA/H-bond change, and must survive conditioning on baseline flexibility.

## 4. SLAE microenvironment readout and precursor definition

- **Encoder:** SLAE pretrained autoencoder in evaluation mode; primary checkpoint `autoencoder.ckpt` (base), sensitivity checkpoint `autoencoder_pdb.ckpt` (PDB fine-tuned). Input all-atom coordinates in atom37/full-atom featurizer with radius 8.0 Å as released; per-residue embedding `z_i(t) ∈ R^128`. Use encoder only; no decoder-based generative interpolation is primary evidence. Record GPU/CPU, torch/SLAE versions, per-frame runtime and peak VRAM.
- **Frames encoded:** (i) reference baseline subgrid [1,10) ns every 100 ps; (ii) every primary opening event window `[t_open − 1.0 ns, t_open + 0.5 ns]` at every saved 10 ps frame; (iii) matched non-opening control windows (§5) at every saved 10 ps frame. If the number of events is large, encode all primary events of the pilot; no outcome-based selection. If runtime makes 10 ps encoding impossible, the prespecified fallback is every 2nd saved frame (20 ps) for both event and control windows; any further coarsening requires recording a deviation before analysis. Physical descriptors always remain on the full 10 ps grid.
- **Reference embedding and baseline normalization:** `z_i,ref` = baseline mean as above. Raw continuous displacement `D_i(t) = ||z_i(t) − z_i,ref||_2` (Euclidean). To remove residue-specific scale and embedding norm, primary scalar is the **baseline-normalized displacement** `d_i(t) = ||z_i(t) − z_i,ref||_2 / s_i,ref`, where `s_i,ref` is the robust scale (median absolute deviation of `D_i` over baseline subgrid, scaled to σ-equivalent 1.4826; if zero use baseline standard deviation; document). Raw `D_i(t)` and cosine/standardized variants are sensitivity analyses. This is a within-residue, within-replica baseline normalization; no cross-protein pooling of raw embedding distances.
- **Discrete tokens:** SLAE is not a tokenizer; no new VQ-VAE and no codebook training in the primary pilot. If later descriptive clustering of displacements is done, K∈{16,32,64} is trained on training proteins only and reported only as a secondary/sensitivity result. Primary evidence is continuous `d_i(t)`; a result that exists only for a particular K or only as a token-frequency change is not primary support.
- **Precursor transition at residue i:** scan the pre-opening window `[t_open − 1.0 ns, t_open)` on the SLAE grid. A residue is **precursor-positive** if `d_i(t)` exceeds a baseline-derived threshold and stays above it for at least 5 consecutive SLAE samples (50 ps at 10 ps grid; 100 ps at 20 ps fallback), with threshold `θ_i = median_baseline(d_i) + 3 × MAD_baseline(d_i)` (MAD-scaled; if MAD=0, use mean + 3 SD; if both zero, threshold=baseline max). First frame of the first qualifying sustained excursion is `τ_i`. This is deliberately simple and fixed. Sensitivity thresholds k∈{2,3,4} and persistence m∈{3,5,10} are reported but the primary is k=3, m=5. A precursor-positive residue must still be structurally pre-opening at `τ_i`: it belongs to an opening patch whose opening onset is later (`τ_i < t_open`) and at `τ_i` patch-mean contact retention is >0.70 (i.e., the opening criterion is not yet met). DSSP status at `τ_i` is reported; secondary-structure loss is not required for a precursor label because loops can open without helix/sheet conversion.
- **Definition of "distinct microenvironment precursor state":** a patch-level precursor is present for event e when at least two residues in `P_e` (or a majority of a prespecified connected subpatch of ≥3 residues) are precursor-positive before `t_open`. The exact number of precursor-positive residues, `τ_i` distribution and patch coverage are reported. Merely crossing θ at isolated frames is not a precursor.

## 5. Controls and null models (fixed)

| Control | Operationalization | What it removes |
|---|---|---|
| **Matched non-opening windows (primary control)** | For each primary event e (patch P_e, window length 1.5 ns), sample time-matched control windows from the same protein/replica at ≥2 ns from any primary event, with the same patch residues P_e and same window geometry `[t_start−1.0, t_start+0.5]`; sample 5 matched controls per event with fixed seed 20270101, stratify by baseline 100 ps-block position to approximate drift. Controls must have no opening event in P_e during `[t_start−1.5, t_start+0.5]` and must pass the same global-perturbation criterion (`g/g_baseline ≥0.90`, RMSD ≤3.0 Å). | Time/trend, residue-specific embedding scale, autocorrelation, global drift |
| **Matched non-opening residues** | Within the same event windows, residues outside P_e matched on baseline RMSF/SASA/contact density. | Local flexibility/exposure composition |
| **Circular temporal shift (Null 1)** | Circularly shift each residue's event-window `d_i(t)` sequence independently by a random offset within pre-window, recomputing precursor calls; 2,000 shifts. Preserves each residue's marginal distribution/autocorrelation but destroys cross-residue timing. | Coordinated timing/order |
| **Time reversal (Null 3)** | Reverse time ordering of each trajectory window and rerun precursor/lead-lag detection. | Genuine directionality vs monotone drift/relaxation |
| **Contact-network randomization (Null 2)** | Degree-preserving random rewiring of the native residue contact graph; recompute whether precursor-positive residues/patch connect through native topology; 2,000 rewirings. | Actual protein topology vs generic degree effects |
| **Static/order-invariant baselines** | (a) RMSF alone; (b) mean relative SASA + contact density; (c) H-bond/secondary-structure statistics; (d) static SLAE embeddings (e.g., baseline mean or window mean, no time order); (e) ENSEMBITS order-invariant ensemble tokens for same windows; (f) conventional transition counts without learned embeddings. | Incremental value of chronological microenvironment features beyond known baselines |
| **Representation negative control** | Same analysis using SLAE checkpoint variants, raw vs normalized displacement, alternative thresholds K/m, and ENSEMBITS tokens (backbone-only order-invariant). | Encoder/threshold artifact |

Circular shift must be applied to the actual embedding/displacement series, not to scalar event labels only. For each null, report empirical two-sided p as `(1 + #|null|≥|observed|)/(1+B)` and effect relative to null. Do not report causal language from mere lead–lag: positive results support temporal organization; causal propagation requires post-signal perturbation/MD arm.

## 6. Primary, secondary and exploratory endpoints

### 6.1 Primary endpoint (single, event-centered)

**P1 — Pre-opening microenvironment displacement elevation and precursor reproducibility.**
For each primary opening event e with patch P_e and pre-opening window `W_pre = [t_open−0.5 ns, t_open)` on the SLAE grid:
- compute event-level standardized effect: mean baseline-normalized displacement `d_i(t)` over `W_pre` for residues in P_e, contrasted with the same residues/window relative to matched control windows. Primary effect size is the standardized mean difference (Hedges' g or paired rank-biserial; prespecify paired-difference `d_z = mean(diff)/SD(diff)` across event-event matched-control window pairs) with 95% CI by protein/replica-clustered bootstrap.
- **Replica-level precursor call:** an event's patch is called replica-supported if at least 2 residues in P_e are precursor-positive by §4 and the patch-mean displacement elevation over matched controls is in the positive direction. Recurrence requires the same residue patch (≥50% overlap) to have a primary event with the positive direction in ≥2 of 3 independent replicates.
- **Test:** primary family has one endpoint P1 tested two-sided at α=0.05 using a permutation/randomization distribution at the trajectory level (event–control label swapping within protein/replica blocks; 10,000 permutations) or, if events are too few for permutation, exact sign/randomization where possible plus bootstrap CI. Because events within a protein are clustered, the primary inferential unit is the **protein-level direction/standardized effect** (three pilot proteins); event-level estimates are descriptive if pilot is underpowered. For a confirmatory expansion, protein is the independent unit and mixed-effects model with random intercept for protein family/replicate is the primary model.
- **Success criterion for P1 in the pilot:** (i) pooled positive event-level elevation with 95% CI excluding 0, (ii) same positive direction in at least two independent proteins, (iii) at least one recurrent patch/precursor pattern present in ≥2/3 replicates of those proteins, and (iv) signal is not materially attenuated after adjusting for concurrent contact-retention/SASA/H-bond changes and baseline RMSF. All four are needed to call pilot "signal present"; otherwise report negative/inconclusive. This is intentionally strict; a pooled p<0.05 driven by one protein is hypothesis-generating only.

### 6.2 Secondary endpoints (reported, multiplicity-controlled/clearly labeled)

- **S1 — Incremental information over conventional descriptors:** compare P1 effect after regressing out/stratifying by baseline RMSF, SASA, contact density, and concurrent contact-change rate; report partial effect and whether SLAE precursor onset precedes physical descriptor onsets (§3.3). Primary claim fails if effect is entirely explained by these.
- **S2 — Temporal lead of microenvironment change before opening onset:** distribution of `τ_i` and of event-level first precursor time relative to `t_open`; report median lag (ns), fraction of events with precursor in `[t_open−1ns,t_open)`, and sensitivity to window length (0.5, 1.0, 2.0 ns).
- **S3 — Replica concordance:** for patches with events in ≥2 replicates, compare per-residue precursor positivity (Jaccard/overlap), direction of displacement, and Spearman/concordance of `τ_i` ordering. Report with CI; n=3 replicas small.
- **S4 — Spatial organization / directed transition graph:** for events with ≥3 precursor-positive residues, compute pairwise lead `L_ij=τ_j−τ_i`; test whether positive-lag pairs are enriched along native contact edges vs degree-preserving randomized networks and time-reversed/circular-shifted series. Graph metrics: in/out degree, lag, path length along native contacts, propagation radius (graph distance), synchronization (variance of τ within patch), transition entropy of displacement states only as descriptive. Because pilot has very few events, S4 is exploratory/hypothesis-generating unless enough events accrue; any confirmatory test is in the expanded frozen set.
- **S5 — Order-invariant/static baselines:** compare P1/S4 effect to static SLAE embeddings, RMSF/SASA/contact baselines and ENSEMBITS tokens; report incremental variance explained/AUC only with grouped CV at protein level. If temporal model does not outperform/otherwise explain beyond ensemble-only order-invariant representation, H1/H2 main claim not supported.
- **S6 — H3 mHDX energy-landscape link (deferred, separate):** only after ATLAS–mHDX sequence/structure overlap audit; not part of G2 primary endpoint and not needed to pass pilot. Domain-level metrics from source plan (median ΔG_open, lower-tail, IQR, distribution entropy, ΔG_unfold) will be locked in a separate amendment if overlap is adequate; static/global-stability baselines and family random effects required. No residue-specific mHDX claim for non-NMR domains.

### 6.3 Exploratory analyses (hypothesis-generating only)
- Discrete displacement clustering/K sensitivity (K=16/32/64); transition entropy; water coordination if full-solvent archives are later added; mdCATH/DynoDB comparisons; per-residue feature importance; rotamer-state characterization of precursor clusters (physical descriptors after clusters, not used to define them). All labeled exploratory, no confirmatory p-value claims without a new frozen plan.

## 7. Go / no-go and escalation rules (pilot)

**Event feasibility (after physical event catalogue, before SLAE signal claims):**
- **Green (proceed to SLAE event-window analysis):** ≥10 primary local-opening events total across ≥2 proteins; usable SLAE encoding feasible within local runtime/VRAM; at least some patches recur across replicates. Underpowered for medium effects; results descriptive/effect sizes with CIs.
- **Amber (limited):** 3–9 events total or events in only one protein. Run descriptive SLAE only; do not claim mechanism. Expand to the prespecified high-flexibility stratum of the candidate frame (`avg_RMSF ≥ 1.5 Å`, 8 chains: 1utg_A, 6jv8_A, 1qw2_A, 1u6t_A, 4xo1_A, 1ng6_A, 2yzt_A plus any other frame member meeting criterion) with the same frozen event/SLAE definitions, or report scarcity as the result. `4xo1_A` is already excluded for global drift; `1utg_A` is its replacement under this rule.
- **Red (stop primary ATLAS 300 K line):** <3 usable events total. Do **not** lower the opening thresholds. Report that 300 K/100 ns pilot trajectories do not sample enough local openings for this design. `mdCATH` thermal-accelerated trajectories or a different question would be a separately stopped/changed scope, not a rescue of H1 on ATLAS.

**Signal gate (after SLAE windows, before any expansion/MD):**
- **Signal present (continue to powered expansion / design targeted MD):** P1 success criteria (i)–(iv) all met, plus S1 incremental effect persists and S2 shows precursor before opening. Power for expansion is computed from observed standardized effect, shrunk conservatively; target independent protein/event number for 80–90% power. Only >50 independent protein systems (source-plan target) is considered a high-impact cross-protein aim, not a universal threshold.
- **No signal / artifact:** P1 null or explained by contact/SASA/flexibility/static SLAE/ENSEMBITS; or only discrete-token artifact; or direction inconsistent across proteins/replicas. Then H1 is not supported by this test. Report negative/limits, stop or change scope at gate; do not add seeds/endpoints post hoc or chase p-values. New MD is not launched.

## 8. Sample size, power and multiplicity

No pilot/prior estimate of SLAE precursor effect exists; we therefore do not invent an expected effect. The pilot n=3 chains ×3 replicas is a feasibility panel, not a powered confirmatory study. Its event count will determine whether confirmatory expansion is reasonable. A priori sensitivity for a **paired event-level test** (two-sided α=0.05, power=0.80, normal approximation via statsmodels TTestPower 0.15 on the analysis machine) is:

| Independent event pairs m | Minimum detectable paired d_z at 80% power | Power at d_z=0.3 | Power at d_z=0.5 | Power at d_z=0.8 |
|---:|---:|---:|---:|---:|
| 5 | 1.682 | 0.082 | 0.141 | 0.281 |
| 10 | 0.996 | 0.136 | 0.293 | 0.616 |
| 20 | 0.660 | 0.247 | 0.565 | 0.924 |
| 30 | 0.529 | 0.355 | 0.754 | 0.988 |
| 50 | 0.404 | 0.548 | 0.934 | 1.000 |
| 100 | 0.283 | 0.844 | 0.999 | 1.000 |
| 200 | 0.199 | — | — | — |

(Exact power entries computed for all listed m at d_z=0.3/0.5/0.8 via statsmodels TTestPower; MDE column computed for each m.) This table assumes independent event pairs; events within a protein/replicate are correlated, so effective m is smaller: with intraclass correlation ICC and cluster size, design effect `DEFF=1+(m_cluster−1)×ICC`; confirmatory sample size must be inflated accordingly. **At most 20 events, only a large paired effect d_z≳0.66 is detectable at 80%; a medium effect d_z=0.5 has only 56.5% power.** Therefore the pilot cannot rescue a medium/small effect; expansion needs roughly 50–100+ independent events (or corresponding protein-level replication) for medium effects. For protein-level tests the independent n is number of proteins, not number of frames or residues.

**Multiplicity:** one primary endpoint P1 at two-sided α=0.05; no alpha adjustment for P1. Secondary S1–S6 and exploratory analyses are reported with 95% CIs and BH-FDR q-values within each stated family; they do not promote a failed P1. Residue-level tests use BH-FDR across tested residues/patches. Null tests report empirical p with number of permutations. All thresholds (contact 30%, SASA 0.10, persistence 5 frames, threshold k=3, window 1.0 ns, etc.) are frozen in this file at G2; sensitivity analyses are reported but cannot replace the primary endpoint.

**Missing data/outliers:** no imputation of coordinates. Frames/residues failing QC are excluded before analysis and counted. Events overlapping global unfolding excluded from primary per §3.2. Do not winsorize/trim event-level effects; use robust summaries and report all events including outliers. If a replica ends before 100 ns or fails QC, report available length and missingness; primary uses all three replicas only if complete. No post-hoc exclusion of proteins/disulfides.

## 9. Random seed and reproducibility

- Metadata sentinel selection: deterministic rule plus recorded metadata draw; control-window sampling seed `20270101`; bootstrap/permutation RNG seed `20270102`; random rewiring seed `20270103`; NumPy `default_rng`/Python `random.Random` with recorded versions.
- Every analysis script is runnable from `05-analysis/scripts/` with a single command; raw data read-only under `04-data/raw/`; derived tables under `05-analysis/results/`. Primary results are raw intermediate CSV/JSON plus a summary table; figures only after numeric results.
- No result number enters the manuscript before it exists in `05-analysis/results/` and is registered as a claim with evidence path. Changes after lock are logged with `rcp lock --update --reason`.

## 10. Data flow and expected artifacts

1. **S4:** register ATLAS archives/checkpoints/metadata in `manifest`, write `04-data/README.md` with URLs, byte sizes, SHA-256, versions, extraction commands, license (ATLAS CC-BY-NC 4.0; SLAE code Apache-2.0; ENSEMBITS MIT). Verify frame counts, topology/residue mapping, timestamps; write `04-data/derived/qc_frames.csv`.
2. **Physical descriptors:** `05-analysis/scripts/01_qc_descriptors.py` computes baseline contact maps/RMSF/SASA/H-bonds/DSSP; outputs `05-analysis/results/residue_descriptors_*.h5/csv`, `qc_descriptors.json`.
3. **Event detection:** `05-analysis/scripts/02_detect_events.py` → `05-analysis/results/events.csv` (event_id, protein, replica, t_open_ns, duration_ns, patch_residues, seed_residues, criteria values, global_confounded flag, censored flag), `events_summary.json`.
4. **SLAE embedding extraction:** `05-analysis/scripts/03_extract_slae.py` encodes baseline subgrid + event/control windows; outputs compressed arrays `05-analysis/results/embeddings/<protein>_<replica>_<window>.npz` with residue index map and provenance; `slae_runtime_qc.csv` includes per-frame ms/VRAM/checkpoint hash.
5. **Precursor stats:** `05-analysis/scripts/04_precursor_stats.py` → `precursor_residue_table.csv`, `event_control_pairs.csv`, `primary_P1_summary.csv`, `leadlag_times.csv`, `null_distributions.json`.
6. **Sensitivity/baselines:** `05-analysis/scripts/05_sensitivity_baselines.py` → `slae_vs_physical_timing.csv`, `checkpoint_sensitivity.csv`, `threshold_sensitivity.csv`, `ensembits_baseline.csv`, `static_baseline_comparison.csv`.
7. **Synthesis:** `05-analysis/results/pilot_feasibility_summary.json` with go/no-go verdict and exact counts; claims registered only if evidence file exists.

## 11. Anticipated failure modes and how design handles them

- **Token artifact (prior failure):** continuous displacement primary; tokens/K only exploratory; no hand-built circular features. If effect only for K/token threshold, withdrawn.
- **Circularity/collinearity:** opening and physical timing defined independently of SLAE; compare/condition on contact/SASA/H-bond/RMSF; no regression with outcome components as predictors.
- **Pseudoreplication:** frames/residues not independent; replica and protein are the units; event-level CIs clustered; power adjusted for clustering.
- **Sampling/time-scale mismatch:** event scarcity at 300 K/100 ns is measured before SLAE claims; no threshold lowering; mdCATH only as separately labeled thermal-stress question.
- **Representation artifact/OOD:** encoder only; base vs PDB checkpoint sensitivity; OOD unfolded segments not used as primary precursor; restrict pre-opening intact stage; audit pretraining overlap (folded CATH/ESMFold and PDB fine-tune vs ATLAS PDB chains).
- **Global drift masquerading as local opening:** the pre-G2 smoke test on `4xo1_A` showed that a flexible protein can lose native contacts and gain SASA protein-wide, creating thousands of spurious "patches". The tightened relative-global criterion, Cα RMSD cap and ≤20% patch-size cap exclude such global drift. Per-replica counts of global-fail frames and excluded contact-loss components are reported; a protein with <30% of analysis frames passing global QC is declared unstable for the local-opening primary test and reported separately.
- **Causal overreach:** temporal lead/order is reported as temporal organization, not proof of causal propagation. Causal/perturbation language only after targeted MD or independent intervention—and only if signal gate met.
- **Experimental overreach:** mHDX domain-level only; 13 NMR domains small; H3 conditional; no residue mapping claimed from intact mHDX.

## G2 checklist (to sign when this file is frozen)

- [ ] Variables/outcomes/event thresholds fixed before seeing trajectories.
- [ ] Controls/null models and primary endpoint P1 fixed; multiple-comparison policy fixed.
- [ ] Replication unit protein/replica stated; power sensitivity and cluster adjustments stated.
- [ ] Failure/escalation rules stated; MD explicitly gated on signal.
- [ ] Data/encoder availability and runtime confirmed (S4 smoke test).
