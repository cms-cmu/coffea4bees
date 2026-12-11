# Hemisphere Mixing

## Physics Motivation

Hemisphere mixing is a data-driven technique to create synthetic background samples for the HH → 4b analysis.

The dominant 4b background comes from QCD multi-jet production, primarily through 2 → 2 gluon scattering, where the two "hemispheres" (separated by the plane perpendicular to the thrust axis) fragment essentially independently. In contrast, **HH → 4b signal** events have correlated di-jet mass peaks across both hemispheres.

1. **Build a hemisphere library**: Split background events into hemispheres and store them with kinematic summary variables.
2. **Mix hemispheres**: Replace each hemisphere of a 3-tag event with its nearest-neighbor match from the library.
3. **Result**: Preserves single-hemisphere kinematics (jet $p_T$, $\eta$, multiplicity) and overall background kinematics while breaking inter-hemisphere correlations, suppressing HH → 4b signal.

### Hemisphere Matching Algorithm

Nearest-neighbor lookup uses k-d trees with Euclidean distance within the same **jet multiplicity bin** in 4D summary space:

| Variable | Description |
| :--- | :--- |
| `pz` | Combined $p_z$ of all jets in the hemisphere |
| `sumPt_T` | Combined $p_T$ projection **parallel** to the thrust axis |
| `sumPt_T_minor` | Combined $p_T$ projection **perpendicular** to the thrust axis |
| `combinedMass` | Combined invariant mass of all jets in the hemisphere |

---

## Implementation

### Step 1: Build the Hemisphere Library

- **Processor**: [processor_make_hemi_library.py](../analysis/processors/processor_make_hemi_library.py)
- **Workflow**: Step M.1 of [Snakefile_MakeMixedData.smk](../workflows/Snakefile_MakeMixedData.smk) (config [mixeddata_run3.yml](../workflows/config/mixeddata_run3.yml))
- **Config**: [make_hemi_library_4b.yml](../analysis/metadata/make_hemi_library_4b.yml)

Applies event selection (lumimask, noise filters, HLT, jet multiplicity), selects `fourTag` events, optionally subtracts $t\bar{t}$ using FvT weights (`subtract_ttbar_with_weights`), splits events via `split_events_into_hemispheres()` in [mixing_helpers.py](mixing_helpers.py), and writes ROOT files (`{base_path}/{dataset}/hemisphereLib_{chunk_uuid}_{start}_{stop}.root`).

```bash
bin/roast submit <mixeddata_roast_id> --step MakeMixedData --targets all_M1
```

### Step 2: Mix Hemispheres (Create Synthetic Data)

- **Processor**: [make_mixed_data.py](../skimmer/processor/make_mixed_data.py) (`HemiMixer`)
- **Workflow**: Step M.2 of [Snakefile_MakeMixedData.smk](../workflows/Snakefile_MakeMixedData.smk)
- **Config**: [mixeddata_Run3.yml](../skimmer/metadata/mixeddata_Run3.yml)

Loads the hemisphere library and builds k-d trees, selects **3-tag events**, optionally subtracts $t\bar{t}$ using FvT weights, applies JCM pseudo-tag weights, splits events into pos/neg hemispheres, matches each hemisphere via k-d tree search, and writes mixed PicoAODs with new jets and match metadata.

```bash
bin/roast submit <mixeddata_roast_id> --step MakeMixedData --targets all_M2
```

---

## Boost-Corrected Matching (Optional Mode)

Standard 4D matching penalizes hemispheres with different lab-frame $p_z$ even when their transverse structure is identical. Boost-corrected matching:

1. **Matches on 3 transverse variables**: `sumPt_T`, `sumPt_T_minor`, `combinedMass`.
2. **Applies a post-match Lorentz boost along $z$** to the matched hemisphere's jets so the combined $p_z$ matches the target ($\Delta y = y_{\text{target}} - y_{\text{match}}$, $\beta_z = \tanh(\Delta y)$).

Enable in [mixeddata_Run3.yml](../skimmer/metadata/mixeddata_Run3.yml):
```yaml
use_boost_corrected_matching: True   # default: False
```

---

## Top-K Neighbor Matching with Rank Selection (Optional Mode)

Implemented in `replace_hemis_topk_kdTrees` in [mixing_helpers.py](mixing_helpers.py), addressing two limitations of $k=1$ matching:
1. **Same-source-event collisions**: When pos and neg hemispheres match the same 4-tag library event, inter-hemisphere correlations are restored.
2. **Dataset expansion**: Choosing different per-side ranks `[rp, rn]` yields up to $K^2$ distinct pseudo-events per 3-tag input event.

| Knob | Meaning |
| :--- | :--- |
| `k_neighbors` ($K$) | Query top-$K$ neighbors instead of 1 (e.g. `10` for collision retry). |
| `default_rank` | `int` $R$ (same rank for both sides) or `[rp, rn]` (per-side ranks), with $0 \le r < K$. `[0, 1]` and `[1, 0]` are distinct events. |
| `collision_mode` | Policy when pos/neg collide on library source event: `ignore`, `drop`, or `retry` (rank-walk to smallest `pos_dist + neg_dist` non-colliding pair with $r_p \ge r_{p,\text{default}}$, $r_n \ge r_{n,\text{default}}$). |

Chosen ranks are stored as `posHemiNew_match_rank` and `negHemiNew_match_rank`.

Enable in [mixeddata_Run3.yml](../skimmer/metadata/mixeddata_Run3.yml):
```yaml
config:
  use_topk_matching: True   # default: False (legacy replace_hemis_load_kdTrees drops collisions)
  k_neighbors: 10
  collision_mode: retry     # ignore | drop | retry
  default_rank: 0           # int or [rp, rn]
```

`use_topk_matching` is independent of `use_boost_corrected_matching` — both can be enabled together.

> **Agents:** Run hemisphere-mixing steps on `cmslpc` via `bin/roast` (`Snakefile_MakeMixedData.smk`). Never run full skims or mixing processors locally.
