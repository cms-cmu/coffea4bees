# ==============================================================================
# coffea4bees/workflows/Snakefile_bkg_syst_C_2_train.smk
#
# Stage C_2: FvT Neural Network Training across 16 Subsamples (GPU on falcon / bridges2)
# ==============================================================================
#
# OVERVIEW & OBJECTIVE:
# Trains 16 independent FvT (Four-versus-Three tag) PyTorch neural networks
# (mix_0..mix_15) for the ttH(bb) background systematics evaluation and computes
# the per-class loaded yields tables.
#
# Each model is trained on a dedicated pseudo-experiment realization to evaluate
# background shape and normalization uncertainties. To ensure strict statistical
# independence and physical accuracy:
#   1. Dedicated JCM: Each training mix_v{m} reweights 3-tag collision data
#      using its OWN dedicated JCM transfer function derived in Stage B_1:
#      output/ttHbb_bkg_syst/bkg_syst_B_1_computeJCM/jetCombinatoricModel_SB_mix_v{m}.yml
#   2. Full 4b Target (`mixeddata_4b:{m}`): Each 4b target contains both the
#      hemisphere-mixed multijet subsample AND the sliced pseudotagged ttbar MC
#      (subsample + PSttbar from Stage A_2 / A_3).
#   3. Full Detector Sample: Contains Data 3b, ttbar MC 4b, and ttbar MC 3b
#      (`--data-source detector mixed --no-detector-4b`), allowing the classifier
#      to separate multijet QCD from ttbar and derive both the multijet reweighting
#      and ttbar fraction simultaneously.
#   4. Yield Reports: Produces HTML and JSON yield summaries (rule yields) for
#      each model to verify data/model class counts and normalization ratios.
#
# NEURAL NETWORK ARCHITECTURE & TRAINING DETAILS:
#   - Framework: PyTorch with HCR (Hierarchical Classifier for Resonances).
#   - Inputs: Jet kinematics (pT, eta, phi, mass, deepJet/PNet b-tag scores),
#     candidate quadjet pairings, and event-level variables.
#   - Training Schedule: FixedStep (20 epochs, cosine LR schedule).
#   - Precision: Pure FP32 (precision: "") to prevent logit-exponentiation normalization drift.
#   - Hardware Allocation: 1 GPU per training instance (SLURM partition: GPU-shared / work).
#
# INPUTS:
#   - Dedicated JCMs: {out_b1}jetCombinatoricModel_SB_mix_v{m}.yml (From B_1)
#   - Detector Inputs: coffea4bees/metadata/datasets/classifier_inputs_ttHbb.json
#   - Mixed Inputs: {out_a3}histAll_ttHbb_mixeddata_v{m}.json (From A_3)
#   - Staged Wfs: {out_c}models/mix_{m}/wfs/train.yml & common.yml
#
# OUTPUTS:
#   - Trained Model Checkpoints: {out_c}models/mix_{m}/model.pt
#   - Completion Tokens: {out_c}models/mix_{m}/train.done
#   - Yield Summaries:   {out_c}models/mix_{m}/yields.html, yields.json
#
# EXECUTION ENVIRONMENT:
#   - Cluster: falcon (GPU partition work/light) or bridges2 (GPU-shared)
#   - Container: /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cmu/barista:classifier_latest
# ==============================================================================

import os

if not workflow.configfiles:
    configfile: "coffea4bees/workflows/config/ttHbb_bkg_syst_Run2.yml"

include: "helpers/bkg_syst_common.smk"

n_models = int(config.get('n_models', config.get('n_subsamples', 16)))
subsample_indices = config.get('subsample_indices', list(range(n_models)))
if isinstance(subsample_indices, str):
    subsample_indices = [int(x) for x in subsample_indices.split()]
elif isinstance(subsample_indices, int):
    subsample_indices = [subsample_indices]
MIX_INDICES = [int(x) for x in subsample_indices]

out_c = f"{out}bkg_syst_C_FvT/"
os.makedirs(out_c, exist_ok=True)

if not globals().get("_BKG_SYST_C_MODEL_CONFIG_INCLUDED", False):
    _BKG_SYST_C_MODEL_CONFIG_INCLUDED = True
    include: "helpers/bkg_syst_c_model_config.smk"

if not globals().get("_CLASSIFIER_WORKFLOW_INCLUDED", False):
    _CLASSIFIER_WORKFLOW_INCLUDED = True
    include: "../../src/classifier/workflow/Snakefile"

pilot_subsample = str(config.get('pilot_subsample', MIX_INDICES[0] if MIX_INDICES else '0'))

# ── Master Target ─────────────────────────────────────────────────────────────
rule all_bkg_syst_C_2:
    default_target: True
    input:
        ([f"{out_c}models/mix_{pilot_subsample}/quality_gate.done"] if (config.get('pilot_gate', True) and not config.get('test', False)) else []),
        expand(f"{out_c}models/mix_{{m}}/train.done", m=MIX_INDICES),
        expand(f"{out_c}models/mix_{{m}}/yields.html", m=MIX_INDICES),
        expand(f"{out_c}models/mix_{{m}}/analyze.done", m=MIX_INDICES),
        expand(f"{out_c}models/mix_{{m}}/gallery.done", m=MIX_INDICES),
        f"{out_c}training_summary.html"

# ── Pilot Gating Dashboard & Quality Gate ─────────────────────────────────────
rule bkg_syst_pilot_summary:
    input:
        train = f"{out_c}models/mix_{pilot_subsample}/train.done",
        yields = f"{out_c}models/mix_{pilot_subsample}/yields.html",
        analyze = f"{out_c}models/mix_{pilot_subsample}/analyze.done",
        gallery = f"{out_c}models/mix_{pilot_subsample}/gallery.done",
    output:
        html = f"{out_c}models/mix_{pilot_subsample}/training_summary.html"
    params:
        models_dir = f"{out_c}models/mix_{pilot_subsample}",
        title = lambda wildcards: f"FvT Pilot (mix_{pilot_subsample}) Training Summary — {config.get('roast_id', config.get('label', 'bkg_syst'))}"
    shell:
        """
        python3 src/classifier/training_summary.py \
            --models-dir {params.models_dir} \
            --output {output.html} \
            --title "{params.title}"
        """

rule bkg_syst_pilot_quality_gate:
    input:
        train = f"{out_c}models/mix_{pilot_subsample}/train.done",
        yields = f"{out_c}models/mix_{pilot_subsample}/yields.html",
        analyze = f"{out_c}models/mix_{pilot_subsample}/analyze.done",
        gallery = f"{out_c}models/mix_{pilot_subsample}/gallery.done",
        summary = f"{out_c}models/mix_{pilot_subsample}/training_summary.html",
    output:
        token = f"{out_c}models/mix_{pilot_subsample}/quality_gate.done"
    params:
        models_dir = f"{out_c}models/mix_{pilot_subsample}",
        max_chi2 = config.get('fvt_max_chi2_ndf', config.get('max_chi2_ndf', 5.0)),
        metric = config.get('fvt_quality_metric', 'chi2_ndf_fvt'),
    shell:
        """
        python3 src/classifier/check_fvt_quality.py \
            --models-dir {params.models_dir} \
            --max-chi2 {params.max_chi2} \
            --metric {params.metric} \
            --output-token {output.token}
        """

rule all_bkg_syst_C_pilot:
    input:
        f"{out_c}models/mix_{pilot_subsample}/train.done",
        f"{out_c}models/mix_{pilot_subsample}/yields.html",
        f"{out_c}models/mix_{pilot_subsample}/analyze.done",
        f"{out_c}models/mix_{pilot_subsample}/gallery.done",
        f"{out_c}models/mix_{pilot_subsample}/training_summary.html",
        f"{out_c}models/mix_{pilot_subsample}/quality_gate.done",
        # the closure subsample's detector + synthetic FvT friends, evaluated and handed off (C_3),
        # which C_4 compares against the synthetic sample
        f"{out_c}handoff/bkg_syst_C_closure_handoff.done"

# ── Cross-Sample Training Summary Dashboard ───────────────────────────────────
localrules: bkg_syst_training_summary, bkg_syst_pilot_summary, bkg_syst_pilot_quality_gate, all_bkg_syst_C_pilot

rule bkg_syst_training_summary:
    input:
        expand(f"{out_c}models/mix_{{m}}/analyze.done", m=MIX_INDICES),
        expand(f"{out_c}models/mix_{{m}}/gallery.done", m=MIX_INDICES),
        expand(f"{out_c}models/mix_{{m}}/yields.html", m=MIX_INDICES),
    output:
        html = f"{out_c}training_summary.html"
    params:
        models_dir = f"{out_c}models",
        title = lambda wildcards: f"FvT Training Summary — {config.get('roast_id', config.get('label', 'bkg_syst'))}"
    shell:
        """
        python3 src/classifier/training_summary.py \
            --models-dir {params.models_dir} \
            --output {output.html} \
            --title "{params.title}"
        """
