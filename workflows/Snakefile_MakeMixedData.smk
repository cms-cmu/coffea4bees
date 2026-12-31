# coffea4bees/workflows/Snakefile_MakeMixedData.smk
# Mixed-data dataset production: the top level of the mixeddata roast.
# (Not "Snakefile_MixedData.smk": on a case-insensitive filesystem that is the existing ttHbb
# Snakefile_mixeddata.smk.)
#
#   inputs             fetch the upstream JCM + data/ttbar histograms (non-tight B.1 roast)
#   M.1 hemi library   4b data, ttbar subtracted with the upstream FvT -> hemisphere library + stats
#   M.2 mix            3b data, hemispheres swapped from the library, upstream JCM -> mixeddata_all
#   M.3 validate       mixed-data histograms + upstream data/ttbar -> mixed-data JCM (validation)
#   M.5 ttbar psdata   unweighted ttbar pseudodata (one shared sample) -> ttbar_PSData
#   M.6 validation     plots (mixed + ttbar MC vs 4b data, pseudodata), cutflow page; 4b mixing:
#                      seed study
#   M.7 signal check   signal MC mixed the same way (3b + 4b), SvB on the fly: does it stay signal-like?
#
# mixing.source: fourTag (config/mixeddata_run3_4bmix.yml) is the 4b-mixing variant: 4b data events
# are mixed instead of 3b x JCM, with their own hemispheres vetoed in the library match, and N seeds
# (random rank among the top k_random neighbours) give the N samples. M.3's JCM fit drops out: M.2
# publishes all seeds as one dataset (mixeddata_all_4bmix; each seed's files under .../v<s>/).
#
# This roast publishes mixed data + ttbar_PSData only; it makes no closure samples. The analysis
# builds those (Snakefile_bkg_syst_A_*): from 3b mixing it fits a mixed-data JCM in its own selection
# and splits mixeddata_all with it; from 4b mixing it regroups mixeddata_all_<tag> by seed. Either
# way it adds this roast's ttbar pseudodata to every sample.
#
# Everything this roast consumes comes from other roasts, named under `inputs:` and checked by
# `roast new`: the FvT from the nominal, the JCM and its histograms from a Phase B.1 roast with
# the non-tight selection (config/nominal_run3_nontight.yml; in Run 2, the nominal itself).
#
# Products are published to `publish_base` on EOS; the dataset YAMLs under <publish_base>/handoff/
# are what consumer roasts read (runner.py -m accepts root:// URLs). Nothing is installed into the
# checkout. Run one step with a target: `roast submit <id> --step MakeMixedData --targets all_M1`.
#
# This file is the ONLY place the config is read and paths are built: the step files include()d
# below use the names defined here and never call config.setdefault themselves.

import os
import copy
import yaml

if not workflow.configfiles:
    configfile: "coffea4bees/workflows/config/mixeddata_run3.yml"

include: "helpers/common.smk"      # {roast_id} substitution

# ── Configuration ─────────────────────────────────────────────────────────────

def _slash(p):
    return p if p.endswith("/") else p + "/"

out = _slash(config['output_path'])
PUB = str(config.get('publish_base', f"{out}publish")).rstrip("/")
HANDOFF = f"{PUB}/handoff"

config.setdefault('test', False)
if isinstance(config['test'], str):
    config['test'] = config['test'].lower() in ("true", "1", "yes")

if config.get('test') and config.get('test_year_eras') and isinstance(config['test_year_eras'], dict):
    config['year_eras'] = config['test_year_eras']
elif config.get('years') and isinstance(config.get('year_eras'), dict):
    _allowed_years = {str(y) for y in ([config['years']] if isinstance(config['years'], str) else config['years'])}
    config['year_eras'] = {str(y): eras for y, eras in config['year_eras'].items() if str(y) in _allowed_years}

if 'year_eras' in config:
    YEAR_ERAS = {str(y): list(eras) for y, eras in config['year_eras'].items()}
    YEARS = list(YEAR_ERAS)
else:
    YEARS = [str(y) for y in config.get('years', [])]
    YEAR_ERAS = {y: [] for y in YEARS}
TTBAR = list(config.get('ttbar') or config.get('ttbar_processes') or [])

# Hemisphere-library year keys. Default: one library per data year (UL16_preVFP and UL16_postVFP
# separately; John, 2026-09-27). hemi_library.hemi_year_key: merge_ul16 restores the legacy shared
# UL16 library. The mixer (make_mixed_data.py) is told the same key, so the two cannot disagree.
HEMI_YEAR_KEY = (config.get('hemi_library') or {}).get('hemi_year_key', 'year')
if HEMI_YEAR_KEY not in ('year', 'merge_ul16'):
    raise ValueError(f"hemi_library.hemi_year_key must be 'year' or 'merge_ul16', got {HEMI_YEAR_KEY!r}")

def hemi_year(year):
    """Year key of the hemisphere library / statistics for a data year."""
    if HEMI_YEAR_KEY == 'merge_ul16':
        return year.replace("_preVFP", "").replace("_postVFP", "")
    return year

HEMI_YEARS = list(dict.fromkeys(hemi_year(y) for y in YEARS))

# The mixed data is built with the non-tight four-tag definition (see the config). Refuse to run
# otherwise: every step below would silently build on a different 4b definition.
if config.get('fourTag_use_tight', None) is not False \
        or config['analysis_config']['config'].get('fourTag_use_tight', None) is not False:
    raise ValueError("mixed-data production requires fourTag_use_tight: false, top level and in "
                     "analysis_config.config")

INPUTS = config.get('inputs') or {}
SUBTRACT_TTBAR = (config.get('mixing') or {}).get('subtract_ttbar_with_weights', True)
if SUBTRACT_TTBAR:
    _fvt = str(INPUTS.get('FvT') or "")
    if not _fvt.startswith("root://") and not os.path.exists(_fvt):
        raise ValueError(f"inputs.FvT must be a root:// URL or local path into an upstream roast (see the config)")
    FVT = INPUTS['FvT']
else:
    FVT = INPUTS.get('FvT', None)

for _key in ('JCM', 'jcm_hists'):
    _val = str(INPUTS.get(_key) or "")
    if not _val.startswith("root://") and not os.path.exists(_val):
        raise ValueError(f"inputs.{_key} must be a root:// URL or local path into an upstream roast (see the config)")

# Local copies of the upstream JCM and histograms: jetCombinatoricModel opens the JCM with open()
# (the mixer does so on the submit node, in __init__) and coffea's load() reads local files only.
INPUT_DIR = f"{out}inputs/"
UPSTREAM_JCM = f"{INPUT_DIR}{os.path.basename(INPUTS['JCM'])}"
UPSTREAM_HISTS = f"{INPUT_DIR}{os.path.basename(INPUTS['jcm_hists'])}"
# The runner config those histograms were made with (B.1 writes it next to histAll_NoJCM.coffea):
# M.3 histograms the mixed data with exactly this config, so the mixed-data JCM fit compares like
# with like -- and it proves the upstream really used the non-tight selection.
_upstream_hist_cfg = INPUTS.get('analysis_config_noJCM') or f"{os.path.dirname(INPUTS['jcm_hists'])}/analysis_config_noJCM.yml"
UPSTREAM_HIST_CONFIG_URL = _upstream_hist_cfg
UPSTREAM_HIST_CONFIG = f"{INPUT_DIR}{os.path.basename(_upstream_hist_cfg)}"
MIXED_URL = f"{HANDOFF}/{(config.get('mixing') or {}).get('dataset_name', 'mixeddata_all')}.yml"
# inputs.mixeddata: an existing production's mixed dataset YAML (e.g. another roast's handoff). The
# validation steps (M.3, M.6, M.7) then run on it, and nothing waits for this roast's M.2: a
# validation-only roast (targets all_M3 all_M5 all_M6 ...). The per-seed / registry studies (M.6 seed,
# hemisphere and matching studies) need this roast's own M.2 registries and are refused.
MIX_EXTERNAL = INPUTS.get('mixeddata')
if MIX_EXTERNAL:
    MIXED_URL = str(MIX_EXTERNAL)

# Hemisphere library: built here (M.1) unless inputs.hemilib points at another roast's.
HEMI_EXTERNAL = INPUTS.get('hemilib') or INPUTS.get('hemi_library_yaml')
HEMI_BASE = str(INPUTS.get('hemilib') or "").rstrip("/") if INPUTS.get('hemilib') else f"{PUB}/hemilib"
HEMI_LIB_URL = str(INPUTS.get('hemi_library_yaml') or f"{HEMI_BASE}/hemisphere_library.yml")
HEMI_STATS_URL = str(INPUTS.get('hemi_stats_path') or HEMI_BASE)            # hemi_statistics_<year>.yml live next to the registry

HEMI = config.get('hemi_library') or {}
MIX = config.get('mixing') or {}
MIX_NAME = MIX.get('dataset_name', 'mixeddata_all')

# What is mixed: threeTag (3b data x JCM, the nominal mixed data) or fourTag (4b data; N seeds)
MIX_SOURCE = MIX.get('source', 'threeTag')
if MIX_SOURCE not in ('threeTag', 'fourTag'):
    raise ValueError(f"mixing.source must be 'threeTag' or 'fourTag', got {MIX_SOURCE!r}")
MIX4B = MIX_SOURCE == 'fourTag'

# 4b mixing reads a 4b skim of the data (M.2a: skim4b + ttbar filter FvT.d4_to_t4, ~3% of the data
# events) instead of rereading all data for every seed. inputs.data_4bskim pins another roast's skim.
SKIM_NAME = MIX.get('skim_dataset_name', 'data__4bskim')       # "data__" prefix: runner.py reads it as data
SKIM_EXTERNAL = INPUTS.get('data_4bskim')
SKIM_URL = str(SKIM_EXTERNAL) if SKIM_EXTERNAL else f"{HANDOFF}/{SKIM_NAME}.yml"
if MIX4B and not SKIM_NAME.startswith('data__'):
    raise ValueError(f"mixing.skim_dataset_name {SKIM_NAME!r} must start with 'data__' (runner.py reads any other name as MC)")

# 4b mixing: subsamples.n = the number of seeds N (one mixing pass each, M.2)
SUB = config.get('subsamples') or {}
N_SUB = int(SUB.get('n', 16))
SUBSAMPLES = list(range(N_SUB))

# inputs.subsamples (optional): a multi-sample closure dataset published elsewhere -- an older
# mixeddata roast's M.4 handoff/mixeddata_4b.yml, or the analysis' Stage A samples -- named
# subsamples.dataset_name (mixeddata_4b -> samples mix_v<k>, mixeddata_<tag>_4b -> mix_<tag>_v<k>).
# M.6's SvB Poisson bootstrap (target all_M6_svb) then runs on it: this roast makes no subsamples.
SUB_EXTERNAL = INPUTS.get('subsamples')
if SUB_EXTERNAL:
    import re as _re
    if not str(SUB_EXTERNAL).startswith("root://"):
        raise ValueError("inputs.subsamples must be a root:// URL to a published multi-sample dataset YAML")
    SUB_NAME = SUB.get('dataset_name', 'mixeddata_4b')
    _m = _re.fullmatch(r"mixeddata_([A-Za-z0-9]+)_4b", SUB_NAME)
    if SUB_NAME == 'mixeddata_4b':
        SUB_PREFIX = 'mix'
    elif _m and _m.group(1) != 'noTTSub':
        SUB_PREFIX = f"mix_{_m.group(1)}"
    else:
        raise ValueError(f"subsamples.dataset_name {SUB_NAME!r} must be 'mixeddata_4b' or 'mixeddata_<tag>_4b'")

if not MIX_NAME.startswith('mixeddata_all'):
    raise ValueError(f"mixing.dataset_name {MIX_NAME!r} must start with 'mixeddata_all' (runner.py reads any other name as MC)")
PS = config.get('ttbar_psdata') or {}
PS_NAME = PS.get('dataset_name', 'ttbar_PSData')
PS_DATASET = f"{out}M5/handoff/{PS_NAME}.yml"

# Container / runner invocation, as in Phase B.1 (config['test'] parsed above)
_wrapper = "" if (os.getenv("CI") or not os.path.exists("./run_container")) else "./run_container"
config.setdefault('analysis_container_wrapper', _wrapper)
WRAPPER = config['analysis_container_wrapper']
PYTHON = config.get('python_bin', os.getenv("CONTAINER_PYTHON", "python"))
# Processor jobs run on condor through the shared Dask daemon (local only for test / CI). Without
# --condor every runner job processes on the interactive node: 5178c5837 set this to "", and a
# MakeMixedData roast's parallel mixers (4 local workers each, loading the hemisphere library)
# were OOM-killed and took cmslpc338 and cmslpc325 down (2026-09-30).
CONDOR = default_condor_flags(is_test=config['test'])
TEST_FLAG = "-t" if config['test'] else ""
# runner.py --eras: its default era list is a fixed set (A..I, C01.., D01.., I2, I3, ...) that lacks most
# 2025 picoAOD keys (B01, E01, F01, G01, ...), and data eras outside it are dropped silently -- the first
# 2025 M.1 built its library from 6 of 16 eras. Pass year_eras explicitly (era-keyed data YAMLs only;
# MC ignores it). Configs with `years:` instead of `year_eras:` keep the runner default.
_ERAS = sorted({e for eras in YEAR_ERAS.values() for e in eras})
ERAS_ARG = f"--eras {' '.join(_ERAS)}" if _ERAS else ""

# Shell prefix for any rule that writes to EOS: roast seeds ./proxy/x509_proxy in the checkout.
# ${VAR:-}, not $VAR: snakemake runs shell blocks under `set -u`.
# SINGLE braces: this string is spliced into shell blocks as {EOS_PROXY}, and snakemake does not
# re-format substituted text -- doubled braces (the escape needed when writing it inline in a
# shell block, as Snakefile_PhaseB.smk does) reach bash verbatim as `${{...}}`, a bad substitution
# that killed every publish rule before xrdcp ran.
EOS_PROXY = ('if [ -z "${X509_USER_PROXY:-}" ] && [ -f ./proxy/x509_proxy ]; then '
             'export X509_USER_PROXY="$PWD/proxy/x509_proxy"; fi')

def processor_config(section_config, inherit_config=True, **top):
    """A runner config: analysis_config's processor/dataset_location/friend_file/weights_file/
    runner, with `section_config` merged over analysis_config.config (or, inherit_config=False,
    over nothing -- for the hemisphere-library and mixing processors, which default off the
    histogram-pass settings like apply_btagSF, and the mixer's PicoAOD base takes no **kwargs)
    and `top` over the rest.
    Written with yaml.dump, so there is no sed-patching anywhere in this workflow. (The shared
    analysis_processor rule passes only the config, --datasets, --years and extra_arguments to
    runner.py: processor, friends, weights and condor must all be in here.)"""
    ac = copy.deepcopy(config['analysis_config'])
    cfg = {k: ac[k] for k in ('processor', 'dataset_location', 'friend_file', 'weights_file', 'runner') if k in ac}
    base = ac.get('config', {}) if inherit_config else {}
    cfg['config'] = {**base, **copy.deepcopy(section_config)}
    for k, v in top.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    if config['test']:
        cfg.setdefault('runner', {}).update({'condor': False, 'shared_dask': False})
    return cfg

def write_yaml(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(obj, f, default_flow_style=False, sort_keys=False)

# check_dataset_yml: helpers/common.smk (shared with Snakefile_DeClustered.smk's ttbar pseudodata)

module analysis:
    snakefile: "rules/analysis.smk"
    config: config

# ── Inputs from upstream roasts ───────────────────────────────────────────────

rule fetch_inputs:
    output:
        jcm = UPSTREAM_JCM,
        hists = UPSTREAM_HISTS,
        hist_config = UPSTREAM_HIST_CONFIG
    log: f"{INPUT_DIR}fetch.log"
    params:
        jcm = INPUTS['JCM'],
        hists = INPUTS['jcm_hists'],
        hist_config = UPSTREAM_HIST_CONFIG_URL
    shell:
        """
        set -eo pipefail
        {EOS_PROXY}
        mkdir -p $(dirname {output.jcm}) $(dirname {log})
        fetch_file() {{
            src="$1"; dst="$2"
            if [ "$src" = "$dst" ]; then
                echo "Already staged: $dst" | tee -a {log}
            elif [[ "$src" == root://* ]]; then
                xrdcp -f "$src" "$dst" 2>&1 | tee -a {log}
            elif [ -f "$src" ]; then
                cp -f "$src" "$dst" 2>&1 | tee -a {log}
            else
                echo "Source file not found: $src" | tee -a {log}
                exit 1
            fi
        }}
        fetch_file "{params.jcm}" "{output.jcm}"
        fetch_file "{params.hists}" "{output.hists}"
        fetch_file "{params.hist_config}" "{output.hist_config}"
        for f in "{output.jcm}" "{output.hists}" "{output.hist_config}"; do echo "staged $f" | tee -a {log}; done
        """

# ── Steps ─────────────────────────────────────────────────────────────────────

include: "Snakefile_MakeMixedData_1_hemilib.smk"
include: "Snakefile_MakeMixedData_2_mix.smk"
include: "Snakefile_MakeMixedData_3_validate.smk"
include: "Snakefile_MakeMixedData_5_ttbar_psdata.smk"
include: "Snakefile_MakeMixedData_6_validation.smk"
include: "Snakefile_MakeMixedData_7_signal.smk"

# default_target, not position: an included or inserted rule can never steal the default.
rule all_MakeMixedData:
    default_target: True
    input:
        rules.all_M1.input,
        rules.all_M2.input,
        rules.all_M3.input,
        rules.all_M5.input,
        rules.all_M6.input,
        rules.all_M7.input

localrules: fetch_inputs, all_MakeMixedData
