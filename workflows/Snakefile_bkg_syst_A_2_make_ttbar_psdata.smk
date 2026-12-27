# ==============================================================================
# Workflow: Background Systematics - Stage A_2: Per-Subsample TTbar Pseudodata
# File: Snakefile_bkg_syst_A_2_make_ttbar_psdata.smk
#
# Description:
#   Produces N independent unweighted ttbar pseudodata realizations
#   (picoAOD_PSData_seed0..N-1.root) from stitched ttbar MC datasets across
#   Run 2 eras using sub_sample_MC.py (SubSampler) with distinct RNG seeds
#   (seed_offset + k) and enforced trigger weights, then assembles a templated
#   multi-sample dataset YAML (nSamples: N, files_template with seedXXX) so
#   each closure subsample v{k} pairs its own independent ttbar realization.
# ==============================================================================

import os
import re

if not workflow.configfiles:
    configfile: "coffea4bees/workflows/config/ttHbb_bkg_syst_Run2.yml"

if "PS_DATASET" not in globals():
    include: "helpers/bkg_syst_common.smk"

PS_OUT = f"{out_a2}ttbar_psdata/"
PS_DATASETS = PS.get('datasets') or TTBAR or [
    "TTTo2L2Nu_stitched",
    "TTToSemiLeptonic_stitched",
    "TTToHadronic_stitched",
]
if isinstance(PS_DATASETS, str):
    PS_DATASETS = [d.strip() for d in PS_DATASETS.split() if d.strip()]

PS_DATASETS_FILE = PS.get('datasets_file', "coffea4bees/metadata/datasets/TT_stitched.yml")
PS_FRIENDS_FILE = PS.get('friends_file', "coffea4bees/metadata/friends/friends_ttHbb.yml")
PS_WEIGHTS_FILE = PS.get('weights_file', config.get('weights_file', "coffea4bees/metadata/weights/weights_ttHbb.yml"))
PS_BASE_PATH = str(PS.get('base_path', f"{PUB}/picoAOD/{PS_NAME}")).rstrip("/")
PS_N_SEEDS = int(PS.get('n_seeds', N_SUBSAMPLES))
PS_SEEDS = list(range(PS_N_SEEDS))
PS_SEED_OFFSET = int(PS.get('seed_offset', PS.get('seed', 5)))

# ── Per-Seed SubSampler Config ────────────────────────────────────────────────
rule A2_psdata_config:
    input:
        template = PS.get('base_config', "coffea4bees/skimmer/metadata/sub_sampling_MC.yml")
    output: f"{PS_OUT}configs/sub_sample_MC_seed{{seed}}.yml"
    wildcard_constraints:
        seed = r"\d+"
    run:
        with open(input.template) as f:
            tmpl = yaml.safe_load(f) or {}
        step = int(PS.get('chunksize', (tmpl.get('runner') or {}).get('chunksize', 100000)))
        runner = {
            **(tmpl.get('runner') or {}),
            "chunksize": step,
            # ONE output file per (seed, year, ttbar_dataset) so seedXXX template matches all seeds
            "picosize": int(PS.get('picosize', 10**9)),
            "worker_memory": str(PS.get('worker_memory', config.get('worker_memory', "8GB"))),
            "condor_transfer_input_files": ["src", "coffea4bees/"],
            **(PS.get('runner') or {}),
        }
        if config.get('test', False):
            runner.update({"condor": False, "shared_dask": False})
        else:
            runner.setdefault("condor", True)
            runner.setdefault("shared_dask", True)

        section = {
            **(tmpl.get('config') or {}),
            "base_path": PS_BASE_PATH,
            "sub_sampling_rand_seed": PS_SEED_OFFSET + int(wildcards.seed),
            "pico_base_name": f"picoAOD_PSData_seed{wildcards.seed}",
            "apply_trigWeight": True,
            "require_trigWeight": bool(PS.get('require_trigWeight', True)),
            "friends_include": ["trigWeight"],
            "step": step,
        }
        if 'ttbb_scale' in PS:
            section['ttbb_scale'] = float(PS['ttbb_scale'])
        elif 'ttbb_scale' in config:
            section['ttbb_scale'] = float(config['ttbb_scale'])
        if 'ttbar_scale' in PS:
            section['ttbar_scale'] = float(PS['ttbar_scale'])
        elif 'ttbar_scale' in config:
            section['ttbar_scale'] = float(config['ttbar_scale'])

        cfg = {
            "processor": "coffea4bees/skimmer/processor/sub_sample_MC.py",
            "dataset_location": [PS_DATASETS_FILE],
            "friend_file": PS_FRIENDS_FILE,
            "weights_file": PS_WEIGHTS_FILE,
            "runner": runner,
            "config": section,
        }
        write_yaml(output[0], cfg)

# ── Run SubSampler per (Seed, Year) ───────────────────────────────────────────
use rule analysis_processor from analysis as A2_psdata_run with:
    input:
        runner_script = "runner.py",
        config_file = f"{PS_OUT}configs/sub_sample_MC_seed{{seed}}.yml"
    output: f"{PS_OUT}per_seed/seed{{seed}}/picoaod_datasets__{{year}}.yml"
    log: f"{PS_OUT}logs/psdata__seed{{seed}}__{{year}}.log"
    wildcard_constraints:
        seed = r"\d+",
        year = "|".join(YEARS)
    params:
        datasets = " ".join(PS_DATASETS),
        years = lambda wildcards: wildcards.year,
        config = lambda wildcards, input: input.config_file,
        extra_arguments = " ".join(filter(None, ["-s", TEST_FLAG, condor_flags])),
        run_container_wrapper = container_wrapper,
        python_bin = python_bin

# ── Merge Per-Year Registries per Seed ────────────────────────────────────────
rule A2_psdata_merge:
    input:
        expand(f"{PS_OUT}per_seed/seed{{{{seed}}}}/picoaod_datasets__{{year}}.yml", year=YEARS)
    output: f"{PS_OUT}per_seed/registry_seed{{seed}}.yml"
    log: f"{PS_OUT}logs/merge__seed{{seed}}.log"
    wildcard_constraints:
        seed = r"\d+"
    shell:
        """
        set -eo pipefail
        mkdir -p $(dirname {output}) $(dirname {log})
        {container_wrapper} {python_bin} coffea4bees/workflows/scripts/merge_mixeddata_registries.py \
            {input} {output} 2>&1 | tee {log}
        """

# ── Build Templated Multi-Seed TTbar Pseudodata Dataset YAML ──────────────────
rule A2_psdata_dataset_yml:
    input:
        expand(f"{PS_OUT}per_seed/registry_seed{{seed}}.yml", seed=PS_SEEDS)
    output: PS_DATASET
    run:
        from src.tools.make_dataset_yml import parse_dataset_key
        per_seed = []
        for s, path in zip(PS_SEEDS, input):
            with open(path) as f:
                registry = yaml.safe_load(f) or {}
            templates = {}
            for key, entry in registry.items():
                year, _era = parse_dataset_key(key)
                if year is None:
                    raise ValueError(f"{path}: cannot tell the year of registry key {key!r}")
                for fp in (entry or {}).get('files') or []:
                    t = re.sub(rf'/picoAOD_PSData_seed{s}((\.chunk\d+)?\.root)$',
                               r'/picoAOD_PSData_seedXXX\1', fp)
                    if 'XXX' not in t:
                        raise ValueError(f"{path}: {fp} does not carry picoAOD_PSData_seed{s}")
                    templates.setdefault(year, set()).add(t)
            expected_keys = {f"{d}_{y}" for d in PS_DATASETS for y in YEARS}
            seen_keys = {k for k, e in registry.items() if (e or {}).get('files')}
            missing_keys = sorted(expected_keys - seen_keys)
            if missing_keys:
                raise ValueError(f"{path}: missing ttbar pseudodata files for {missing_keys}")
            missing_years = [y for y in YEARS if not templates.get(y)]
            if missing_years:
                raise ValueError(f"{path}: no ttbar pseudodata files for {missing_years}")
            per_seed.append(templates)

        for s, templates in zip(PS_SEEDS[1:], per_seed[1:]):
            if templates != per_seed[0]:
                only_s = sorted(set().union(*templates.values()) - set().union(*per_seed[0].values()))[:3]
                only_0 = sorted(set().union(*per_seed[0].values()) - set().union(*templates.values()))[:3]
                raise ValueError(f"ttbar_psdata seed {s} files differ from seed 0 once templated "
                                 f"(only seed {s}: {only_s}, only seed 0: {only_0})")

        dataset = {'nSamples': PS_N_SEEDS, 'xs': {'Run2': 1, 'Run3': 1}}
        for year in YEARS:
            dataset[year] = {'picoAOD': {'files_template': sorted(per_seed[0][year])}}
        write_yaml(output[0], {PS_NAME: dataset})

rule all_ttbar_pseudodata:
    input: PS_DATASET

localrules: A2_psdata_config, A2_psdata_merge, A2_psdata_dataset_yml, all_ttbar_pseudodata
