# coffea4bees/workflows/Snakefile_MakeMixedData_5_ttbar_psdata.smk
# M.5: ttbar pseudodata -- unweighted sample(s) from TTBAR MC. sub_sample_MC.py (SubSampler)
# keeps a ttbar MC event when a per-event uniform number (Squares RNG) is below its weight
# (MC weights incl. trigger weight, x b-tag SF), so the picoAODs are data-like. Independent
# of M.1-M.4 / D.1-D.3.
#
#   ttbar_psdata.n_seeds == 1 (default): one shared sample (picoAOD_PSData.root, files: [...])
#   ttbar_psdata.n_seeds > 1:            N independent realizations (picoAOD_PSData_seed0..N-1.root,
#                                        RNG seeds seed_offset + k, picosize 10^9 -> 1 file per
#                                        (seed, year, process), files_template with seedXXX).
#
#   M5_config                         skimmer config (per seed if n_seeds > 1)
#   M5_psdata (per [seed x] year)     picoAOD_PSData[_seed<s>] -> <PUB>/picoAOD/<PS_NAME>/, registry
#   M5_merge                          -> one registry (per seed if n_seeds > 1)
#   M5_dataset_yml                    -> dataset YAML keyed `<PS_NAME>`
#   M5_check / M5_publish             -> <PUB>/handoff/<PS_NAME>.yml

import re

M5_OUT = f"{out}M5/"
M5_DATASET = PS_DATASET
M5_PUBLISHED = f"{M5_OUT}published.done"

M5_N_SEEDS = int(PS.get('n_seeds', 1))
M5_SEED_OFFSET = int(PS.get('seed_offset', PS.get('seed', 5)))


def _m5_skimmer_config(seed_idx=None):
    step = int(PS.get('chunksize', 100000))
    default_picosize = 10**9 if seed_idx is not None else 100000
    runner = {"workers": 4, "min_workers": 1, "max_workers": 200,
              "chunksize": step, "picosize": int(PS.get('picosize', default_picosize)), "basketsize": 10000,
              "class_name": "SubSampler", "data_tier": "picoAOD", "condor_cores": 1,
              "worker_memory": PS.get('worker_memory', "6GB"),
              "condor_transfer_input_files": ["src", "coffea4bees/"],
              "allowlist_sites": ["T2_US_Nebraska", "T2_US_Purdue", "T3_US_FNALLPC", "T3_US_NotreDame"],
              **(PS.get('runner') or {})}
    if not config.get('test', False):
        runner['condor'] = True
        runner['shared_dask'] = True
    section = {
        "base_path": f"{PUB}/picoAOD/{PS_NAME}",
        "sub_sampling_rand_seed": M5_SEED_OFFSET + (int(seed_idx) if seed_idx is not None else 0),
        "apply_trigWeight": True,
        # SubSampler now takes `friends`, so runner.py injects the trigWeight friend; a chunk
        # without a trigger weight is an error, not a worker-log warning (sub_sample_MC.py).
        "require_trigWeight": bool(PS.get('require_trigWeight', True)),
        "friends_include": ["trigWeight"],
        "step": step,
        "skip_collections": ["notCanJet", "canJet0", "canJet1", "canJet2", "canJet3", "trigWeight"],
        "skip_branches": ["btagWeight_.*", "HHSR", "ZZSR", "ZHSR", "SR", "st", "d01TruthMatch",
                          "nMuon_selected", "fourTag", "threeTag", "xW", "leadStM", "nSelJets",
                          "d02TruthMatch", "d12TruthMatch", "truthMatch", "pseudoTagWeight",
                          "ttbarWeight", "nIsoMuons", "xt", "weight", "aveAbsEtaOth", "xWbW",
                          "nAllNotCanJets", "dRjjOther", "xWt", "nPSTJets", "passXWt", "d03TruthMatch",
                          "xbW", "mcPseudoTagWeight", "d23TruthMatch", "m4j", "sublStM", "dRjjClose",
                          "aveAbsEta", "stNotCan", "SB", "selectedViewTruthMatch", "d13TruthMatch",
                          "genWeight"],
    }
    if seed_idx is not None:
        section["pico_base_name"] = f"picoAOD_PSData_seed{seed_idx}"
    if 'ttbb_scale' in PS:
        section['ttbb_scale'] = float(PS['ttbb_scale'])
    elif 'ttbb_scale' in config:
        section['ttbb_scale'] = float(config['ttbb_scale'])
    if 'ttbar_scale' in PS:
        section['ttbar_scale'] = float(PS['ttbar_scale'])
    elif 'ttbar_scale' in config:
        section['ttbar_scale'] = float(config['ttbar_scale'])
    return processor_config(section, inherit_config=False,
                            processor="coffea4bees/skimmer/processor/sub_sample_MC.py",
                            runner=runner)


if M5_N_SEEDS > 1:
    M5_SEEDS = list(range(M5_N_SEEDS))

    rule M5_config:
        output: f"{M5_OUT}configs/sub_sample_MC_seed{{seed}}.yml"
        wildcard_constraints:
            seed = r"\d+"
        run:
            write_yaml(output[0], _m5_skimmer_config(seed_idx=int(wildcards.seed)))

    use rule analysis_processor from analysis as M5_psdata with:
        input:
            runner_script = "runner.py",
            config_file = f"{M5_OUT}configs/sub_sample_MC_seed{{seed}}.yml"
        output: f"{M5_OUT}per_seed/seed{{seed}}/picoaod_datasets_{PS_NAME}__{{year}}.yml"
        log: f"{M5_OUT}logs/psdata__seed{{seed}}__{{year}}.log"
        wildcard_constraints:
            seed = r"\d+",
            year = "|".join(YEARS)
        params:
            datasets = " ".join(TTBAR),
            years = lambda wildcards: wildcards.year,
            config = lambda wildcards, input: input.config_file,
            extra_arguments = " ".join(filter(None, ["-s", TEST_FLAG, CONDOR, ERAS_ARG])),
            run_container_wrapper = WRAPPER,
            python_bin = PYTHON

    rule M5_merge:
        input: expand(f"{M5_OUT}per_seed/seed{{{{seed}}}}/picoaod_datasets_{PS_NAME}__{{year}}.yml", year=YEARS)
        output: f"{M5_OUT}per_seed/registry_seed{{seed}}.yml"
        log: f"{M5_OUT}logs/merge__seed{{seed}}.log"
        wildcard_constraints:
            seed = r"\d+"
        shell:
            """
            {WRAPPER} {PYTHON} coffea4bees/workflows/scripts/merge_mixeddata_registries.py \
                {input} {output} 2>&1 | tee {log}
            """

    rule M5_dataset_yml:
        input: expand(f"{M5_OUT}per_seed/registry_seed{{seed}}.yml", seed=M5_SEEDS)
        output: M5_DATASET
        run:
            from src.tools.make_dataset_yml import parse_dataset_key
            expected_keys = {f"{d}_{y}" for d in TTBAR for y in YEARS}
            per_seed = []
            for s, path in zip(M5_SEEDS, input):
                with open(path) as f:
                    registry = yaml.safe_load(f) or {}
                templates = {}
                seen_keys = set()
                for key, entry in registry.items():
                    year, _era = parse_dataset_key(key)
                    if year is None:
                        raise ValueError(f"{path}: cannot tell the year of registry key {key!r}")
                    files = (entry or {}).get('files') or []
                    if files:
                        seen_keys.add(key)
                    for fp in files:
                        t = re.sub(rf'/picoAOD_PSData_seed{s}((\.chunk\d+)?\.root)$',
                                   r'/picoAOD_PSData_seedXXX\1', fp)
                        if 'XXX' not in t:
                            raise ValueError(f"{path}: {fp} does not carry picoAOD_PSData_seed{s}")
                        templates.setdefault(year, set()).add(t)
                missing_keys = sorted(expected_keys - seen_keys)
                if missing_keys:
                    raise ValueError(f"{path}: missing ttbar pseudodata files for {missing_keys}")
                per_seed.append(templates)
            for s, templates in zip(M5_SEEDS[1:], per_seed[1:]):
                if templates != per_seed[0]:
                    only_s = sorted(set().union(*templates.values()) - set().union(*per_seed[0].values()))[:3]
                    only_0 = sorted(set().union(*per_seed[0].values()) - set().union(*templates.values()))[:3]
                    raise ValueError(f"M5 seed {s} files differ from seed 0 once templated "
                                     f"(only seed {s}: {only_s}, only seed 0: {only_0})")
            dataset = {'nSamples': M5_N_SEEDS, 'xs': {'Run2': 1, 'Run3': 1}}
            for year in YEARS:
                dataset[year] = {'picoAOD': {'files_template': sorted(per_seed[0][year])}}
            write_yaml(output[0], {PS_NAME: dataset})

else:
    M5_CONFIG = f"{M5_OUT}sub_sample_MC.yml"
    M5_REGISTRY = f"{M5_OUT}picoaod_datasets_{PS_NAME}.yml"

    rule M5_config:
        output: M5_CONFIG
        run:
            write_yaml(output[0], _m5_skimmer_config(seed_idx=None))

    use rule analysis_processor from analysis as M5_psdata with:
        input:
            runner_script = "runner.py",
            config_file = M5_CONFIG
        output: f"{M5_OUT}per_year/picoaod_datasets_{PS_NAME}__{{year}}.yml"
        log: f"{M5_OUT}logs/psdata__{{year}}.log"
        wildcard_constraints:
            year = "|".join(YEARS)
        params:
            datasets = " ".join(TTBAR),
            years = lambda wildcards: wildcards.year,
            config = lambda wildcards, input: input.config_file,
            extra_arguments = " ".join(filter(None, ["-s", TEST_FLAG, CONDOR, ERAS_ARG])),
            run_container_wrapper = WRAPPER,
            python_bin = PYTHON

    rule M5_merge:
        input: expand(f"{M5_OUT}per_year/picoaod_datasets_{PS_NAME}__{{year}}.yml", year=YEARS)
        output: M5_REGISTRY
        log: f"{M5_OUT}logs/merge.log"
        shell:
            """
            {WRAPPER} {PYTHON} coffea4bees/workflows/scripts/merge_mixeddata_registries.py \
                {input} {output} 2>&1 | tee {log}
            """

    rule M5_dataset_yml:
        input: M5_REGISTRY
        output: M5_DATASET
        log: f"{M5_OUT}logs/dataset_yml.log"
        shell:
            """
            mkdir -p $(dirname {output})
            {WRAPPER} {PYTHON} src/tools/make_dataset_yml.py -i {input} -o {output} -n {PS_NAME} 2>&1 | tee {log}
            """

rule M5_check:
    """Every year must have pseudodata files: an all-bad-files skim otherwise publishes `{}`."""
    input: M5_DATASET
    output: f"{M5_OUT}dataset_checked.done"
    run:
        check_dataset_yml(input[0], PS_NAME, YEARS)
        with open(output[0], "w") as f:
            f.write("ok\n")

rule M5_publish:
    input:
        dataset = M5_DATASET,
        checked = f"{M5_OUT}dataset_checked.done"
    output: M5_PUBLISHED
    log: f"{M5_OUT}logs/publish.log"
    shell:
        """
        set -eo pipefail
        {EOS_PROXY}
        xrdcp -f -p {input.dataset} "{HANDOFF}/$(basename {input.dataset})" 2>&1 | tee {log}
        echo "published {input.dataset} -> {HANDOFF}/$(basename {input.dataset})" | tee -a {log}
        date > {output}
        """

rule all_M5:
    input: M5_PUBLISHED

localrules: M5_config, M5_merge, M5_dataset_yml, M5_check, M5_publish, all_M5
