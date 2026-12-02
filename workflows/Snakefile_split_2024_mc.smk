"""
Snakefile to split 2024 TT_stitched and ttHbb PicoAODs uniformly by event % 9
into 2024 (0..3), 2025 (4..7), and 2026 (8) slices proportional to luminosity.
"""

import yaml
from pathlib import Path

DATASETS = [
    "TTTo2L2Nu_stitched",
    "TTToHadronic_stitched",
    "TTToSemiLeptonic_stitched",
    "ttHbb",
]

SPLITS = {
    "2024": [0, 1, 2, 3],
    "2025": [4, 5, 6, 7],
    "2026": [8],
}

BASE_CONFIG = "coffea4bees/skimmer/metadata/split_2024_mc.yml"
OUTPUT_DIR = config.get("output_dir", "output/split_2024_mc")
DATASET_LOCATION = config.get("dataset_location", "coffea4bees/metadata/datasets/")


rule all:
    input:
        expand(f"{OUTPUT_DIR}/picoaod_{{dataset}}__{{split_year}}.yml",
               dataset=DATASETS, split_year=list(SPLITS.keys()))


rule make_split_config:
    input:
        base=BASE_CONFIG
    output:
        f"{OUTPUT_DIR}/configs/split_{{dataset}}_{{split_year}}.yml"
    run:
        with open(input.base) as f:
            cfg = yaml.safe_load(f)
        cfg["config"]["mod_n"] = 9
        cfg["config"]["mod_remainders"] = SPLITS[wildcards.split_year]
        cfg["config"]["pico_base_name"] = f"picoAOD_{wildcards.split_year}"
        Path(output[0]).parent.mkdir(parents=True, exist_ok=True)
        with open(output[0], "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)


rule run_split_picoaod:
    input:
        cfg=f"{OUTPUT_DIR}/configs/split_{{dataset}}_{{split_year}}.yml"
    output:
        f"{OUTPUT_DIR}/picoaod_{{dataset}}__{{split_year}}.yml"
    shell:
        """
        ./run_container python3 runner.py {input.cfg} \
            --processor coffea4bees/skimmer/processor/split_picoaod_by_event.py \
            -s \
            --metadata {DATASET_LOCATION} \
            --datasets {wildcards.dataset} \
            --years 2024 \
            --output $(basename {output}) \
            --output-path {OUTPUT_DIR} \
            --dask --condor
        """
