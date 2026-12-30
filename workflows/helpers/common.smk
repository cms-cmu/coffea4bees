include: "resolve_base.smk"
import sys
import os
import re
import copy
import shutil
import yaml

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from src.stat_analysis.helpers import make_poi_maps, get_default_othersignals, get_grid_split_points, get_likelihood_scan_chunks


def has_condor():
    """Return True when HTCondor submission (`condor_submit`) is available outside Kubernetes."""
    return bool(shutil.which("condor_submit")) and not os.getenv("KUBERNETES_SERVICE_HOST")


def default_condor_flags(is_test=False, extra=""):
    """Return '--shared-dask --condor' (plus optional extra) only when HTCondor is available."""
    parts = []
    if not is_test and not os.getenv("CI") and has_condor():
        parts.append("--shared-dask --condor")
    if extra:
        parts.append(extra)
    return " ".join(parts)


def default_test_plot_flags(is_test=False, max_plots=5):
    """Return '--max-plots N' when running in test mode (config['test']=True), unless overridden with max_plots=0."""
    if isinstance(is_test, str):
        is_test = is_test.lower() in ("true", "1", "yes")
    if not is_test:
        return ""
    n = config.get("max_plots", max_plots)
    if n is None or int(n) <= 0:
        return ""
    return f"--max-plots {int(n)}"

def substitute_placeholders(obj, mapping):
    """Replace {name} placeholders in every string of a nested config structure."""
    if isinstance(obj, dict):
        return {k: substitute_placeholders(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute_placeholders(v, mapping) for v in obj]
    if isinstance(obj, str):
        for k, v in mapping.items():
            obj = obj.replace("{" + k + "}", str(v))
    return obj


def _user_profile():
    """Per-user paths, so a workflow config can be shared without naming anyone.

    A config writes {eos_prod}/{roast_id}/... instead of a personal EOS path.  The values
    are resolved here, in order:

      1. --config eos_prod=... on the command line.  This is how `roast` passes what it
         already keeps in ~/.config/roast/config.json, so a roast user configures nothing
         twice, and re-running someone else's roast lands in *your* area, not theirs.
      2. ~/.config/coffea4bees/profile.yml (override the location with $COFFEA4BEES_PROFILE),
         for running snakemake by hand without roast.
      3. Derived from the account names, so CI and a casual dry run need no setup at all.

    cern_user may be given either as a bare account (johnda) or already sharded (j/johnda);
    both appear in the older Snakefiles, so accept either.
    """
    import getpass

    profile = {}
    path = os.path.expanduser(os.environ.get("COFFEA4BEES_PROFILE", "~/.config/coffea4bees/profile.yml"))
    if os.path.exists(path):
        with open(path) as fh:
            profile = yaml.safe_load(fh) or {}

    def pick(key, default):
        return config.get(key) or profile.get(key) or default

    try:
        _login = os.environ.get("USER") or getpass.getuser()
    except Exception:                      # getpass raises when there is no passwd entry (some containers)
        _login = "unknown"
    lpc_user = pick('lpc_user', _login)
    cern_user = pick('cern_user', os.environ.get("CERN_USER") or _login)
    sharded = cern_user if "/" in cern_user else f"{cern_user[0]}/{cern_user}"
    return {
        'lpc_user': lpc_user,
        'cern_user': cern_user,
        # xrootd needs root://host//path, hence the doubled slash before an absolute path
        'eos_prod': pick('eos_prod', f"root://cmseos.fnal.gov//store/user/{lpc_user}/HH4b_prod"),
        'web_prod': pick('web_prod', f"root://eosuser.cern.ch//eos/user/{sharded}/www/HH4b/prod"),
    }


def _upstream_base(rid, own_eos_prod):
    """Where roast `rid` wrote, for configs that read an earlier roast's products.

    {eos_prod} is the *reader's* area, so it is right for outputs and wrong for inputs: a
    colleague running this config would look for an upstream roast under their own account.
    {roast:<id>} instead resolves through that roast's committed manifest, which records
    where it actually wrote, so the reference names a run and the owner follows from it.
    """
    import json

    manifest = os.path.join("roasts", rid, "roast.json")
    if os.path.exists(manifest):
        with open(manifest) as fh:
            m = json.load(fh) or {}
        base = (m.get("user_paths") or {}).get("eos_prod")
        if not base:
            # manifests written before user_paths existed: the account that ran it is still
            # recorded in the ssh target it was checked out on
            ssh = ((m.get("hosts") or {}).get("cmslpc") or {}).get("ssh", "")
            user = ssh.split("@", 1)[0] if "@" in ssh else ""
            if user:
                base = f"root://cmseos.fnal.gov//store/user/{user}/HH4b_prod"
        if base:
            return f"{base.rstrip('/')}/{rid}"
    print(f"WARNING: no usable manifest for upstream roast {rid} (looked in {manifest}); "
          f"assuming it lives under your own area. Commit roasts/{rid}/roast.json so this "
          f"resolves for everyone.")
    base_root = own_eos_prod if str(own_eos_prod).startswith("root://") else "root://cmseos.fnal.gov//store/user/algomez/HH4b_prod"
    return f"{base_root.rstrip('/')}/{rid}"


def _upstream_config_value(rid, key):
    """{roast:<id>:<key>}: top-level `key` of roast `rid`'s captured config (roasts/<id>/config.yml),
    with its {roast_id} filled in -- e.g. output_path, so a reader names that roast's products by
    the run, not by a copy of its directory layout (output/ttHbb/...). Key `id`: the id itself."""
    if key == "id":
        return rid
    captured = os.path.join("roasts", rid, "config.yml")
    if not os.path.exists(captured):
        raise ValueError(f"{{roast:{rid}:{key}}}: no captured config {captured} (commit roasts/{rid}/)")
    with open(captured) as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg.get(key), str):
        raise ValueError(f"{{roast:{rid}:{key}}}: {captured} has no top-level string {key!r}")
    return cfg[key].replace("{roast_id}", rid)


# {roast:<id>} -> that roast's EOS area; {roast:<id>:<key>} -> a value from its captured config.
# <id> may be an alias: `inputs.upstream_roasts` given as {alias: roast id} (src/tools/roast.py
# check_inputs accepts the same syntax at `roast new`).
UPSTREAM_REF = re.compile(r"\{roast:([^}:]+)(?::([^}]+))?\}")


def upstream_aliases(config_dict):
    """{alias: roast id} from a mapping-form inputs.upstream_roasts ({} for the str / list form)."""
    ups = (config_dict.get('inputs') or {}).get('upstream_roasts')
    return {str(k): str(v) for k, v in ups.items()} if isinstance(ups, dict) else {}


def substitute_upstreams(obj, own_eos_prod, seen, aliases=None):
    """Replace {roast:<id>} and {roast:<id>:<key>} anywhere in a nested config structure."""
    aliases = aliases or {}
    if isinstance(obj, dict):
        return {k: substitute_upstreams(v, own_eos_prod, seen, aliases) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute_upstreams(v, own_eos_prod, seen, aliases) for v in obj]
    if isinstance(obj, str):
        def _sub(m):
            rid, key = aliases.get(m.group(1), m.group(1)), m.group(2)
            if key:
                return _upstream_config_value(rid, key)
            if rid not in seen:
                seen[rid] = _upstream_base(rid, own_eos_prod)
            return seen[rid]
        return UPSTREAM_REF.sub(_sub, obj)
    return obj


# {roast_id} names a production run so run-scoped paths (e.g. EOS outputs) are unique.
# `roast` sets it with --config roast_id=<id>; outside roast it falls back to the config
# label, so a plain `snakemake --configfile ...` run still gets a sensible directory.
# The user-level placeholders resolve in the same pass, so "{eos_prod}/{roast_id}" works.
_roast_id = config.get('roast_id') or config.get('label') or 'nominal'
_placeholders = {'roast_id': _roast_id, **_user_profile()}
for _k, _v in _placeholders.items():
    config[_k] = _v
for _k, _v in substitute_placeholders(dict(config), _placeholders).items():
    config[_k] = _v

# Inputs from earlier roasts resolve through their own manifests, not the reader's area.
_upstreams = {}
for _k, _v in substitute_upstreams(dict(config), _placeholders['eos_prod'], _upstreams,
                                   upstream_aliases(config)).items():
    config[_k] = _v
for _rid, _base in sorted(_upstreams.items()):
    print(f"upstream {_rid} -> {_base}")


def check_handoff_refs(config_dict):
    """Fail if what Phases C/D are told to read is not what Phase B publishes.

    Phase B's `phaseB_handoff` rule writes the JCM fit and the classifier-input manifest to
    `handoff.eos_base`, and the `fvt`/`svb` blocks name those same URLs for the classifier to
    read. The two are stated separately -- and include the JCM `tag` in the filename -- so they
    can drift apart, and the failure is silent in the worst way: the classifier trains happily
    against another production's weights and only the loss curve looks slightly off.

    Pointing at an earlier roast's handoff is a legitimate thing to do (rerunning C or D with
    new code against fixed inputs), so that is allowed explicitly with
    `handoff.allow_external_refs: true` rather than by weakening this into a warning.
    """
    handoff = config_dict.get('handoff') or {}
    if not isinstance(handoff, dict):
        return
    base = str(handoff.get('eos_base') or "").rstrip('/')
    if not base or handoff.get('allow_external_refs'):
        return

    problems = []
    for section in ('fvt', 'svb', 'svb_ma', 'mvd', 'svb_mvd'):   # nominal C/D; MvD roast V.2/V.3
        blk = config_dict.get(section) or {}
        if not isinstance(blk, dict):
            continue
        refs = {'metadata': blk.get('metadata')}
        overrides = blk.get('workflow_overrides') or {}
        if isinstance(overrides, dict):
            for k, v in overrides.items():
                if k == '--JCM-weight' or k.startswith('--friends'):
                    refs[k] = v
        for key, val in refs.items():
            entries = val if isinstance(val, list) else [val]
            for item in entries:
                if not isinstance(item, str):
                    continue
                raw_path = item.split('@@')[0].replace('""', '').strip()
                tokens = raw_path.split()
                path = tokens[-1] if tokens else ""
                # Only remote refs are checked: a local path is read from the checkout, which is
                # the other, deliberate half of the handoff (C.4 and F.1 read the local JCM copy).
                if path.startswith('root://') and not path.startswith(base + '/'):
                    problems.append(f"  {section}.{key}\n      reads      {path}\n      not under  {base}/")
    if problems:
        raise ValueError(
            "handoff mismatch: Phase C/D are pointed at remote files Phase B does not publish.\n"
            + "\n".join(problems)
            + "\n  Fix the paths, or set `handoff.allow_external_refs: true` if reading another"
              " roast's handoff is intended."
        )


check_handoff_refs(config)


def _atomic_write_yaml(path, data, sort_keys=False):
    """Write YAML atomically via temp file + os.replace to prevent parallel dry-run file races."""
    import tempfile
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".yml", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=sort_keys)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_workflow_overrides(wfs_base, overrides, out_dir, log=None, inserts=None, modules=None):
    """Copy the classifier workflow templates in `wfs_base` (train.yml, evaluate.yml, ...) to
    `out_dir`, replacing command-line options by flag, and inserting new ones.

    `overrides` maps a flag (optionally followed by its first argument(s), to disambiguate
    repeated flags) to the replacement for everything after the key, e.g.
        {"--JCM-weight": '"" path/to/JCM.yml@@JCM_weights',
         "--friends \"\"": 'path/to/classifier_inputs.json@@HCR_input'}
    The second key matches `--friends "" <anything>` but not `--friends label:data <FvT>`.
    Every string entry of every module's `option` list that starts with a key (followed by a
    space or the end of the entry) becomes "<key> <replacement>"; the longest matching key wins;
    everything else is copied verbatim, so the checked-in templates stay the single source of
    truth for the model/training settings and a production only states what differs (typically
    the inputs).

    `inserts` maps an anchor flag (matched the same way) to a list of option entries inserted
    immediately before it, for settings the template does not carry at all, e.g.
        {"--training": ["--architecture", {"n_features": 54}]}
    widens the network without a forked template. Unlike an unused override, an anchor found in
    no template raises, as does an inserted flag the module already sets: either way the run
    would silently train something other than what the config says.

    An override or insert key may be scoped to one template file as "<file>::<key>", e.g.
    "evaluate.yml::--mc-processes", when the same flag appears in several templates but only one
    should change (the SvB evaluation needs a --data-source that the training's signal module
    does not accept).

    `modules` maps a module name to its replacement, e.g.
        {"HCR.SvB.Background": "HCR.SvB.BackgroundMixed"}
    (a subclass with a different background, same options). A name found in no template raises.
    Returns `out_dir`.
    """
    import glob
    import shutil
    os.makedirs(out_dir, exist_ok=True)

    def scoped(mapping):
        """{key: value} with optional "<file>::" prefixes -> {file or None: {key: value}}."""
        out = {}
        for k, v in (mapping or {}).items():
            fname, sep, flag = k.partition("::")
            out.setdefault(fname if sep else None, {})[flag if sep else k] = v
        return out

    flags_by_file = scoped(overrides)
    anchors_by_file = {f: {k: list(v) for k, v in m.items()} for f, m in scoped(inserts).items()}
    used = {(f, k): 0 for f, m in flags_by_file.items() for k in m}
    inserted = {(f, k): 0 for f, m in anchors_by_file.items() for k in m}
    renames = dict(modules or {})
    renamed = {k: 0 for k in renames}

    def match(opt, keys):
        for k in keys:
            if opt == k or opt.startswith(k + " "):
                return k
        return None

    def flag_of(opt):
        return opt.split()[0] if isinstance(opt, str) and opt.startswith("-") else None
    for src in sorted(glob.glob(os.path.join(wfs_base, "*"))):
        dst = os.path.join(out_dir, os.path.basename(src))
        if os.path.isdir(src):
            continue
        if not src.endswith((".yml", ".yaml")):
            shutil.copy2(src, dst)
            continue
        base = os.path.basename(src)
        # this file's overrides/anchors: the unscoped ones plus those scoped to it (scoped wins)
        flags = {**flags_by_file.get(None, {}), **flags_by_file.get(base, {})}
        owner = {k: (base if k in flags_by_file.get(base, {}) else None) for k in flags}
        keys = sorted(flags, key=len, reverse=True)
        anchors = {**anchors_by_file.get(None, {}), **anchors_by_file.get(base, {})}
        anchor_owner = {k: (base if k in anchors_by_file.get(base, {}) else None) for k in anchors}
        anchor_keys = sorted(anchors, key=len, reverse=True)
        with open(src) as f:
            wf = yaml.safe_load(f) or {}
        for section in wf.values():
            # `main:` is a single module (a dict), the other sections lists of modules
            if isinstance(section, dict):
                section = [section]
            if not isinstance(section, list):
                continue
            for mod in section:     # not `module`: a Snakemake keyword at the start of a statement
                if isinstance(mod, dict) and mod.get("module") in renames:
                    renamed[mod["module"]] += 1
                    mod["module"] = renames[mod["module"]]
                opts = mod.get("option") if isinstance(mod, dict) else None
                if not isinstance(opts, list):
                    continue
                expanded_opts = []
                for opt in opts:
                    k = match(opt, keys) if isinstance(opt, str) else None
                    if k is not None:
                        val = flags[k]
                        if isinstance(val, list):
                            for item in val:
                                expanded_opts.append(f"{k} {item}".rstrip())
                        else:
                            expanded_opts.append(f"{k} {val}".rstrip())
                        used[(owner[k], k)] += 1
                    else:
                        expanded_opts.append(opt)
                opts = expanded_opts
                if not anchors:
                    mod["option"] = opts
                    continue
                new_opts = []
                for opt in opts:
                    a = match(opt, anchor_keys) if isinstance(opt, str) else None
                    if a is not None:
                        present = {flag_of(o) for o in opts} - {None}
                        clash = [f for f in map(flag_of, anchors[a]) if f in present]
                        if clash:
                            raise ValueError(
                                f"workflow_inserts: {src} module {mod.get('module')} already sets "
                                f"{clash}; override it instead of inserting a second one")
                        new_opts.extend(anchors[a])
                        inserted[(anchor_owner[a], a)] += 1
                    new_opts.append(opt)
                mod["option"] = new_opts
        _atomic_write_yaml(dst, wf)

    def name(fk):
        f, k = fk
        return f"{f}::{k}" if f else k
    unused = [name(fk) for fk, n in used.items() if n == 0]
    if unused and log is not None:
        log(f"workflow_overrides: flags not found in any template under {wfs_base}: {unused}")
    missing = [name(fk) for fk, n in inserted.items() if n == 0]
    if missing:
        raise ValueError(f"workflow_inserts: anchor flags not found in any template under {wfs_base}: {missing}")
    if inserted and log is not None:
        log(f"workflow_inserts: {dict((name(fk), anchors_by_file[fk[0]][fk[1]]) for fk in inserted)} inserted "
            f"{dict((name(fk), n) for fk, n in inserted.items())}")
    not_found = [k for k, n in renamed.items() if n == 0]
    if not_found:
        raise ValueError(f"workflow_modules: modules not found in any template under {wfs_base}: {not_found}")
    if renamed and log is not None:
        log(f"workflow_modules: {renames} renamed {renamed}")
    return out_dir


def resolve_config_section(config_dict, primary_key=None, fallback_keys=None, inherit_keys=None):
    """
    Extracts and parses a sub-configuration block from the global Snakemake config dict.
    If the value is a string path to a YAML file, loads it.
    Inherits specified keys from fallback sections or the global config dict if they are missing.
    """
    if fallback_keys is None:
        fallback_keys = []
    if inherit_keys is None:
        inherit_keys = ['processor', 'dataset_location', 'friend_file', 'weights_file', 'runner', 'config']

    base = {}
    for fk in fallback_keys:
        if fk in config_dict:
            val = config_dict[fk]
            if isinstance(val, str) and os.path.exists(val):
                with open(val, 'r') as f:
                    val = yaml.safe_load(f) or {}
            if isinstance(val, dict):
                base = copy.deepcopy(val)
                break

    res = copy.deepcopy(base)
    if primary_key and primary_key in config_dict:
        raw = config_dict[primary_key]
        if isinstance(raw, str) and os.path.exists(raw):
            with open(raw, 'r') as f:
                raw = yaml.safe_load(f) or {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, dict) and isinstance(res.get(k), dict):
                    res[k].update(copy.deepcopy(v))
                else:
                    res[k] = copy.deepcopy(v)
        elif raw is not None:
            res = copy.deepcopy(raw)

    for k in inherit_keys:
        if k not in res and k in config_dict:
            res[k] = copy.deepcopy(config_dict[k])
    return res


def resolve_step_config(default_repo_path, overrides=None, output_path=None):
    """
    Resolves configuration for a workflow step:
    - If `overrides` is a string (path to custom YAML), returns that path directly.
    - If `overrides` is None or empty dict: returns `default_repo_path`.
    - If `overrides` is a dict: loads `default_repo_path`, deep-merges `overrides`,
      writes the effective resolved YAML to `output_path`, and returns `output_path`.
    """
    if not overrides:
        return default_repo_path

    if isinstance(overrides, str):
        return overrides

    if not os.path.exists(default_repo_path):
        raise FileNotFoundError(f"Default config not found: {default_repo_path}")

    with open(default_repo_path, 'r') as f:
        resolved = yaml.safe_load(f) or {}

    def _deep_merge(base, overlay):
        for k, v in overlay.items():
            if k in base and isinstance(base[k], dict) and isinstance(v, dict):
                _deep_merge(base[k], v)
            else:
                base[k] = copy.deepcopy(v)

    _deep_merge(resolved, overrides)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            yaml.dump(resolved, f, default_flow_style=False, sort_keys=False)
        return output_path

    return default_repo_path


def check_dataset_yml(path, name, years):
    """Refuse to publish an empty or partial dataset. The skimmer runs with skipbadfiles, so a
    processor error on every chunk becomes an empty registry, runner.py still exits 0, and without
    this the handoff YAML would be published as `<name>: {}` (it was, once: the mixer's JCM
    lookup bug)."""
    with open(path) as f:
        entry = (yaml.safe_load(f) or {}).get(name) or {}
    def nfiles(node):
        if isinstance(node, dict):
            return sum(nfiles(v) for v in node.values())
        return len(node) if isinstance(node, list) else 0
    empty = [y for y in years if not nfiles((entry.get(y) or {}).get('picoAOD'))]
    if empty:
        raise ValueError(f"{path}: dataset {name!r} has no files for {empty} -- the skim failed; "
                         f"see the per-year logs (bad_files) before publishing")


# Years whose 4b data stays blinded (John, 2026-10-15). An analysis pass that histograms their data
# with the SvB (F.1, MvD V.4) must run the processor with blind: true, which drops the four-tag SR
# events with any SvB ps > 0.8 from the histograms and cutflows. Combine is on Asimov regardless
# (combine_flags --blind). The closure passes (C.4, V.2c) have no SvB, so the processor cannot blind
# them and they are not checked. `allow_unblinded_data: true` (top level) opts a config out.
BLIND_YEARS = {"2024", "2025"}

def require_blind(years, blind, what):
    years = sorted({str(y) for y in years} & BLIND_YEARS)
    if years and blind is not True and not config.get('allow_unblinded_data', False):
        raise ValueError(f"{what}: data years {years} must be blinded -- set blind: true (or "
                         f"allow_unblinded_data: true at the top level to opt out deliberately)")


def enable_svb_on_the_fly(cfg_config, svb_model, blind=False):
    """Evaluate the analysis SvB on the fly in a processor config (the M.7 / D.6 recipe): a friend
    takes precedence over the classifier (load_SvB), so drop the SvB and FvT friends; keep only the
    trigger weights. blind: the processor's SR blinding of four-tag data (SvB ps > 0.8); synthetic
    samples and MC are never blinded by the processor."""
    if not svb_model:
        raise ValueError("SvB on the fly needs inputs.SvB_model")
    cfg_config['friends'] = {k: v for k, v in (cfg_config.get('friends') or {}).items()
                             if not (k.startswith('SvB') or k.startswith('FvT'))}
    cfg_config.update({'run_SvB': True, 'SvB': None,
                       'SvB_MA': [{'path': svb_model, 'name': 'Final'}],
                       'apply_FvT': False,
                       'friends_include': ['trigWeight'],
                       'blind': bool(blind)})
    return cfg_config


def _set_setting_option(setting_list, module_name, key, value):
    """Set `key: value` inside a classifier setting module's option list."""
    for mod in setting_list:
        if isinstance(mod, dict) and mod.get("module") == module_name:
            opts = mod.setdefault("option", [])
            for item in opts:
                if isinstance(item, dict) and key in item:
                    item[key] = value
                    return
            opts.append({key: value})
            return
    setting_list.append({"module": module_name, "option": [{key: value}]})


def _replace_or_append_flag(opts, prefix, replacement):
    """Filter out flags matching `prefix` and append `replacement`."""
    filtered = [o for o in opts if not (isinstance(o, str) and (o == prefix or o.startswith(prefix + " ")))]
    filtered.append(replacement)
    return filtered


def apply_test_classifier_settings(wfs_dir, common_path=None, year_eras=None):
    """Normalize classifier common.yml, train.yml, and evaluate.yml for fast CPU CI test=true runs."""
    os.environ["MKL_CBWR"] = "COMPATIBLE"
    os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    if common_path and os.path.exists(common_path):
        with open(common_path) as f:
            cdata = yaml.safe_load(f) or {}
        setting = cdata.setdefault("setting", [])
        _set_setting_option(setting, "ml.DataLoader", "num_workers", 0)
        _set_setting_option(setting, "runtime.Torch", "n_threads", 1)
        _set_setting_option(setting, "runtime.Torch", "deterministic_algorithm", True)
        _set_setting_option(setting, "ROOT", "friend_allow_missing", True)
        if isinstance(year_eras, dict) and year_eras:
            _set_setting_option(setting, "cms.CollisionData", "eras", {str(k): list(v) for k, v in year_eras.items()})
            _set_setting_option(setting, "cms.CollisionData", "years", [str(k) for k in year_eras.keys()])
            if len(year_eras) <= 1:
                existing_anc = None
                for mod in setting:
                    if isinstance(mod, dict) and mod.get("module") == "HCR.InputBranch":
                        for item in mod.get("option") or []:
                            if isinstance(item, dict) and "feature_ancillary" in item:
                                existing_anc = item["feature_ancillary"]
                                break
                if isinstance(existing_anc, list):
                    new_anc = [f for f in existing_anc if f != "year"]
                else:
                    new_anc = ["xW", "nSelJets", "xbW"]
                _set_setting_option(setting, "HCR.InputBranch", "feature_ancillary", new_anc)
        _set_setting_option(setting, "monitor.Log", "forward_exception", False)
        _set_setting_option(setting, "monitor.Log", "exit_on_exception", True)
        _set_setting_option(setting, "monitor.Monitor", "enable", False)
        _atomic_write_yaml(common_path, cdata)

    train_path = os.path.join(wfs_dir, "train.yml")
    if os.path.exists(train_path):
        with open(train_path) as f:
            twf = yaml.safe_load(f) or {}
        if isinstance(twf.get("main"), dict):
            twf["main"]["option"] = ["--device cpu", "--max-loaders 1", "--max-trainers 2"]
        active_years = {str(k) for k in year_eras} if isinstance(year_eras, dict) and year_eras else None
        for entry in twf.get("dataset") or []:
            if not isinstance(entry, dict) or not isinstance(entry.get("option"), list):
                continue
            opts = _replace_or_append_flag(entry["option"], "--max-workers", "--max-workers 1")
            opts = _replace_or_append_flag(opts, "--test-files", "--test-files 1")
            opts = _replace_or_append_flag(opts, "--test-entries", "--test-entries 30000")
            opts = _replace_or_append_flag(opts, "--preserve-order", "--preserve-order")
            if active_years is not None:
                filtered_opts = []
                for o in opts:
                    if isinstance(o, str) and o.startswith("--JCM-weight year:"):
                        tokens = o.split()
                        yr = tokens[1].split(":", 1)[1] if len(tokens) > 1 and ":" in tokens[1] else ""
                        if yr and yr not in active_years:
                            continue
                    filtered_opts.append(o)
                opts = filtered_opts
            if entry.get("module") in ("HCR.SvB.Signal", "HCR.SvB_lowpt.Signal"):
                opts = _replace_or_append_flag(opts, "--mc-processes", "--mc-processes ggF")
                opts = _replace_or_append_flag(opts, "--ggf-load-kl", "--ggf-load-kl 1.0")
            entry["option"] = opts
        for entry in twf.get("model") or []:
            if not isinstance(entry, dict) or not isinstance(entry.get("option"), list):
                continue
            opts = list(entry["option"])
            has_kfolds = any(isinstance(o, str) and (o == "--kfolds" or o.startswith("--kfolds ")) for o in opts)
            if has_kfolds:
                opts = ["--kfolds 2" if (isinstance(o, str) and (o == "--kfolds" or o.startswith("--kfolds "))) else o for o in opts]
            else:
                opts.insert(0, "--kfolds 2")
            is_hcr_model = str(entry.get("module", "")).startswith(("HCR.", "HCR_lowpt."))
            if is_hcr_model:
                gb_updated = False
                for idx, o in enumerate(opts):
                    if isinstance(o, str) and o == "--ghost-batch":
                        if idx + 1 < len(opts) and isinstance(opts[idx + 1], dict):
                            opts[idx + 1]["n_batches"] = 16
                            gb_updated = True
                            break
                if not gb_updated:
                    kf_idx = next(
                        (i for i, o in enumerate(opts) if isinstance(o, str) and (o == "--kfolds" or o.startswith("--kfolds "))),
                        -1,
                    )
                    opts.insert(kf_idx + 1, "--ghost-batch")
                    opts.insert(kf_idx + 2, {"n_batches": 16})
            is_fvt = any(
                "HCR.FvT" in str(e.get("module", ""))
                for e in (twf.get("dataset") or [])
                if isinstance(e, dict)
            )
            is_multi_era_fvt = bool(active_years and len(active_years) > 1) and is_fvt
            is_single_year_fvt = bool(active_years and len(active_years) == 1) and is_fvt
            is_lowpt_run3_fvt = bool(active_years and any("202" in y for y in active_years)) and any(
                "HCR.FvT_lowpt" in str(e.get("module", ""))
                for e in (twf.get("dataset") or [])
                if isinstance(e, dict)
            )
            test_epochs = 10 if is_lowpt_run3_fvt else (5 if is_single_year_fvt else (3 if is_multi_era_fvt else 1))
            train_bs = 256
            prev_flag = ""
            for item in opts:
                if isinstance(item, str):
                    prev_flag = item
                elif isinstance(item, dict) and "epoch" in item:
                    if prev_flag.startswith("--finetuning"):
                        item["epoch"] = 1
                        item["bs_init"] = min(int(item.get("bs_init", 256)), 256)
                        item["lr_init"] = min(float(item.get("lr_init", 1e-4)), 1e-4)
                    else:
                        item["epoch"] = test_epochs
                        item["bs_init"] = min(int(item.get("bs_init", train_bs)), train_bs)
                        item["lr_init"] = min(float(item.get("lr_init", 1e-2)), 2e-3)
                        if is_fvt and "FixedStep" in prev_flag:
                            item["bs_scale"] = 1.0
            entry["option"] = opts
        _atomic_write_yaml(train_path, twf)

    eval_path = os.path.join(wfs_dir, "evaluate.yml")
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            ewf = yaml.safe_load(f) or {}
        if isinstance(ewf.get("main"), dict):
            ewf["main"]["option"] = ["--max-evaluators 2", "--device cpu"]
        for entry in ewf.get("dataset") or []:
            if not isinstance(entry, dict) or not isinstance(entry.get("option"), list):
                continue
            opts = _replace_or_append_flag(entry["option"], "--max-workers", "--max-workers 1")
            opts = _replace_or_append_flag(opts, "--test-files", "--test-files 1")
            # 2x test chunksize headroom so CommonEval.evaluate clamps each file to Phase B.2
            # HCR_input's exact [0, M_i) chunk-0 range (matching Phase F.1 1-to-1) while still
            # bounding standalone EOS evaluations.
            opts = _replace_or_append_flag(opts, "--test-entries", "--test-entries 60000")
            opts = _replace_or_append_flag(opts, "--preserve-order", "--preserve-order")
            if entry.get("module") in ("HCR.SvB.Eval", "HCR.SvB_lowpt.Eval"):
                opts = _replace_or_append_flag(opts, "--mc-processes", "--mc-processes ttbar ggF")
                opts = _replace_or_append_flag(opts, "--ggf-load-kl", "--ggf-load-kl 1.0")
            entry["option"] = opts
        for entry in ewf.get("analysis") or []:
            if isinstance(entry, dict) and isinstance(entry.get("option"), list):
                entry["option"] = [
                    "--workers 1" if (isinstance(o, str) and (o == "--workers" or o.startswith("--workers "))) else o
                    for o in entry["option"]
                ]
        _set_setting_option(ewf.setdefault("setting", []), "ml.DataLoader", "num_workers", 0)
        _atomic_write_yaml(eval_path, ewf)
