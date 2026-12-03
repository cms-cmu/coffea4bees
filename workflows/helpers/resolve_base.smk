import os as _rb_os
import yaml as _rb_yaml


def _rb_has_base(obj):
    if isinstance(obj, dict):
        if "base" in obj:
            return True
        return any(_rb_has_base(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_rb_has_base(x) for x in obj)
    return False


def _rb_merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _rb_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _rb_resolve_path(rel_path):
    for root in (_rb_os.getcwd(), _rb_os.path.dirname(_rb_os.getcwd())):
        cand = _rb_os.path.join(root, rel_path)
        if _rb_os.path.exists(cand):
            return _rb_os.path.abspath(cand)
    raise FileNotFoundError(f"resolve_base: base config '{rel_path}' not found")


def _rb_resolve_node(obj, seen):
    if isinstance(obj, list):
        return [_rb_resolve_node(x, seen) for x in obj]
    if not isinstance(obj, dict):
        return obj

    work = dict(obj)
    base_val = work.pop("base", None)
    merged_bases = {}
    if base_val is not None:
        bases = [base_val] if isinstance(base_val, str) else list(base_val)
        for b in bases:
            b_path = _rb_resolve_path(b)
            if b_path in seen:
                raise ValueError(f"resolve_base: cyclic base config '{b}'")
            with open(b_path) as fh:
                b_cfg = _rb_yaml.safe_load(fh) or {}
            b_resolved = _rb_resolve_node(b_cfg, (*seen, b_path))
            merged_bases = _rb_merge(merged_bases, b_resolved)

    resolved_self = {k: _rb_resolve_node(v, seen) for k, v in work.items()}
    return _rb_merge(merged_bases, resolved_self) if merged_bases else resolved_self


if _rb_has_base(config):
    _rb_resolved = _rb_resolve_node(dict(config), ())
    config.clear()
    config.update(_rb_resolved)
