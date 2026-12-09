import sys as _rb_sys
from pathlib import Path as _rb_Path

_rb_root = next(
    (p for p in (_rb_Path.cwd(), *_rb_Path.cwd().parents) if (p / "src" / "tools" / "config_layering.py").is_file()),
    None,
)
if _rb_root is not None:
    _rb_tools = str(_rb_root / "src" / "tools")
    if _rb_tools not in _rb_sys.path:
        _rb_sys.path.insert(0, _rb_tools)
    from config_layering import resolve_dict_in_place as _rb_resolve_dict_in_place
    _rb_resolve_dict_in_place(config, _rb_root)
