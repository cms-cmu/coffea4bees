"""CoReNet ONNX on-the-fly evaluator for Coffea analysis processors (e.g. full_syst JES/JMR shifts).

Follows the ``FeynNet.py`` pattern:
- Lazy ``onnxruntime.InferenceSession`` initialization on workers (picklable across Dask/Condor).
- Pure NumPy input construction and ``Squares`` k-fold splitting — zero PyTorch import on workers.
- Supports both local and remote (``root://``) model paths via ``fsspec``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import awkward as ak
import fsspec
import numpy as np
import numpy.typing as npt
from src.math_tools.random import Squares
from src.storage.eos import EOS

log = logging.getLogger(__name__)


def _sidecar_json(onnx_path: str) -> str:
    if onnx_path.endswith(".onnx"):
        return onnx_path.removesuffix(".onnx") + ".json"
    return f"{onnx_path}.json"


def _fsspec_exists(path: str) -> bool:
    try:
        fs, rpath = fsspec.core.url_to_fs(path)
        return fs.exists(rpath)
    except Exception:
        return False


def _resolve_onnx_entries(paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve ``HCRModelMetadata`` entries (``result.json`` + ``name``) or direct ``.onnx`` entries.

    Each returned dict has keys: ``onnx``, ``json``, ``kfolds``, ``offset``, and optional ``seed``.
    Returns an empty list if any entry does not resolve to an existing CoReNet ``.onnx`` + ``.json`` pair.
    """
    if not isinstance(paths, list) or not paths:
        return []

    resolved: list[dict[str, Any]] = []
    for entry in paths:
        if not isinstance(entry, dict) or "path" not in entry:
            return []
        path = str(entry["path"])

        # Direct .onnx entry (e.g. unit tests or standalone configs)
        if path.endswith(".onnx"):
            jpath = str(entry.get("json") or _sidecar_json(path))
            if not (_fsspec_exists(path) and _fsspec_exists(jpath)):
                return []
            item = {
                "onnx": path,
                "json": jpath,
                "kfolds": int(entry.get("kfolds", 1)),
                "offset": int(entry.get("offset", 0)),
            }
            if "seed" in entry and entry["seed"] is not None:
                item["seed"] = entry["seed"]
            resolved.append(item)
            continue

        # Standard barista result.json entry: {"path": ".../result.json", "name": "Final" | "Final_onnx"}
        name = entry.get("name", "Final")
        try:
            with fsspec.open(path, "rt") as f:
                data = json.load(f)
        except Exception:
            return []

        results = data.get("models", [])
        if not results:
            return []

        parent = EOS(path).parent
        for result in results:
            metadata = result.get("metadata", {})
            if ("kfolds" not in metadata) or ("offset" not in metadata):
                continue

            history = result.get("history", [])
            m_path: str | None = None
            onnx_stage_path: str | None = None

            for stage in history[::-1]:
                if stage.get("stage") != "Output":
                    continue
                sname = stage.get("name")
                spath = stage.get("path")
                if not spath:
                    continue
                full = str(parent / spath) if stage.get("relative", False) else str(spath)
                if sname == name and m_path is None:
                    m_path = full
                if sname == "Final_onnx" and onnx_stage_path is None:
                    onnx_stage_path = full

            # Prefer explicit .onnx match, then Final_onnx stage, then sibling <stem>.onnx
            onnx_path: str | None = None
            if m_path and m_path.endswith(".onnx"):
                onnx_path = m_path
            elif onnx_stage_path and onnx_stage_path.endswith(".onnx"):
                onnx_path = onnx_stage_path
            elif m_path and m_path.endswith(".pkl"):
                cand = m_path.removesuffix(".pkl") + ".onnx"
                if _fsspec_exists(cand):
                    onnx_path = cand

            if not onnx_path:
                return []
            jpath = _sidecar_json(onnx_path)
            if not (_fsspec_exists(onnx_path) and _fsspec_exists(jpath)):
                return []

            item = {
                "onnx": onnx_path,
                "json": jpath,
                "kfolds": int(metadata["kfolds"]),
                "offset": int(metadata["offset"]),
            }
            if "seed" in metadata and metadata["seed"] is not None:
                item["seed"] = metadata["seed"]
            resolved.append(item)

    return resolved


def is_corenet_onnx(paths: Any) -> bool:
    """Return True if ``paths`` resolves to CoReNet ONNX models with sidecar JSON metadata."""
    entries = _resolve_onnx_entries(paths)
    if not entries:
        return False
    try:
        with fsspec.open(entries[0]["json"], "rt") as f:
            meta = json.load(f)
        return meta.get("format") == "corenet_onnx" or (
            "classes" in meta and "inputs" in meta and "outputs" in meta
        )
    except Exception:
        return False


class _FoldMask:
    """Pure-NumPy validation fold mask matching ``src.classifier.ml.skimmer.{KFold, RandomKFold}``."""

    def __init__(self, kfolds: int, offset: int, seed: Any = None):
        self.kfolds = int(kfolds)
        self.offset = int(offset)
        self.seed = seed

    def __call__(self, event_ids: npt.NDArray[np.uint64]) -> npt.NDArray[np.bool_]:
        if self.kfolds <= 1:
            return np.ones(len(event_ids), dtype=bool)
        if self.seed is None:
            return (event_ids % self.kfolds) == self.offset
        rng = Squares(self.seed)
        hashed = rng.uint64(event_ids.reshape(-1, 1))
        return (hashed % self.kfolds) == self.offset


class CoReNetEnsemble:
    """K-fold CoReNet ``onnxruntime`` ensemble for CPU on-the-fly evaluation.

    Matches the ``HCREnsemble`` / ``FeynNetEnsemble`` callable contract:
    ``c_score, q_score = ensemble(events)`` where ``c_score`` has shape ``(N, n_classes)``
    and ``q_score`` has shape ``(N, n_views)`` (or ``(N, 3)`` zeros when single-view).
    """

    _year_pattern = re.compile(r"\w*(?P<year>\d{2}).*")

    def __init__(self, paths: list[dict[str, Any]]):
        entries = _resolve_onnx_entries(paths)
        if not entries:
            raise ValueError(f"CoReNetEnsemble: no CoReNet ONNX models found for {paths!r}")

        self._entries = entries
        self._metas: list[dict[str, Any]] = []
        self._folds: list[_FoldMask] = []
        for entry in entries:
            with fsspec.open(entry["json"], "rt") as f:
                self._metas.append(json.load(f))
            self._folds.append(
                _FoldMask(entry["kfolds"], entry["offset"], entry.get("seed"))
            )

        ref = self._metas[0]
        self.classes: list[str] = list(ref["classes"])
        self.views: list[str] | None = ref.get("views")
        self.roles: dict[str, str] = dict(ref.get("roles") or {"b": "CanJet", "other": "NotCanJet"})
        self.input_meta: dict[str, Any] = dict(ref.get("input") or {})
        self.ancillary: list[str] = list(self.input_meta.get("feature_ancillary", []))
        self.feature_canjet: list[str] = [
            f.removeprefix("CanJet_")
            for f in self.input_meta.get("feature_CanJet", ["pt", "eta", "phi", "mass"])
        ]
        self.feature_notcanjet: list[str] = [
            f.removeprefix("NotCanJet_")
            for f in self.input_meta.get(
                "feature_NotCanJet", ["pt", "eta", "phi", "mass", "isSelJet"]
            )
        ]
        self.n_othjets: int = int(self.input_meta.get("n_NotCanJet", 8))

        self._reindexes: list[list[int] | None] = []
        for meta in self._metas:
            m_classes = list(meta["classes"])
            if m_classes == self.classes:
                self._reindexes.append(None)
            elif set(self.classes) <= set(m_classes):
                self._reindexes.append([m_classes.index(c) for c in self.classes])
            else:
                raise ValueError(
                    f"CoReNetEnsemble: classes mismatch across folds: expected {self.classes}, got {m_classes}"
                )
            m_input = meta.get("input") or {}
            for k in ("feature_ancillary", "n_NotCanJet"):
                if m_input.get(k) != self.input_meta.get(k):
                    raise ValueError(
                        f"CoReNetEnsemble: {k} mismatch across folds: "
                        f"{self.input_meta.get(k)} vs {m_input.get(k)}"
                    )

        # Sessions are created lazily on first worker call (ort.InferenceSession is not picklable)
        self._sessions = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sessions"] = None
        return state

    def _ensure_sessions(self):
        if self._sessions is not None:
            return
        import onnxruntime as ort

        options = ort.SessionOptions()
        if os.environ.get("OMP_NUM_THREADS") == "1":
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1

        sessions = []
        for entry in self._entries:
            with fsspec.open(entry["onnx"], "rb") as f:
                onnx_bytes = f.read()
            sessions.append(
                ort.InferenceSession(
                    onnx_bytes, options, providers=["CPUExecutionProvider"]
                )
            )
        self._sessions = sessions

    @classmethod
    def get_year(cls, year: str) -> float:
        if match := cls._year_pattern.fullmatch(year):
            return float(match.group("year"))
        raise ValueError(f"Invalid year: {year}")

    def _build_inputs(self, event: ak.Array) -> dict[str, npt.NDArray[np.float32]]:
        n = len(event)
        expected_shapes = self._metas[0].get("inputs", {})
        feeds: dict[str, npt.NDArray[np.float32]] = {}

        for role, batch_key in self.roles.items():
            shape = expected_shapes.get(role)
            if batch_key == "CanJet":
                n_feat = len(self.feature_canjet)
                n_slots = int(shape[2]) if shape and len(shape) == 3 else 4
                n_ch = int(shape[1]) if shape and len(shape) == 3 else (n_feat + 1)
                arr = np.empty((n, n_ch, n_slots), dtype=np.float32)
                for i, feat in enumerate(self.feature_canjet):
                    arr[:, i, :] = np.asarray(ak.to_numpy(event.canJet[feat]), dtype=np.float32)
                if n_ch == n_feat + 1:
                    arr[:, n_feat, :] = 1.0
                feeds[role] = arr
            elif batch_key == "NotCanJet":
                n_feat = len(self.feature_notcanjet)
                n_slots = int(shape[2]) if shape and len(shape) == 3 else self.n_othjets
                arr = np.full((n, n_feat, n_slots), -1.0, dtype=np.float32)
                for i, feat in enumerate(self.feature_notcanjet):
                    padded = ak.fill_none(
                        ak.to_regular(
                            ak.pad_none(event.notCanJet_coffea[feat], target=n_slots, clip=True)
                        ),
                        -1.0,
                    )
                    arr[:, i, :] = np.asarray(ak.to_numpy(padded), dtype=np.float32)
                feeds[role] = arr
            else:
                raise ValueError(
                    f"CoReNetEnsemble: unsupported role mapping {role!r} -> {batch_key!r}"
                )

        if "event" in expected_shapes and self.ancillary:
            a = np.zeros((n, len(self.ancillary)), dtype=np.float32)
            event_year = str(event.metadata["year"])
            for i, feat in enumerate(self.ancillary):
                if feat.startswith("year_"):
                    a[:, i] = 1.0 if event_year == feat[len("year_") :] else 0.0
                elif feat == "year":
                    a[:, i] = self.get_year(event_year)
                elif feat == "nSelJets":
                    a[:, i] = np.asarray(ak.to_numpy(event.nJet_selected), dtype=np.float32)
                elif feat == "nSelJets_lowpt":
                    a[:, i] = np.asarray(ak.to_numpy(event.nSelJets_lowpt), dtype=np.float32)
                elif feat == "xW":
                    a[:, i] = np.asarray(ak.to_numpy(event.xW), dtype=np.float32)
                elif feat == "xbW":
                    a[:, i] = np.asarray(ak.to_numpy(event.xbW), dtype=np.float32)
                elif feat in event.fields:
                    a[:, i] = np.asarray(ak.to_numpy(event[feat]), dtype=np.float32)
                else:
                    raise ValueError(
                        f"CoReNetEnsemble: unsupported ancillary feature {feat!r}"
                    )
            feeds["event"] = a

        return feeds

    def __call__(self, event: ak.Array) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        n = len(event)
        n_classes = len(self.classes)
        n_views = len(self.views) if self.views else 3

        if n == 0:
            return (
                np.zeros((0, n_classes), dtype=np.float32),
                np.zeros((0, n_views), dtype=np.float32),
            )

        self._ensure_sessions()
        feeds = self._build_inputs(event)
        event_ids = np.asarray(ak.to_numpy(event.event), dtype=np.uint64)

        c_accum = np.zeros((n, n_classes), dtype=np.float32)
        q_accum = np.zeros((n, n_views), dtype=np.float32)
        counts = np.zeros(n, dtype=np.int32)

        for sess, meta, fold_mask_fn, reindex in zip(
            self._sessions, self._metas, self._folds, self._reindexes
        ):
            mask = fold_mask_fn(event_ids)
            if not np.any(mask):
                continue

            feed_names = [i.name for i in sess.get_inputs()]
            ort_feeds = {
                k: np.ascontiguousarray(feeds[k][mask])
                for k in feed_names
                if k in feeds
            }
            out_names = meta["outputs"]
            raw_outputs = sess.run(out_names, ort_feeds)
            out_map = dict(zip(out_names, raw_outputs))

            c_prob = np.asarray(out_map["class_probabilities"], dtype=np.float32)
            if reindex is not None:
                c_prob = c_prob[:, reindex]
            c_accum[mask] += c_prob

            view_key = next((k for k in out_names if k.startswith("views_")), None)
            if view_key is not None:
                q_prob = np.asarray(out_map[view_key], dtype=np.float32)
                q_accum[mask, : q_prob.shape[1]] += q_prob

            counts[mask] += 1

        denom = np.maximum(counts, 1).astype(np.float32)[:, np.newaxis]
        c_score = c_accum / denom
        q_score = q_accum / denom
        return c_score, q_score
