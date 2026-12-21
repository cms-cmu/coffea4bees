from __future__ import annotations

import operator as op
from fractions import Fraction
from functools import partial, reduce
from typing import TYPE_CHECKING

from src.classifier.config.setting.df import Columns
from src.classifier.config.state.label import MultiClass
from src.classifier.task import ArgParser, converter, parse

from . import _group, _picoAOD
from ._common import CommonEval, CommonTrain

if TYPE_CHECKING:
    import pandas as pd


def _reweight_bkg(df: pd.DataFrame, branch: str = "FvT", pd3_floor: float = 0.0):
    """Scale the event weight by ``df[branch]``.

    With ``pd3_floor`` > 0 (FvT only), events with p_d3 below it are reweighted by
    p_m4 / pd3_floor instead of the stored FvT = p_m4 / p_d3, which explodes for the handful of
    outliers an over-confident FvT sends to p_d3 ~ 0 (same floor as the processor's
    FvT_pd3_floor). Events above the floor keep their stored FvT.

    The background reweighting column is configurable (via functools.partial at
    the call site) so variants can reweight by a different per-event weight
    (e.g. MvD for the mixeddata_all background) instead of the default FvT.

    IMPORTANT: this MUST stay a module-level function (used with partial), not a
    closure. The loader sends per-group processors to a ProcessPoolExecutor,
    which pickles them; a nested-function closure is not picklable and silently
    hangs the loader's pool feeder during data loading.
    """
    w = df[branch]
    if pd3_floor > 0:
        low = df["p_d3"] < pd3_floor
        w = w.where(~low, df["p_m4"] / pd3_floor)
    df.loc[:, "weight"] *= w
    return df


def _reweight_bkg_total(df: pd.DataFrame, pd3_floor: float = 0.0):
    """Scale 3b data event weight by ``p_d4 / p_d3`` (total 4b background weight).

    Reweights 3b data directly to the total 4b data density (multijet + ttbar)
    without subtracting p_t4, eliminating negative weights and clamping artifacts.
    With ``pd3_floor`` > 0, floors ``p_d3`` before dividing.

    MUST stay a module-level function (used with partial) for ProcessPoolExecutor pickling.
    """
    pd3 = df["p_d3"]
    if pd3_floor > 0:
        pd3 = pd3.clip(lower=pd3_floor)
    df.loc[:, "weight"] *= df["p_d4"] / pd3
    return df


def _clamp_ttbar_fvt(df: pd.DataFrame):
    """Propagate Phase-F physical clamping (p_t4 <= p_d4) to 4b ttbar MC weights.

    Where FvT predicts p_t4 > p_d4, the multijet weight (p_d4 - p_t4)/p_d3 is
    dropped by _remove_outlier(lo=0.0), clamping p_m4 at 0. Multiplying 4b ttbar MC
    weights by min(1, p_d4 / p_t4) scales the ttbar density from p_t4 down to
    min(p_t4, p_d4) so the total local background density equals p_d4 everywhere.

    MUST stay a module-level function for ProcessPoolExecutor pickling.
    """
    import numpy as np

    pt4 = df["p_t4"].to_numpy()
    pd4 = df["p_d4"].to_numpy()
    safe_pt4 = np.where(pt4 > 0, pt4, 1.0)
    scale = np.where(pt4 > 0, np.clip(pd4 / safe_pt4, 0.0, 1.0), 1.0)
    df.loc[:, "weight"] = df["weight"].to_numpy() * scale
    return df


def _fill_nan(df: pd.DataFrame):
    """Fill NaN in the feature columns with 0 (mirrors ``MvD._fill_nan``).

    The mixeddata_all background carries NaN in ``xW``/``xbW`` (scalar) and in
    the jagged ``NotCanJet_mass`` for some events (e.g. the extreme-MvD-weight
    events kept once ``--weight-outlier-max`` is loosened). NaN makes those
    chunks' awkward columns optional-typed, which mismatches the non-NaN chunks
    and forces the loader's final ``pd.concat`` onto ``ak.concatenate``'s
    ``ak.from_iter`` fallback — element-by-element iteration over ~180M events
    that never finishes. Filling NaN->0 keeps all chunks' types consistent so
    the concat stays on the fast buffer path. Applied to ``source:mixed_all``
    only, exactly like the MvD training.

    MUST stay a module-level function (used with a group processor); a closure
    would not pickle and would hang the loader's process pool.
    """
    import logging

    import numpy as np

    for col in ["xW", "xbW"]:
        if col in df.columns:
            n_nan = df[col].isna().sum()
            if n_nan > 0:
                logging.warning(f"SvB fill_nan: filling {n_nan} NaN in '{col}' with 0")
                df[col] = df[col].fillna(0)

    for col in ["NotCanJet_mass"]:
        if col not in df.columns:
            continue
        if df[col].dtype == "awkward":
            import awkward as ak

            ak_arr = df[col].ak.array
            flat = ak.to_numpy(ak.flatten(ak_arr))
            n_nan = int(np.isnan(flat).sum())
            if n_nan > 0:
                logging.warning(f"SvB fill_nan: filling {n_nan} NaN in jagged '{col}' with 0")
                from awkward_pandas import AwkwardExtensionArray

                filled_flat = np.where(np.isnan(flat), np.float32(0), flat)
                df[col] = AwkwardExtensionArray(ak.unflatten(filled_flat, ak.num(ak_arr)))
        else:
            n_nan = df[col].isna().sum()
            if n_nan > 0:
                logging.warning(f"SvB fill_nan: filling {n_nan} NaN in '{col}' with 0")
                df[col] = df[col].fillna(0)

    return df


class _common_selection:
    ntags: str
    passHLT: bool = False

    def __init__(self, *regions: str):
        self.regions = regions

    def __call__(self, df: pd.DataFrame):
        selection = df[self.ntags] & reduce(op.or_, (df[r] for r in self.regions))
        if self.passHLT:
            selection &= df["passHLT"]
        return df[selection]

    def __repr__(self):
        from src.classifier.df.tools import _iter_str, _type_str

        selections = [self.ntags, *self.regions]
        if self.passHLT:
            selections.append("passHLT")
        return f"{_type_str(self)} {_iter_str(selections)}"


class _data_selection(_common_selection):
    ntags = "threeTag"
    passHLT = True


class _mc_selection(_common_selection):
    ntags = "fourTag"


class _mixed_selection(_common_selection):
    # mixeddata_all background: 4-tag, and NO passHLT (mixeddata_all is already
    # HLT-filtered upstream, unlike the 3-tag detector-data selection).
    ntags = "fourTag"


def _remove_outlier(df: pd.DataFrame, lo: float = 0.0, hi: float = 1.0):
    import logging
    n_total = len(df)
    n_neg = (df["weight"] < lo).sum()
    n_pos = (df["weight"] >= hi).sum()
    if n_neg > 0 or n_pos > 0:
        logging.info(
            f"Outlier removal: removing {n_neg} events with weight < {lo} and "
            f"{n_pos} events with weight >= {hi} out of {n_total} total events."
        )
    return df.loc[(df["weight"] >= lo) & (df["weight"] < hi)]


def _subsample(df: pd.DataFrame, fraction: float, seed: int):
    """Randomly keep ``fraction`` of the events (reproducible via ``seed``).

    Used for the statistics studies (C3/C4): applied uniformly to every group
    so signal, TT and data are all reduced by the same fraction, emulating a
    lower integrated luminosity. ``fraction >= 1`` is a no-op (keeps all rows
    unshuffled), so the nominal training is unaffected.

    MUST stay a module-level function (used with functools.partial); a closure
    would not pickle and would hang the loader's process pool.
    """
    if fraction >= 1.0:
        return df
    return df.sample(frac=fraction, random_state=seed)


class _Train(CommonTrain):
    # Background selection/reweighting knobs. Defaults reproduce the nominal
    # detector-3b + FvT behavior exactly; subclasses (e.g. BackgroundMixed)
    # override them for the mixeddata_all + MvD background.
    _data_selection_cls: type[_common_selection] = _data_selection
    _weight_branch: str = "FvT"

    def _pd3_floor(self) -> float:
        # the p_d3 floor only makes sense for the FvT weight (not e.g. MvD)
        return self.opts.FvT_pd3_floor if self._weight_branch == "FvT" else 0.0

    def _reweight_data_fn(self):
        return partial(_reweight_bkg, branch=self._weight_branch, pd3_floor=self._pd3_floor())

    argparser = ArgParser()
    argparser.add_argument(
        "--regions",
        nargs="+",
        default=["SR"],
        help="Dijet mass regions",
    )
    argparser.add_argument(
        "--FvT-pd3-floor",
        type=float,
        default=0.0,
        help="floor p_d3 when reweighting the background by FvT (0 = off); see _reweight_bkg",
    )
    argparser.add_argument(
        "--clamp-ttbar-fvt",
        action="store_true",
        help="scale 4b ttbar MC weights by min(1, p_d4/p_t4) from FvT friend tree so total background density matches clamped p_d4",
    )
    argparser.add_argument(
        "--subsample",
        default="1",
        help="fraction of events to randomly keep per group (statistics study)."
        " Accepts a float or fraction, e.g. 0.1 or 1/10. Default 1 = keep all.",
    )
    argparser.add_argument(
        "--subsample-seed",
        type=int,
        default=0,
        help="random seed for --subsample (reproducible subset)",
    )
    argparser.add_argument(
        "--weight-outlier-min",
        type=float,
        default=0.0,
        help="lower bound for outlier removal on the (reweighted) event weight",
    )
    argparser.add_argument(
        "--weight-outlier-max",
        type=float,
        default=1.0,
        help="upper bound (exclusive) for outlier removal on the (reweighted) "
        "event weight. Default 1.0 reproduces the historical cut; loosen "
        "(e.g. 10) to keep large-MvD-weight events instead of discarding them.",
    )

    def __init__(self):
        super().__init__()
        self.to_tensor.add("kl", "float32").columns("kl")

    def preprocess_by_group(self):
        import numpy as np

        ps = [
            # Fill NaN in the feature columns for the mixeddata_all background
            # before anything concatenates the loaded chunks (mirrors MvD). See
            # _fill_nan: NaN -> optional-typed awkward chunks -> pd.concat falls
            # back to ak.from_iter and hangs on ~180M events. No-op for groups
            # without the source:mixed_all tag (detector/ttbar/signal).
            _group.fullmatch(
                ("source:mixed_all",),
                processors=[lambda: _fill_nan],
                name="mixed_all fill NaN",
            ),
            _group.regex(
                "label:data",
                [
                    lambda: self._data_selection_cls(*self.opts.regions),
                    lambda: self._reweight_data_fn(),
                ],
                [
                    lambda: _mc_selection(*self.opts.regions),
                ],
            ),
            *(
                [
                    _group.regex(
                        "label:ttbar",
                        [lambda: _clamp_ttbar_fvt],
                    )
                ]
                if getattr(self.opts, "clamp_ttbar_fvt", False)
                else []
            ),
            _group.add_year(),
            _group.add_column(
                key="kl", pattern=r"kl:(?P<kl>.*)", default=np.nan, dtype=float
            ),
            _group.add_single_label({"data": "multijet"}),
            _group.regex(
                r"label:.*",
                [
                    lambda: partial(
                        _remove_outlier,
                        lo=self.opts.weight_outlier_min,
                        hi=self.opts.weight_outlier_max,
                    ),
                    lambda: partial(
                        _subsample,
                        fraction=float(Fraction(self.opts.subsample)),
                        seed=self.opts.subsample_seed,
                    ),
                ],
            ),
        ]

        return list(super().preprocess_by_group()) + ps


class Background(_picoAOD.Background, _Train):
    argparser = ArgParser()
    argparser.add_argument(
        "--norm",
        default=1.0,
        type=converter.float_pos,
        help="normalization factor",
    )

    def __init__(self):
        from src.classifier.df.tools import drop_columns

        super().__init__()
        self.postprocessors.insert(0, partial(self.normalize, norm=self.opts.norm))
        self.preprocessors.append(
            drop_columns(self._weight_branch, *self._pd3_branches(), *self._clamp_branches())
        )

    def _pd3_branches(self):
        return {"p_d3", "p_m4"} if self._pd3_floor() > 0 else set()

    def _clamp_branches(self):
        return {"p_d4", "p_t4"} if self.opts.clamp_ttbar_fvt else set()

    def other_branches(self):
        return super().other_branches() | {self._weight_branch} | self._pd3_branches() | self._clamp_branches()

    @staticmethod
    def normalize(df: pd.DataFrame, norm: float):
        df.loc[:, "weight"] /= df["weight"].sum() / norm
        return df


class BackgroundTotal(_picoAOD.Data, _Train):
    """SvB total background from 3b detector data reweighted by ``p_d4 / p_d3``.

    Drops 4b ttbar MC from training so SvB becomes a 2-class (total background vs signal)
    classifier whose background density matches Phase F's unified ``Bkg4b_from_d3``
    without negative weights or a posteriori ttbar clamping.
    """

    argparser = ArgParser()
    argparser.add_argument(
        "--norm",
        default=1.0,
        type=converter.float_pos,
        help="normalization factor",
    )

    def __init__(self):
        from src.classifier.df.tools import drop_columns

        super().__init__()
        self.postprocessors.insert(0, partial(Background.normalize, norm=self.opts.norm))
        self.preprocessors.append(drop_columns("p_d4", "p_d3"))

    def _reweight_data_fn(self):
        return partial(_reweight_bkg_total, pd3_floor=self._pd3_floor())

    def other_branches(self):
        return super().other_branches() | {"p_d4", "p_d3"}


class BackgroundMixed(Background):
    """SvB background from mixeddata_all (4-tag) reweighted by MvD.

    Differs from the nominal FvT-based ``Background`` only in the selection
    (4-tag, no passHLT) and the per-event reweighting column (MvD). Everything
    else — normalization to ``--norm``, region selection, outlier removal — is
    inherited unchanged. Use with a train config that sets
    ``--data-source mixed_all`` and supplies the MvD weight friend.
    """

    _data_selection_cls = _mixed_selection
    _weight_branch = "MvD"
    # mixeddata_all events are fourTag, so the JCM pseudo-tag weights must be
    # applied on the fourTag flag (the default "threeTag" is a no-op here, which
    # previously left the mixed background un-JCM-weighted). Matches the MvD
    # training's selected_col="fourTag".
    _jcm_selected_col = "fourTag"


def _norm(df: pd.DataFrame, norms: dict[int, float]):
    return df / (df.sum() / norms.get(df.name, 1.0))


class Signal(_Train, _picoAOD.Signal):
    argparser = ArgParser()
    argparser.add_argument(
        "--norm-ignore-kl",
        action="store_true",
        help="group the events by process regardless of kl and normalize each group to 1 (the events are still normalized by kl within each group)",
    )
    argparser.add_argument(
        "--norms-by-label",
        default=None,
        help="normalization factors for each label. if specified, --norm-ignore-kl will be enabled",
    )

    def __init__(self):
        super().__init__()
        norms = self.opts.norms_by_label
        ignore_kl = self.opts.norm_ignore_kl or (norms is not None)
        if norms is not None:
            norms = parse.mapping(norms)
        self.postprocessors.insert(
            0, partial(self.normalize, ignore_kl=ignore_kl, norms=norms)
        )

    def other_branches(self):
        return super().other_branches()

    @staticmethod
    def normalize(df: pd.DataFrame, ignore_kl: bool, norms: dict[str, float]):
        norms = {
            idx: norm
            for label, norm in (norms or {}).items()
            if (idx := MultiClass.index(label)) is not None
        }
        columns = [[Columns.label_index, "kl"]]
        if ignore_kl:
            columns.append([Columns.label_index])
        for col in columns:
            # fmt: off
            df.loc[:, "weight"] = (
                df
                .groupby(col, dropna=False)["weight"]
                .transform(partial(_norm, norms=norms))
            )
            # fmt: on
        return df


class Eval(
    CommonEval,
    _picoAOD.Background,
    _picoAOD.Signal,
): ...
