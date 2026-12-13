from __future__ import annotations

from typing import TYPE_CHECKING

from src.classifier.config.setting.HCR import Input, MassRegion, Output
from src.classifier.config.state.label import MultiClass
from src.classifier.task import ArgParser

from .._HCR import ROC_BIN, HCREval, HCRTrain, roc_nominal_selection

if TYPE_CHECKING:
    from src.classifier.ml import BatchType


def _roc_data_selection(batch: BatchType):
    import torch

    is_data = batch[Input.label].new(MultiClass.indices("d4", "d3"))
    is_data = torch.isin(batch[Input.label], is_data)
    if Input.region in batch:
        is_d4_sr = (batch[Input.label] == MultiClass.index("d4")) & (
            (batch[Input.region] & MassRegion.SR) != 0
        )
        is_data = is_data & ~is_d4_sr
    return {
        "y_pred": batch[Output.class_prob][is_data],
        "y_true": batch[Input.label][is_data],
        "weight": batch[Input.weight][is_data],
    }


def _roc_data_sb_selection(batch: BatchType):
    import torch

    is_data = batch[Input.label].new(MultiClass.indices("d4", "d3"))
    is_data = torch.isin(batch[Input.label], is_data)
    is_sb = (batch[Input.region] & MassRegion.SB) != 0 if Input.region in batch else torch.ones_like(is_data)
    mask = is_data & is_sb
    return {
        "y_pred": batch[Output.class_prob][mask],
        "y_true": batch[Input.label][mask],
        "weight": batch[Input.weight][mask],
    }


def _roc_ttbar_sb_selection(batch: BatchType):
    import torch

    is_sb = (batch[Input.region] & MassRegion.SB) != 0 if Input.region in batch else torch.ones(len(batch[Input.label]), dtype=torch.bool, device=batch[Input.label].device)
    return {
        "y_pred": batch[Output.class_prob][is_sb],
        "y_true": batch[Input.label][is_sb],
        "weight": batch[Input.weight][is_sb],
    }


def _roc_ttbar_sr_selection(batch: BatchType):
    import torch

    is_sr = (batch[Input.region] & MassRegion.SR) != 0 if Input.region in batch else torch.zeros(len(batch[Input.label]), dtype=torch.bool, device=batch[Input.label].device)
    if "d4" in MultiClass.labels:
        is_sr = is_sr & (batch[Input.label] != MultiClass.index("d4"))
    return {
        "y_pred": batch[Output.class_prob][is_sr],
        "y_true": batch[Input.label][is_sr],
        "weight": batch[Input.weight][is_sr],
    }


class Train(HCRTrain):
    argparser = ArgParser(description="Train FvT")
    argparser.add_argument(
        "--equal-year-weights",
        action="store_true",
        default=False,
        help="Normalize training loss weights per year_* one-hot column in Input.ancillary so each year contributes equally.",
    )
    model = "FvT"

    @staticmethod
    def _loss_impl(
        batch: BatchType,
        year_cols: tuple[int, ...] = (),
    ):
        import torch
        import torch.nn.functional as F

        # get tensors
        c_score = batch[Output.class_raw]
        weight = batch[Input.weight].clamp(min=0)
        label = batch[Input.label]
        is_SR = (batch[Input.region] & MassRegion.SR) != 0

        # remove 4b data contribution from SR (static-shape, sync-free for CUDA Graphs)
        d4 = MultiClass.index("d4")
        is_d4_SR = is_SR & (label == d4)
        valid_SR = is_SR & ~is_d4_SR

        ce_sb = F.cross_entropy(c_score, label, reduction="none")
        c_score_no_d4 = torch.cat([c_score[:, :d4], c_score[:, d4 + 1 :]], dim=1)
        no_d4_y = torch.where(label > d4, label - 1, label)
        no_d4_y = torch.where(is_d4_SR, torch.zeros_like(no_d4_y), no_d4_y)
        ce_sr = F.cross_entropy(c_score_no_d4, no_d4_y, reduction="none")

        cross_entropy = torch.where(
            valid_SR, ce_sr, torch.where(is_SR, torch.zeros_like(ce_sb), ce_sb)
        )
        loss_weight = torch.where(is_d4_SR, torch.zeros_like(weight), weight)
        if year_cols:
            year_oh = batch[Input.ancillary][:, year_cols]
            year_w = (year_oh * loss_weight.unsqueeze(1)).sum(dim=0)
            evt_year_w = (year_oh * year_w.unsqueeze(0)).sum(dim=1)
            has_year = (year_oh.sum(dim=1) > 0) & (evt_year_w > 0)
            loss_weight = torch.where(
                has_year,
                loss_weight / evt_year_w.clamp(min=1e-12),
                loss_weight,
            )
        loss = (cross_entropy * loss_weight).sum() / loss_weight.sum().clamp(min=1e-12)

        return loss

    @property
    def loss(self):
        if not self.opts.equal_year_weights:
            return self._loss_impl
        from functools import partial
        from coffea4bees.classifier.config.setting.HCR import InputBranch

        year_cols = tuple(
            i for i, name in enumerate(InputBranch.feature_ancillary) if name.startswith("year_")
        )
        if not year_cols:
            raise ValueError(
                "--equal-year-weights requires year_* one-hot columns in InputBranch.feature_ancillary"
            )
        return partial(self._loss_impl, year_cols=year_cols)

    @property
    def rocs(self):
        from src.classifier.ml.benchmarks.multiclass import ROC

        rocs = [
            ROC(
                name="4b vs 3b data",
                selection=_roc_data_selection,
                bins=ROC_BIN,
                pos=("d4",),
            ),
        ]
        if (d4 := "d4" in MultiClass.labels) and (d3 := "d3" in MultiClass.labels):
            rocs.append(
                ROC(
                    name="4b vs 3b data SB",
                    selection=_roc_data_sb_selection,
                    bins=ROC_BIN,
                    pos=("d4",),
                )
            )
        if "t4" in MultiClass.labels:
            rocs.append(
                ROC(
                    name="4b vs 3b",
                    selection=roc_nominal_selection,
                    bins=ROC_BIN,
                    pos=("d4", "t4"),
                )
            )
        if tts := [tt for tt in ("t3", "t4") if tt in MultiClass.labels]:
            rocs.append(
                ROC(
                    name="ttbar vs data",
                    selection=roc_nominal_selection,
                    bins=ROC_BIN,
                    pos=tts,
                )
            )
            rocs.append(
                ROC(
                    name="ttbar vs data SB",
                    selection=_roc_ttbar_sb_selection,
                    bins=ROC_BIN,
                    pos=tts,
                )
            )
            rocs.append(
                ROC(
                    name="ttbar vs data SR",
                    selection=_roc_ttbar_sr_selection,
                    bins=ROC_BIN,
                    pos=tts,
                )
            )
        return rocs

    @property
    def fit_quality(self):
        from src.classifier.ml.benchmarks.fit_quality import FvTFitQuality

        return [FvTFitQuality(source="d3", source_floor=self.opts.fit_quality_floor)]


class Eval(HCREval):
    model = "FvT"

    @staticmethod
    def output_definition(batch: BatchType):
        output = {
            "q_1234": ...,
            "q_1324": ...,
            "q_1423": ...,
            "p_d4": ...,
            "p_d3": ...,
            "p_data": batch["p_d4"] + batch["p_d3"],
        }
        if "p_t4" in batch:
            p_m4 = batch["p_d4"] - batch["p_t4"]
            output |= {
                "p_t4": ...,
                "p_m4": p_m4,
                "p_4b": batch["p_d4"] + batch["p_t4"],
                "FvT": p_m4 / batch["p_d3"],
            }
            if "p_t3" in batch:
                output |= {
                    "p_t3": ...,
                    "p_m3": batch["p_d3"] - batch["p_t3"],
                    "p_ttbar": batch["p_t4"] + batch["p_t3"],
                    "p_3b": batch["p_d3"] + batch["p_t3"],
                }
            else:
                output |= {
                    "p_ttbar": batch["p_t4"],
                    "p_3b": batch["p_d3"],
                }
        else:
            output |= {
                "FvT": batch["p_d4"] / batch["p_d3"],
            }
        return output
