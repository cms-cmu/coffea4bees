from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable

from src.classifier.config.setting.HCR import Input, Output
from src.classifier.task import ArgParser, parse

from src.classifier.config.model._kfold import KFoldEval, KFoldTrain

_SCHEDULER = "src.classifier.config.scheduler"


if TYPE_CHECKING:
    from src.classifier.ml import BatchType
    from src.classifier.ml.benchmarks.multiclass import ROC
    from src.classifier.ml.skimmer import Splitter
    from torch import Tensor

ROC_BIN = (1000, 0, 1)


def roc_nominal_selection(batch: BatchType):
    return {
        "y_pred": batch[Output.class_prob],
        "y_true": batch[Input.label],
        "weight": batch[Input.weight],
    }


class HCRTrain(KFoldTrain):
    model: str
    loss: Callable[[BatchType], Tensor]
    rocs: Iterable[ROC] = ()

    argparser = ArgParser()
    argparser.add_argument(
        "--network",
        type=parse.mapping,
        default="",
        help="CoReNet event description, e.g. file:##coffea4bees/classifier/config/corenet/HH4b.yml. "
        "When given, the network is a CoReNet (the external corenet package) instead of HCR; "
        f"everything else is unchanged {parse.EMBED}",
    )
    argparser.add_argument(
        "--inputs",
        type=parse.mapping,
        default="{b: CanJet, other: NotCanJet}",
        help=f"with --network: role -> batch key (names of the Input setting) {parse.EMBED}",
    )
    argparser.add_argument(
        "--architecture",
        type=parse.mapping,
        default="",
        help="HCR architecture; with --network, overrides of the event description "
        f"(n_features, attention, use_attention_gate, use_kv_proj) {parse.EMBED}",
    )
    argparser.add_argument(
        "--ghost-batch",
        type=parse.mapping,
        default="",
        help=f"ghost batch normalization configuration {parse.EMBED}",
    )
    argparser.add_argument(
        "--training",
        nargs="+",
        default=["FixedStep"],
        metavar=("CLASS", "KWARGS"),
        help=f"training scheduler {parse.EMBED}",
    )
    argparser.add_argument(
        "--finetuning",
        nargs="+",
        default=[],
        metavar=("CLASS", "KWARGS"),
        help=f"fine-tuning scheduler {parse.EMBED}",
    )
    argparser.add_argument(
        "--fit-quality-floor",
        type=float,
        default=1e-6,
        help="lower bound on the source probability (p_d3 for FvT, p_mix4 for MvD) in the "
             "fit-quality benchmark's transfer weight; set it to the analysis floor "
             "(FvT_pd3_floor / mvd_pmix4_floor) to benchmark the weights the analysis applies",
    )
    argparser.add_argument(
        "--layer-norm",
        action="store_true",
        default=False,
        help="CoReNet LAYERNORM-FAST mode: SB-only frozen input embedders, direct dim=1 "
             "ChannelLayerNorm on hidden GhostBatchNorm1d layers (features > 2), and frozen "
             "identity on F<=2 attention score GBN layers (batch-independent, CUDA-Graph safe)",
    )
    argparser.add_argument(
        "--no-skim-sb-only",
        action="store_true",
        default=False,
        help="with --layer-norm: skim all training regions instead of SB only "
             "(required for SR-only tasks such as SvB/SvB_MA)",
    )
    argparser.add_argument(
        "--pretrained-weights",
        default="",
        help="directory containing pretrained .pkl files named with _offset{N}_. "
             "The file matching the current training offset is loaded as weight initialization. "
             "If empty, training starts from random weights.",
    )

    def initializer(self, splitter: Splitter, **kwargs):
        from src.classifier.ml.models.HCR import (
            GBNSchedule,
            HCRArch,
            HCRBenchmarks,
            HCRTraining,
        )

        if self.opts.network:
            arch = HCRArch(
                loss=self.loss,
                network=self.opts.network,
                inputs={
                    role: getattr(Input, key) if hasattr(Input, key) else key
                    for role, key in (self.opts.inputs or {}).items()
                },
                architecture=self.opts.architecture or None,
                layer_norm=bool(self.opts.layer_norm),
                skim_sb_only=(False if self.opts.no_skim_sb_only else None),
            )
        else:
            if self.opts.layer_norm:
                raise ValueError("--layer-norm requires --network (CoReNet)")
            arch = HCRArch(**({"loss": self.loss} | self.opts.architecture))
        gbn = GBNSchedule(**self.opts.ghost_batch)
        training = parse.instance(self.opts.training, _SCHEDULER)
        finetuning = parse.instance(self.opts.finetuning, _SCHEDULER)

        return HCRTraining(
            arch=arch,
            ghost_batch=gbn,
            cross_validation=splitter,
            training_schedule=training,
            finetuning_schedule=finetuning,
            benchmarks=HCRBenchmarks(
                rocs=self.rocs,
                fit_quality=getattr(self, "fit_quality", ()),
            ),
            model=self.model,
            pretrained_weights=self.opts.pretrained_weights or None,
            **kwargs,
        )


class HCREval(KFoldEval):
    model: str
    output_definition: Callable[[BatchType], BatchType]

    def initializer(self, model, splitter, **kwargs):
        from src.classifier.ml.models.HCR import HCREvaluation

        return HCREvaluation(
            saved_model=model,
            cross_validation=splitter,
            output_definition=self.output_definition,
            model=self.model,
            **kwargs,
        )

    def multi_initializer(self, models, **kwargs):
        from src.classifier.ml.models.HCR import HCRMultiEvaluation

        return HCRMultiEvaluation(
            models=models,
            output_definition=self.output_definition,
            model=self.model,
            **kwargs,
        )
