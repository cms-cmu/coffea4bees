import logging
import numpy as np
import awkward as ak

from src.skimmer.picoaod import PicoAOD


class EventModSplitter(PicoAOD):
    """Split an existing PicoAOD into disjoint slices using ``events.event % mod_n``.

    Designed for splitting large MC samples (e.g. 2024 TT_stitched / ttHbb)
    uniformly and proportionally to integrated luminosity across multiple eras.
    """

    def __init__(
        self,
        mod_n: int = 9,
        mod_remainders: list[int] | tuple[int, ...] = (0, 1, 2, 3),
        corrections_metadata: dict = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.mod_n = int(mod_n)
        self.mod_remainders = [int(r) for r in mod_remainders]
        logging.info(
            f"Initialized EventModSplitter with mod_n={self.mod_n}, "
            f"mod_remainders={self.mod_remainders}, pico_base_name={self._pico_base_name}"
        )

    def select(self, events: ak.Array):
        remainders = ak.to_numpy(events.event) % self.mod_n
        mask = np.isin(remainders, self.mod_remainders)
        return ak.Array(mask)
