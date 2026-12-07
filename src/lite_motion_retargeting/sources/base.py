"""The take as its source publishes it, which the base layer of a segment holds."""

from typing import NamedTuple

import numpy as np


class Base(NamedTuple):
    """The data of one take, as published, for ``layers.write_base``."""

    #: Static values, such as the joints and the offsets of a BVH skeleton.
    info: dict
    #: Arrays with one row per source frame, NaN where the source has no value.
    channels: dict[str, np.ndarray]
    #: Hz.
    rate: float
