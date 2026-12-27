"""Knowledge: the ground is level."""

from __future__ import annotations

from .base import sensor


@sensor(dim=2, noise=0.04, every=0.5, gives_level=True)
def FlatGround(x):
    """The ground is roughly level, so roll and pitch are about zero.

    ``noise`` is how much they really vary, in radians. Like :class:`NoSideSlip`
    this is knowledge and is applied every ``every`` seconds.
    """
    return x.rotation[2, :2]  # the forward and left axes point neither up nor down
