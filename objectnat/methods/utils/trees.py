"""How trees without measurements look and how much light they let through."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TreeSettings:
    """
    Trees in :func:`get_insolation` and :func:`get_facade_insolation`: sizes used where a tree has no tags of its own,
    and the light that passes through crowns. The defaults suit street trees of middle latitudes.

    Attributes:
        height: Height of a tree in metres, where the tags ``height`` and ``est_height`` are missing.
        crown_diameter: Diameter of the crown in metres, where ``diameter_crown`` is missing.
        crown_base: Where the crown begins, as a fraction of the height, in [0, 1).
        transmittance: Shares of direct light that pass through the middle of a crown with and without leaves, each in
            (0, 1]. Evergreen trees use the first one all year.
        leaf_on: First and last day with leaves, ``"MM-DD"``. The season may include New Year.
        spacing: Distance between trees in rows and groves in metres; ``None`` uses the crown diameter.
        sunlit_threshold: Share of light, in [0, 1], from which a place counts as sunlit in continuous hours.
    """

    height: float = 10.0
    crown_diameter: float = 6.0
    crown_base: float = 0.3
    transmittance: tuple[float, float] = (0.2, 0.6)
    leaf_on: tuple[str, str] = ("05-01", "10-15")
    spacing: float | None = None
    sunlit_threshold: float = 0.5
