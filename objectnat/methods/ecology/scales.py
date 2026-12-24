"""Sizes of the ecological network at the three levels it is drawn: region, city, district."""

from dataclasses import dataclass

import numpy as np

STEP = 3  # routing cells are this many times larger than the cells of land cover


@dataclass(frozen=True)
class NetworkScale:  # pylint: disable=too-many-instance-attributes
    """
    Sizes that decide what counts as an element of the ecological network, in metres and hectares.

    Take a level with :meth:`region`, :meth:`city` or :meth:`district` and change single sizes with
    ``dataclasses.replace``: ``replace(NetworkScale.city(), massif_ha=20)``. The defaults are those of a city.

    Attributes:
        level: Name of the level, written to the ``level`` column of the result.
        cell_size: Cell of the land cover raster; corridors are routed on cells three times larger.
        massif_ha: Smallest area of a core.
        massif_width: Smallest width of a core.
        node_ha: Smallest area of a node, a park for homes far from every core.
        node_width: Smallest width of a node.
        node_reach: Distance within which homes are served by a core or a node.
        node_homes: Floor area of homes, m2, that a node must bring within ``node_reach``.
        band: Width of a corridor; its state is the share of greenery in this band.
        axis_ha: Smallest area of water whose banks are axes.
        bank: Width of such a bank.
        side_ha: Smallest area of land on one side of the water that gets an axis of its own.
        loop_max: Maximum length in metres of a shortcut or a new link from an axis end or park.
        cross_reach: Distance from the network beyond which dense housing gets a cross link.
        cross_homes: Floor area of homes, m2, that a cross link must serve.
        texture: Window in which the density of buildings is judged.
        canal: Shortest river or canal that is an axis whatever its name; 0 to use ``rivers``.
        rivers: Shortest named river or canal that is an axis.
        river_width: Narrowest water whose banks are axes.
        use_reserves: Protected nature is a core even without trees.
        reserve_ha: Protected places from this area are cores whatever their width; 0 to treat them as others.
        wet: Distance from water within which open green land makes cores as woods do.
        use_buildings: ``False`` to take built-up land from the land cover instead of buildings.
        split_ha: A core larger than this is cut along roads and settlements.
        calm_ha: Smallest quiet part left of such a core.
        core_classes: ESA WorldCover classes a core may consist of.
        rail_resistance: Extra resistance of railway land to a corridor.
        yard_resistance: Extra resistance of courtyards: land among houses that is neither a street, a public park nor
            a bank. Courtyards are never nodes.
        turn: What a turn by 90 degrees costs a corridor, in widths of its band times resistance: the larger, the
            straighter.
        industry_run: Longest stretch of a bank inside industry that does not break an axis.
        along_streets: Corridors follow streets; their band is judged without the buildings.
    """

    level: str = "city"
    cell_size: int = 10
    massif_ha: float = 50
    massif_width: float = 200
    node_ha: float = 5
    node_width: float = 60
    node_reach: float = 1_500
    node_homes: float = 350_000
    band: float = 300
    axis_ha: float = 100
    bank: float = 90
    side_ha: float = 4_000
    loop_max: float = 6_000
    cross_reach: float = 1_000
    cross_homes: float = 1_000_000
    texture: float = 200
    canal: float = 0
    rivers: float = 8_000
    river_width: float = 200
    use_reserves: bool = True
    reserve_ha: float = 0
    wet: float = 100
    use_buildings: bool = True
    split_ha: float = np.inf
    calm_ha: float = 0
    core_classes: tuple = (10,)
    rail_resistance: float = 4
    yard_resistance: float = 15
    turn: float = 8
    industry_run: float = np.inf
    along_streets: bool = False

    @property
    def routing_cell(self) -> int:
        """Cell on which corridors are routed, metres."""
        return self.cell_size * STEP

    @classmethod
    def city(cls) -> "NetworkScale":
        """A whole city: large parks and woods, rivers, corridors 300 m wide."""
        return cls()

    @classmethod
    def district(cls) -> "NetworkScale":
        """A city district: parks and squares joined along streets and canals, corridors 60 m wide."""
        return cls(
            level="district",
            cell_size=5,
            massif_ha=4,
            massif_width=60,
            node_ha=0.7,
            node_width=30,
            node_reach=400,
            node_homes=250_000,
            band=60,
            axis_ha=20,
            side_ha=150,
            bank=45,
            loop_max=1_800,
            cross_reach=350,
            cross_homes=500_000,
            texture=100,
            canal=1_000,
            river_width=120,
            along_streets=True,
            yard_resistance=30,
            industry_run=300,
            rivers=0,
            wet=0,
        )

    @classmethod
    def region(cls) -> "NetworkScale":
        """A region: its quiet and protected land, large rivers, corridors 1 km wide."""
        # Forest is the ground of a region: only its quiet or protected parts are cores.
        return cls(
            level="region",
            use_buildings=False,
            cell_size=100,
            massif_ha=1_000,
            massif_width=1_000,
            node_ha=300,
            node_width=600,
            node_reach=10_000,
            node_homes=3_000_000,
            band=1_000,
            axis_ha=2_000,
            bank=450,
            side_ha=50_000,
            loop_max=60_000,
            cross_reach=5_000,
            cross_homes=np.inf,
            texture=1_000,
            rivers=60_000,
            river_width=600,
            wet=0,
            split_ha=50_000,
            calm_ha=10_000,
            reserve_ha=100,
            core_classes=(10, 90, 95, 100),
        )
