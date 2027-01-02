.. meta::
   :title: Urban noise maps in Python: sound levels around roads and point sources
   :description: Simulate noise among buildings and vegetation from GeoPandas data: sound levels in dB on a receiver grid with reflections, diffraction around corners and air absorption, for point, line and polygon sources.

Noise Simulation
================

Overview
--------

:func:`objectnat.simulate_noise_grid` estimates sound levels around **sources** (points, lines and polygons) among
**obstacles** (buildings, walls) and vegetation. It calculates them on a regular grid of **receivers** and returns
polygons of level bands or the receivers themselves (``noise_level``, dB).

A source has a level ``source_noise_db`` (dB at 1 m) and a characteristic frequency ``geometric_mean_freq_hz`` (1000 Hz by
default, where traffic is loudest to the ear), both as arguments or as columns. For streets without
measurements :func:`objectnat.get_road_noise` takes the level from the road class of OpenStreetMap:

.. code-block:: python

   from objectnat import get_road_noise, simulate_noise_grid

   levels = simulate_noise_grid(get_road_noise(roads), buildings, territory=district, trees=trees)

Receiver-grid simulation
------------------------

Method
~~~~~~

:func:`objectnat.simulate_noise_grid` computes the level at every receiver of a regular grid (``cell_size``
metres). Receivers inside obstacles are skipped. With ``territory`` only the receivers in it are
calculated, while sources and buildings around it still count. For each source and receiver it sums, as energies,

- the **direct path**, when no obstacle blocks the line between source and receiver;
- **reflections** from obstacle walls, up to ``reflections`` on one way (default 2), found with the image-source
  method. A wall reflects when it is within ``reflection_max_dist`` metres (default 50) of the source or of the
  receiver, and each reflection loses ``-10 lg(1 - a)`` dB, where ``a`` is the absorption ratio of the wall
  (``absorb_ratio_column`` or ``default_absorb_ratio``, default 0.05);
- **diffraction around vertical edges** (``diffraction=True``): a corner that the source sees at the edge of an
  obstacle acts as a secondary source for the receivers that are hidden from the source but seen from the corner.
  Sound also travels along the shadowed side of the obstacle's convex hull to the next corner and bends around it;
  this path reaches the receivers right behind a building;
- **the way over the roofs** (heights: :ref:`Building heights <building-heights>`): the shortest way over everything that
  stands between the source and a receiver hidden from it, for the direct and for the reflected sound. A wall reflects
  such a way only when the way meets it below its top.
  With ``default_height=None`` nothing gets over obstacles of unknown height.

A path around corners or over roofs loses the geometric spreading and the air absorption of its own length (over the
roofs, of the straight line) and, in addition, the barrier attenuation of ISO 9613-2 without the ground term,
``10 lg(3 + 40 C3 δ / λ)``. Here ``δ`` is the path
difference, how much longer the path is than the straight line ``d``, and ``λ = c / f`` is the wavelength at the
characteristic frequency (``c = 331.3 + 0.606 T`` m/s, ``T`` in °C). Around one corner ``C3 = 1``, which is Maekawa's formula ``10 lg(3 + 20 N)`` with the Fresnel number
``N = 2 δ / λ``; for several edges, the first and the last ``e`` metres apart,
``C3 = (1 + (5 λ / e)²) / (1/3 + (5 λ / e)²)``. The attenuation is 4.8 dB at the shadow boundary and at most 20 dB
for one edge and 25 dB for several. Corners
are the convex vertices of the merged obstacle outlines simplified by 0.5 m (buildings that touch form one
outline) and the ends of wall lines.

Every path of length ``r`` (m) loses ``20 lg r`` dB to geometric spreading and ``k r`` dB to air absorption, with
``k`` derived from the temperature and the frequency; a path through vegetation (``trees``) also loses a
frequency-dependent rate per metre of foliage crossed. Trees given as points are crowns of ``diameter_crown`` or 6 m, and
tree rows are strips of that width. Line sources (roads, railways) and polygon outlines
(industrial sites, noisy buildings) are sampled every ``source_spacing`` metres (default 5 m); each sample gets
``source_noise_db - 10 lg(π / s)`` so that a long line follows the line-source law
``L - 10 lg d - k d`` (3 dB less per doubling of distance). Because energies add, two equal sources give +3 dB.

The **ground** reflects sound as well. ``ground_absorption`` describes it from 0 (asphalt, paving, water) to 1 (grass,
soil): the reflected energy adds ``3 (1 - ground_absorption)`` dB, and behind roofs twice as much, because the ground
reflects on both sides of the building. By default the ground is left out.

With ``terrain`` (:ref:`Terrain <terrain>`) sources, receivers and buildings stand on the
**terrain**, and the ground itself can be in the way. It enters the vertical section of a path together with the roofs:
a hill that rises above the line of sight attenuates the sound like a wall of its height, for the direct sound, for
reflections and for the ways around corners. Close below the line of sight the attenuation fades out, so there is no jump at the
edge of the shadow. An even slope only makes the way a little longer, and a valley takes nothing. The model needs the
bare ground: in a surface model with trees and roofs every bump would be an obstacle.

A place can be loud because many sources add up there, none of which would be heard alone. Every source is therefore
followed further than to its own ``target_noise_db``: all that is left out of several point sources is less than 0.4 dB.

Levels below ``target_noise_db`` are dropped, and the rest are grouped into bands of ``db_sim_step`` dB.
``noise_level`` is the upper bound of the band. With
``output="receivers"`` the function returns the receiver points with their exact levels instead of the bands; with
``output="both"`` it returns both.

Computation time is proportional to the number of receivers times the number of point sources and line samples
within reach. Every further reflection makes the calculation longer. Sound over the roofs
takes about two to three times as long; samples of roads that a receiver sees in
almost the same direction (1°) at almost the same distance (3 %) share one way over the roofs. For large road networks
use ``tolerance_db``, a coarser ``cell_size``, a ``territory`` or a higher ``target_noise_db``.

With ``tolerance_db`` above 0 a long street is heard as fewer and larger samples from far away and as samples every
``source_spacing`` metres from close by. Every receiver still hears every metre of the street once, so the levels do not
shift on the whole; they differ where a house hides the middle of a large sample but not all of it. More than 90 % of the
receivers stay within the tolerance, and single quiet places behind buildings can differ by a few dB. The default, 0,
calculates every sample.

.. list-table:: A town of 32 km² with 205 km of roads and 14 000 buildings: receivers every 33 m, one reflection, diffraction, 4 threads
   :header-rows: 1

   * - ``tolerance_db``
     - Time
     - Memory
     - 95 % of the receivers differ by less than
   * - 0
     - 141 s
     - 4.5 GB
     - 0
   * - 0.5
     - 58 s
     - 2.5 GB
     - 0.3 dB
   * - 1
     - 38 s
     - 2.3 GB
     - 0.5 dB

.. autofunction:: objectnat.simulate_noise_grid

.. autofunction:: objectnat.get_road_noise

Each band covers ``db_sim_step`` dB; the receivers (``output="receivers"``) have the exact level, and
:func:`objectnat.rasterize` turns them into a continuous map (see :doc:`rasters`).

**Reading the result.** The model is energetic: it returns the time-averaged sound level, the quantity that noise
maps and norms use, rather than the instantaneous sound pressure. Phase, wave fronts and interference are therefore
not computed, and the level falls smoothly with distance. The direct sound and the reflections travel along
straight rays, so they pass through the gaps between buildings as straight beams; a reflection is the
field of a mirror image of the source behind the wall, limited to the rays that pass through the wall, and the next
wall mirrors that image again. Where the direct sound already arrives, one reflection with a 5 % absorption ratio adds
at most 3 dB. In yards that the street reaches only over the roofs, the walls of the yard reflect that sound, and
``reflections`` matter most there. Diffraction fills the
shadows. At the shadow boundary the level drops by 4.8 dB, and it falls further as the detour grows; the 20 dB
limit is reached at a detour of 2.4 wavelengths, 0.4 m at 2 kHz and 1.7 m at 500 Hz. Shadows are therefore deeper
at high frequencies than at low ones. Right behind a building the sound bends around two corners and arrives up to
about 25 dB below the free-field level. Inner courtyards and the second row behind a building hear the street over the
roofs, so give the heights of the buildings when their level matters.

.. code-block:: python

   levels = simulate_noise_grid(
       roads, get_building_heights(buildings, storeys_column="storeys_count"), 75, ground_absorption=0, output="receivers"
   )

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/noise_grid_roofs_v2.png
   :alt: Sound levels without building heights and with sound over the roofs
   :align: center
   :width: 100%

   The road and the two point sources of the example below, ``target_noise_db=35``, ``cell_size=3``. Left: with
   ``default_height=None`` and no heights the yards are silent. Right: heights from the storeys and
   ``ground_absorption=0``.

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/noise_grid_terrain_v1.png
   :alt: Sound levels on flat ground and with a hill
   :align: center
   :width: 100%

   The same sources and buildings with ``terrain``. Left: flat ground. Right: an invented hill 12 m high (contours
   every 2 m) next to one of the point sources, with a sound shadow behind it.

.. figure:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/noise_grid_paths_v4.png
   :alt: Continuous receiver levels and the levels added by reflections and by diffraction
   :align: center
   :width: 100%

   :func:`objectnat.simulate_noise_grid` for a road (line source, 80 dB at 1 m, 1 kHz) and two point sources (95 dB
   at 2 kHz, 85 dB at 500 Hz) among the example buildings and vegetation, ``cell_size=2``, receivers rasterized
   with :func:`objectnat.rasterize`. ``target_noise_db=30`` shows the sound that reaches the shadows. Left:
   continuous levels with all paths. Centre and right: the level added by reflections (``reflections=0`` for
   comparison) and by diffraction (``diffraction=False``); cells reached only by these paths are compared with
   ``target_noise_db``. Diffraction fills the shadows beside the beams and behind the buildings next to the point
   sources.

Limitations
-----------

- Wind and temperature gradients, which bend the sound, are not modelled. :func:`objectnat.simulate_noise_grid`
  follows up to ``reflections`` reflections, so it underestimates narrow yards, where sound is reflected many times,
  and diffraction around one or two vertical edges in plan, but no way that is both reflected and bent around a corner
  in plan. The terrain and the ground reflection are computed only when ``terrain`` and ``ground_absorption`` are
  given.
- Hills are followed over, not around: the sound does not bend sideways around the end of a hill.
- Each source is described by one level and one characteristic frequency; spectra are not modelled, and the results
  are not equivalent to standardized calculation methods such as ISO 9613-2 or CNOSSOS-EU.

The physics of :func:`objectnat.simulate_noise_grid` is explained step by step, with animations, on the
`project wiki <https://github.com/IDUclub/ObjectNat/wiki/Noise-simulation>`__; the API reference on this page
describes the current behaviour.

Example notebook
----------------

:doc:`examples/noise`
