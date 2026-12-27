ObjectNat
=========

Object-oriented Network Analysis Tools
--------------------------------------

.. |badge-black| image:: https://img.shields.io/badge/code%20style-black-000000.svg
   :target: https://github.com/psf/black
   :alt: Стиль кода: black

.. |badge-pypi| image:: https://img.shields.io/pypi/v/objectnat.svg
   :target: https://pypi.org/project/objectnat/
   :alt: Версия PyPI

.. |badge-ci| image:: https://github.com/IDUclub/ObjectNat/actions/workflows/quality.yml/badge.svg
   :target: https://github.com/IDUclub/ObjectNat/actions/workflows/quality.yml
   :alt: Тесты и покрытие

.. |badge-coverage| image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/python-coverage-comment-action-data/badge.svg
   :target: https://github.com/IDUclub/ObjectNat/tree/python-coverage-comment-action-data
   :alt: Покрытие тестами

.. |badge-license| image:: https://img.shields.io/badge/license-BSD--3--Clause-blue.svg
   :target: https://opensource.org/licenses/BSD-3-Clause
   :alt: Лицензия

.. |badge-docs| image:: https://img.shields.io/badge/docs-latest-4aa0d5?logo=readthedocs
   :target: https://iduclub.github.io/ObjectNat/ru/
   :alt: Документация

|badge-black| |badge-pypi| |badge-ci| |badge-coverage| |badge-license| |badge-docs|

`README (English) <https://github.com/IDUclub/ObjectNat/blob/master/README.rst>`_

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/master/docs/_static/ONlogo.svg
   :align: center
   :width: 400
   :alt: ObjectNat logo

----

**ObjectNat** — библиотека Python с открытым исходным кодом для анализа города с точностью до дома, разрабатываемая
командой IDU Университета ИТМО. На входе здания и граф улиц, на выходе карты и таблицы. Библиотека отвечает на вопросы:

- куда можно дойти или доехать за заданное время и каких мест рядом с домом не хватает;
- кому достанется место в школе или поликлинике, если они заполнены;
- что видно с улицы, насколько там шумно, сколько солнца и дневного света получают земля и окна, чем там дышат;
- как связаны между собой озеленённые территории и куда вода унесёт разлив.

Входные и выходные данные — GeoDataFrame библиотеки GeoPandas, графы улиц берутся из
`IduEdu <https://github.com/IDUclub/IduEdu>`__, а ресурсоёмкие вычисления выполняются в скомпилированном расширении на Rust.

Начните с `первых шагов <https://iduclub.github.io/ObjectNat/ru/start.html>`__ или `примеров в блокнотах <https://iduclub.github.io/ObjectNat/ru/methods/examples/index.html>`__, остальное есть в
`документации <https://iduclub.github.io/ObjectNat/ru/>`__ (`на английском <https://iduclub.github.io/ObjectNat/>`__). Методы работают и без кода, в `QGIS <https://plugins.qgis.org/plugins/objectnat_qgis/>`__. Код для
прошлых версий поможет обновить страница `Переход на новые версии <https://iduclub.github.io/ObjectNat/ru/upgrading.html>`__. ИИ-ассистентам пригодится
`llms.txt <https://iduclub.github.io/ObjectNat/llms.txt>`__.

**Паспорт квартала** (`пример <https://iduclub.github.io/ObjectNat/ru/methods/examples/district_passport.html>`__, `открыть в Colab <https://colab.research.google.com/github/IDUclub/ObjectNat/blob/master/docs/methods/examples/district_passport.ipynb>`__): восемь
показателей для одного квартала и чего не хватает каждому жилому дому в нём.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/district_passport_v6.png
   :align: center
   :width: 100%
   :alt: Карты школ, повседневных нужд, шума, солнца, дневного света, открытости и озеленения, число выполненных критериев у каждого жилого дома и сравнение двух домов

----

Методы
------

Доступность
~~~~~~~~~~~

**Изохроны** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/isochrones.html>`__, `пример <https://iduclub.github.io/ObjectNat/ru/methods/examples/isochrones.html>`__).
``get_graph_isochrones`` и ``get_stepped_graph_isochrones`` возвращают территорию, достижимую из точек отправления
за заданное время (мин) или сетевое расстояние (м) по графу ``iduedu.UrbanGraph``: один полигон на точку или
пояса шириной ``step``. Полигон строится по буферам остаточного расстояния вокруг достижимых узлов, не дальше
``off_network_distance`` (150 м) от улиц (``"radius"``), по буферам достижимых улиц (``"ways"``) или по
объединённым буферам (``"separate"``). ``get_isochrone_raster`` даёт время в пути до каждого места плавным растром,
без поясов, в обход зданий и воды.

**Зоны покрытия** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/coverage.html>`__, `пример <https://iduclub.github.io/ObjectNat/ru/methods/examples/coverage.html>`__).
``get_graph_coverage`` и ``get_stepped_graph_coverage`` относят каждое место к сервису, до которого сетевая
стоимость в пределах заданного бюджета минимальна (поиск по обращённому графу, ячейки Вороного узлов графа),
поэтому зоны не перекрываются. ``get_coverage_raster`` показывает время до ближайшего сервиса без поясов,
а ``get_radius_coverage`` строит зоны без графа, по фиксированному радиусу.

**Расписания** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/timetable.html>`__, `пример <https://iduclub.github.io/ObjectNat/ru/methods/examples/timetable.html>`__).
На графе с расписанием (GTFS или сгенерированным) изохроны и зоны покрытия принимают время отправления
или прибытия, временное окно, сводимое медианой или процентилем, и ограничение числа пересадок.
``get_isochrone_profile`` показывает, как охват места меняется в течение дня, а ``get_cumulative_opportunities``
считает сервисы, достижимые из каждого здания, при желании — только открытые ко времени прибытия.

**Повседневные нужды** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/needs.html>`__).
``get_everyday_needs`` проверяет для каждого здания, живёт ли оно в «15-минутном городе»: какие повседневные нужды
(продукты, школа, поликлиника, парк, остановка) закрыты в пределах 10 и 15 минут, каких не хватает и за сколько
собирается весь набор.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/accessibility_isochrones_stepped_v4.png
   :align: center
   :width: 100%
   :alt: Пояса изохрон с geometry_type ways, radius и separate, шаг 3 минуты

**Обеспеченность сервисами** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/provision.html>`__,
`пример <https://iduclub.github.io/ObjectNat/ru/methods/examples/provision.html>`__). ``get_service_provision`` распределяет спрос зданий между
сервисами с ограниченной вместимостью по гравитационной вероятностной модели на плотной или разреженной
(pandas sparse) матрице стоимостей с нормативным порогом. Результат — ``ProvisionResult`` с разреженной матрицей
потоков и показателями по зданиям и сервисам (``provision_value`` — доля спроса, обеспеченная в пределах порога).
Вспомогательные функции присоединяют показатели к GeoDataFrame, строят линии связей, удаляют связи длиннее
нового порога и обрезают результат по территории.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/provision_map_links_v4.png
   :align: center
   :width: 100%
   :alt: Показатель обеспеченности жилых зданий и связи здание–школа в пределах и за пределами порога 10 минут

Среда
~~~~~

**Видимость** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/visibility.html>`__, примеры: `2D <https://iduclub.github.io/ObjectNat/ru/methods/examples/visibility.html>`__,
`2.5D <https://iduclub.github.io/ObjectNat/ru/methods/examples/viewshed.html>`__). ``get_visibility`` вычисляет точный полигон видимости (изовисту)
каждого наблюдателя среди препятствий, которые считаются стенами бесконечной высоты, а при
``isovist_metrics=True`` — площадь, компактность, окклюзивность, радиальные статистики, смещение центроида
(drift) и долю видимого круга; ``get_isovist_grid`` строит карту этих показателей по территории. ``get_viewshed``
учитывает высоты зданий и рельеф: ячейка сетки видна, если луч зрения от глаз наблюдателя (по умолчанию 1,6 м над землёй или над крышей) до ячейки проходит выше всех стен и
поверхности земли. ``get_visibility_catchment`` и ``get_viewshed_catchment`` подсчитывают для каждой ячейки
число наблюдателей, которые её видят (наблюдателей вдоль улиц размещает ``get_observer_points``); ``rasterize``
рисует эти числа растром.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/viewshed_vs_visibility_v2.png
   :align: center
   :width: 100%
   :alt: Полигон видимости 2D, область видимости с уровня улицы и с крыши

**Шум** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/noise.html>`__, `пример <https://iduclub.github.io/ObjectNat/ru/methods/examples/noise.html>`__).
``simulate_noise_grid`` рассчитывает уровни звука в узлах сетки приёмников от точечных, линейных и площадных
источников: прямой путь и отражения с учётом геометрического расхождения, поглощения в воздухе,
поглощения стенами и ослабления растительностью, а также дифракцию в тень за углами зданий, с энергетическим
суммированием. Если указать высоты зданий, звук проходит и через крыши во дворы, с рельефом (``terrain``) холмы дают
звуковую тень, а ``ground_absorption`` добавляет отражение от земли. ``get_road_noise`` берёт
уровни улиц по их классу.
Подробнее: `вики <https://github.com/IDUclub/ObjectNat/wiki/Noise-simulation>`__.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/noise_grid_paths_v4.png
   :align: center
   :width: 100%
   :alt: Уровни шума на сетке приёмников и прибавка от отражений и от дифракции

**Инсоляция** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/insolation.html>`__, `пример <https://iduclub.github.io/ObjectNat/ru/methods/examples/insolation.html>`__).
``get_insolation`` прослеживает положение солнца (алгоритм NOAA) в течение дня или периода и возвращает для
сетки точек на земле среди зданий известной высоты и, при необходимости, рельефа (GeoDataFrame, GeoTIFF или
массив) продолжительность прямого солнечного освещения в часах за сутки, включая участки, на которые прямое солнце
не попадает, часы в худший день и наибольшую непрерывную продолжительность инсоляции, для которой нормативы задают
минимум; ``rasterize`` рисует эти величины растром. ``get_facade_insolation`` рассчитывает те же величины для точек на
фасадах по этажам и проверяет их по нормативу.
При ``building_details=True`` оба метода учитывают формы крыш, части зданий и приподнятые объёмы по данным OSM,
а параметр ``trees`` добавляет затенение от крон деревьев. ``get_facade_daylight`` оценивает дневной свет у окон: какую долю
неба они видят и сколько метров до дома напротив.

.. image:: https://raw.githubusercontent.com/IDUclub/ObjectNat/assets/insolation_shadows_2026-06-21_v3.gif
   :align: center
   :width: 520
   :alt: Тени жилого района 21 июня, кадры через 15 минут

**Загрязнение воздуха** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/air.html>`__).
``get_road_emissions`` оценивает выхлоп по трафику. ``simulate_air_pollution`` строит карту его средней концентрации по
почасовой погоде с учётом улиц между домами, а ``to_no2`` делит оксиды азота на NO2 и NO.

Природа
~~~~~~~

**Экологический каркас** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/ecology.html>`__, `пример <https://iduclub.github.io/ObjectNat/ru/methods/examples/ecological_network.html>`__).
``get_ecological_network`` находит зелёные ядра области, города или района, соединяет их коридорами вдоль воды, улиц и
озеленения и показывает, где коридоры ослаблены или разорваны. ``get_environment_field`` сопоставляет видимое
озеленение с шумом транспорта на уровне улицы, а ``get_housing_environment`` и ``get_problem_areas`` находят жильё в
плохом окружении и причину.

**Водная сеть и разливы** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/water.html>`__).
``get_water_network`` оценивает расход рек по карте водотоков и величине стока. ``simulate_spill`` показывает время
подхода загрязнения и максимальные концентрации в реках, озёрах и прибрежных водах.

Инструменты
~~~~~~~~~~~

**Растры** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/rasters.html>`__). Результаты на регулярной сетке (приёмники инсоляции и шума, ячейки охвата видимости, поля изовист из
``get_isovist_grid``) превращаются в растры функцией ``rasterize``: ``Raster`` можно нарисовать в matplotlib,
записать в GeoTIFF или показать на веб-карте folium методом ``explore``.

**Векторизация растров и анализ рельефа** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/vectorize.html>`__).
``get_isolines`` строит изолинии, ``get_isopolygons`` выделяет полосы значений, а ``get_class_polygons`` обводит
классы по границам ячеек. ``get_slope_aspect`` вычисляет крутизну и направление склона по растру высот.

**Прямой скелет** (`документация <https://iduclub.github.io/ObjectNat/ru/methods/skeleton.html>`__).
``get_straight_skeleton`` строит осевые линии полигонов с расстоянием до границы (половиной местной ширины полигона
дороги или реки) или скаты вальмовой крыши над контурами зданий, в 2D или 3D.

----

Установка
---------

::

    pip install objectnat

Попробовать на готовых данных одного района (``pip install "objectnat[examples]"``)::

    from objectnat import get_graph_isochrones, load_example

    graph = load_example("graph")  # пешком и на общественном транспорте
    schools = load_example("services")
    isochrones = get_graph_isochrones(graph, origins=schools, weight_value_cutoff=10)  # минуты
    isochrones.explore()

ObjectNat поддерживает Python 3.11–3.14 в Linux, macOS и Windows и устанавливает IduEdu версии 3.8
или новее. Колёса (wheels) содержат скомпилированное расширение ``objectnat._rust``, поэтому компилятор для ``pip``
не нужен. Установка из исходного кода (``pip install .``) собирает расширение и требует
инструментов Rust (`rustup <https://rustup.rs>`__). Для чтения рельефа из GeoTIFF нужен необязательный пакет
``rasterio``.

Какие столбцы нужны в таблицах, откуда взять высоты, рельеф и погоду, описано на странице
`Входные данные <https://iduclub.github.io/ObjectNat/ru/methods/inputs.html>`__.

----

QGIS
----

Плагин `ObjectNat <https://plugins.qgis.org/plugins/objectnat_qgis/>`__ добавляет изохроны, зоны покрытия, обеспеченность,
видимость, шум, инсоляцию и осевые линии в панель инструментов анализа QGIS 3.34 и новее, включая QGIS 4. Код писать не
нужно, интерфейс на русском и английском. Если плагина нет в списке, включите показ экспериментальных модулей в настройках
окна управления модулями: так отмечены версии до 0.3.1. Подробнее в `описании плагина <https://github.com/IDUclub/ObjectNat/blob/master/qgis_plugin/README.md>`__.

----

Графы улиц из IduEdu
--------------------

Методы, работающие с графом, принимают ``iduedu.UrbanGraph`` (узлы и рёбра в виде GeoDataFrame, веса рёбер
``time_min`` и ``length_meter``) и используют алгоритмы Дейкстры из IduEdu; ObjectNat сам графы не строит.
IduEdu загружает выгрузку Geofabrik и вырезает из неё территорию, поэтому запросы к Overpass не нужны::

    import iduedu
    from iduedu import get_4326_boundary, get_intermodal_graph

    with iduedu.use_pbf(osm_id=1114252, region="northwestern-fed-district"):
        boundary = get_4326_boundary(osm_id=1114252)
        graph = get_intermodal_graph(territory=boundary, clip_by_territory=True)

Без блока ``with`` те же вызовы обращаются к Overpass API.

----

Настройка
---------

::

    from objectnat import config

    config.change_logger_lvl("INFO")   # скрыть отладочные сообщения
    config.set_enable_tqdm(False)      # отключить индикаторы выполнения

----

Контакты
--------

- `НЦКР <https://actcognitive.org/>`_ — Национальный центр когнитивных исследований
- `ИДУ <https://idu.itmo.ru/>`_ — Институт дизайна и урбанистики
- `Наталья Чичкова <https://t.me/nancy_nat>`_ — руководитель проекта
- `Данила Олейников (Donny) <https://t.me/ddonny_dd>`_ — ведущий инженер-программист

Порядок участия в разработке описан в
`CONTRIBUTING.md <https://github.com/IDUclub/ObjectNat/blob/master/CONTRIBUTING.md>`__.

----

Цитирование
-----------

Метаданные для цитирования находятся в
`CITATION.cff <https://github.com/IDUclub/ObjectNat/blob/master/CITATION.cff>`__; на GitHub кнопка
**Cite this repository** на боковой панели репозитория выдаёт их в формате APA или BibTeX. Публикации об ObjectNat
будут перечислены здесь.
