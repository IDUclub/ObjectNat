"""Interface texts in Russian for a Russian QGIS; other languages see the English source."""

from qgis.core import QgsApplication

RU = {
    # setup
    "Install or update ObjectNat": "Установить или обновить ObjectNat",
    "Installed version": "Установленная версия",
    "Installed version: {}.": "Установленная версия: {}.",
    "ObjectNat is not installed yet.": "ObjectNat ещё не установлен.",
    "Downloads ObjectNat and the packages it needs from PyPI (about 150 MB, 600 MB on disk) into a separate "
    "folder of the QGIS profile. Packages of QGIS and of other plugins are not changed. Run it once before the other tools and again to "
    "update.": "Скачивает ObjectNat и нужные ему пакеты с PyPI (около 150 МБ, на диске 600 МБ) в отдельную папку профиля QGIS. Пакеты "
    "QGIS и других модулей не меняются. Запустите один раз перед остальными инструментами и снова, чтобы обновить.",
    "Run the tool “Install or update ObjectNat” first.": "Сначала запустите инструмент «Установить или обновить "
    "ObjectNat».",
    "ObjectNat {} is installed, this plugin needs ObjectNat {}. Run the tool “Install or update ObjectNat”.": "Установлен "
    "ObjectNat {}, этому модулю нужен ObjectNat {}. Запустите инструмент «Установить или обновить ObjectNat».",
    "ObjectNat needs Python 3.11 or newer, this QGIS has {}.": "ObjectNat нужен Python 3.11 или новее, в этом QGIS {}.",
    "The Python interpreter of QGIS was not found.": "Не найден интерпретатор Python, с которым работает QGIS.",
    "The packages could not be installed, see the messages of pip above.": "Пакеты не установились, см. сообщения pip "
    "выше.",
    "The calculation failed, see the messages above.": "Расчёт не выполнен, см. сообщения выше.",
    "Cancelled.": "Отменено.",
    "The layer “{}” has no coordinate system.": "У слоя «{}» не задана система координат.",
    "The result cannot be read: {}": "Не удалось прочитать результат: {}",
    "up to {}": "до {}",
    # shared parameters
    "Area": "Территория",
    "Area (the whole layer if empty)": "Территория (если пусто — весь слой)",
    "Buildings": "Здания",
    "Height, m": "Высота, м",
    "Number of storeys (3 m each), where the height is unknown": "Число этажей (по 3 м), где высота неизвестна",
    "Height of the other buildings, m": "Высота остальных зданий, м",
    "Date": "Дата",
    "Trees or vegetation": "Деревья или зелень",
    "Cell size, m": "Размер ячейки, м",
    "Observers": "Наблюдатели",
    "View distance, m": "Дальность обзора, м",
    "Height of the target above the ground, m": "Высота цели над землёй, м",
    "Services": "Сервисы",
    "Network": "Сеть",
    "Walking": "Пешком",
    "Walking and public transport": "Пешком и на общественном транспорте",
    "Car": "На автомобиле",
    "Source of OpenStreetMap data": "Источник данных OpenStreetMap",
    "Overpass server (small areas, no extra download)": "Сервер Overpass (небольшие территории, без лишней загрузки)",
    "Geofabrik extract (large download, then works offline)": "Выгрузка Geofabrik (большая загрузка, затем работает без "
    "сети)",
    "Own OpenStreetMap file, .osm.pbf (used instead of the source)": "Свой файл OpenStreetMap, .osm.pbf (вместо "
    "источника)",
    "Saved network (used instead of the above)": "Сохранённая сеть (вместо всего выше)",
    "Limit": "Порог",
    "Units of the limit": "Единицы порога",
    "Minutes": "Минуты",
    "Metres": "Метры",
    "Visible area": "Видимая область",
    # accessibility
    "Accessibility": "Доступность",
    "Isochrones": "Изохроны",
    "Points": "Точки",
    "Step of the bands (0: one area per point)": "Шаг поясов (0 — одна область на точку)",
    "Shape": "Форма",
    "Buffers around reachable crossings": "Буферы вокруг достижимых перекрёстков",
    "Reachable streets": "Достижимые улицы",
    "Service coverage zones": "Зоны покрытия сервисов",
    "Coverage zones": "Зоны покрытия",
    "Service provision": "Обеспеченность сервисами",
    "Demand": "Спрос",
    "Capacity": "Вместимость",
    "Limit, minutes": "Порог, минуты",
    "Provision of buildings": "Обеспеченность зданий",
    "Load of services": "Загрузка сервисов",
    "Links between buildings and services": "Связи зданий с сервисами",
    "Save a network": "Сохранить сеть",
    "Edges of the network": "Рёбра сети",
    # sunlight
    "Sunlight": "Инсоляция",
    "Sunlight hours on the ground": "Инсоляция территории",
    "Sunlight hours": "Часы солнца",
    "Sunlight hours on facades": "Инсоляция фасадов",
    "Area: facades of the buildings in it (the whole layer if empty)": "Территория: фасады зданий на ней (если пусто "
    "— весь слой)",
    "Distance between the points, m": "Расстояние между точками, м",
    "Required hours of continuous sun": "Требуемые часы непрерывного солнца",
    "Points on facades": "Точки на фасадах",
    # noise
    "Noise": "Шум",
    "Noise map": "Карта шума",
    "Sources of noise": "Источники шума",
    "Sound level at 1 m, dB": "Уровень звука на расстоянии 1 м, дБ",
    "Sound level of the other sources, dB": "Уровень звука остальных источников, дБ",
    "Lowest level on the map, dB": "Наименьший уровень на карте, дБ",
    "Characteristic frequency, Hz": "Характерная частота, Гц",
    "Noise level": "Уровень шума",
    "Noise zones, 5 dB each": "Зоны шума через 5 дБ",
    # visibility
    "Visibility": "Видимость",
    "Visibility polygons (isovists)": "Полигоны видимости (изовисты)",
    "Viewsheds over building heights": "Области видимости с учётом высот зданий",
    "Height of the eye above the ground, m": "Высота глаз над землёй, м",
    "How many observers see each place": "Сколько наблюдателей видят каждое место",
    "Number of observers": "Число наблюдателей",
    "Openness of space": "Открытость пространства",
    "Openness": "Открытость",
    # geometry
    "Geometry": "Геометрия",
    "Centre lines of polygons": "Осевые линии полигонов",
    "Polygons": "Полигоны",
    "Keep the branches that lead to corners": "Оставить ветви, ведущие в углы",
    "Centre lines": "Осевые линии",
}

NETWORK = (
    "Streets and public transport come from OpenStreetMap: from an Overpass server, from a Geofabrik extract or from "
    "your own .osm.pbf file. The network around the layer is kept in the QGIS profile, so the next run is fast. “Save "
    "a network” builds one for a larger area.",
    "Улицы и общественный транспорт берутся из OpenStreetMap: с сервера Overpass, из выгрузки Geofabrik или из своего "
    "файла .osm.pbf. Сеть вокруг слоя сохраняется в профиле QGIS, поэтому следующий запуск идёт быстро. «Сохранить "
    "сеть» строит сеть для большей территории.",
)
HEIGHT = (
    "The height of a building is taken from the first field that has a value.",
    "Высота здания берётся из первого поля, в котором есть значение.",
)
HELP = {
    "Areas reachable from every point within the given time or distance. With a step, the areas of all points are "
    "combined and split into bands.": "Области, достижимые из каждой точки за заданное время или расстояние. Если "
    "задан шаг, области всех точек объединяются и делятся на пояса.",
    "Splits the area between services: every place belongs to the service it reaches fastest along the network. Zones "
    "do not overlap.": "Делит территорию между сервисами: каждое место относится к сервису, до которого быстрее всего "
    "добраться по сети. Зоны не пересекаются.",
    "Allocates the demand of buildings (for example, children of school age) to services with a limited capacity "
    "(school places). provision_value of a building is the share of its demand supplied within the limit.": "Распределяет "
    "спрос зданий (например, детей школьного возраста) между сервисами с ограниченной вместимостью (местами в школах). "
    "provision_value здания — доля его спроса, обеспеченная в пределах порога.",
    "Builds a network from OpenStreetMap for an area and saves it to a file that the accessibility tools can use "
    "without the internet.": "Строит сеть по OpenStreetMap для территории и сохраняет её в файл, с которым инструменты "
    "доступности работают без интернета.",
    "Hours of direct sun on a day for every cell of open ground, with shadows of buildings and, optionally, "
    "trees.": "Часы прямого солнца за день для каждой ячейки свободной земли с тенями зданий и, если задать, деревьев.",
    "Hours of direct sun on a day for points along the walls on every floor. meets_norm shows which points get the "
    "required hours of continuous sun.": "Часы прямого солнца за день для точек вдоль стен на каждом этаже. meets_norm "
    "показывает, какие точки получают требуемые часы непрерывного солнца.",
    "Sound levels around roads, points and areas among buildings: direct sound, reflections and diffraction "
    "around corners. The level of a source is given at 1 m from it. Heights of buildings and ground effect are not "
    "used.": "Уровни звука вокруг дорог, точек и площадок среди зданий: прямой звук, отражения и огибание углов. "
    "Уровень источника задаётся на расстоянии 1 м от него. Высоты зданий и влияние земли не учитываются.",
    "Area visible from every point among buildings of any height, with the metrics of the isovist.": "Область, видимая "
    "из каждой точки среди зданий любой высоты, с метриками изовиста.",
    "Area visible from every point when low buildings do not hide what is behind them.": "Область, видимая из каждой "
    "точки, если низкие здания не закрывают то, что за ними.",
    "Number of observers that see every cell, for example to find the most visible places or a hidden one.": "Число "
    "наблюдателей, которые видят каждую ячейку: так можно найти самые заметные или скрытые места.",
    "Share of the surroundings visible from every cell: high in squares, low in narrow yards.": "Доля окружения, "
    "видимая из каждой ячейки: большая на площадях, малая в тесных дворах.",
    "Centre lines of streets, rivers or corridors given as polygons, with the local width.": "Осевые линии улиц, рек "
    "или коридоров, заданных полигонами, с местной шириной.",
}
RU.update(HELP)
RU.update([NETWORK, HEIGHT])


def translate(text: str) -> str | None:
    """Russian text; a help text may consist of paragraphs translated separately."""
    parts = [RU.get(part) for part in text.split("\n\n")]
    return None if None in parts else "\n\n".join(parts)


def language() -> str:
    """Language of the QGIS interface; ``locale()`` alone names the system one when QGIS is started with ``--lang``."""
    application = QgsApplication.instance()
    chosen = application.translation() if hasattr(application, "translation") else ""
    return (chosen or QgsApplication.locale())[:2]


def tr(text: str) -> str:
    if language() == "ru":
        return translate(text) or text
    return text
