"""ObjectNat in the QGIS Processing toolbox."""


def classFactory(iface):  # pylint: disable=invalid-name
    from .plugin import ObjectNatPlugin  # pylint: disable=import-outside-toplevel

    return ObjectNatPlugin(iface)
