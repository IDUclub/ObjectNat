import os
import sys
from typing import Literal

from iduedu import config as iduedu_config
from loguru import logger


def _not_iduedu(record) -> bool:
    name = record["name"] or ""
    return not (name == "iduedu" or name.startswith("iduedu."))


class Config:
    """
    Global settings of ObjectNat: the logging level and the progress bars.

    Attributes
    ----------
    enable_tqdm_bar : bool
        Enables or disables progress bars (via tqdm). Defaults to True.
    logger : Logger
        Logging instance to handle application logging.

    Methods
    -------
    change_logger_lvl(lvl: Literal["TRACE", "DEBUG", "INFO", "WARN", "ERROR"])
        Changes the logging level to the specified value.
    set_enable_tqdm(enable: bool)
        Enables or disables progress bars in the application.
    """

    def __init__(
        self,
        enable_tqdm_bar=True,
    ):
        self.enable_tqdm_bar = enable_tqdm_bar
        self.logger = logger

    def change_logger_lvl(self, lvl: Literal["TRACE", "DEBUG", "INFO", "WARNING", "ERROR"]):
        """
        Writes ObjectNat messages of ``lvl`` and above to standard error.

        IduEdu messages keep IduEdu's own sink and level (``LOG_LEVEL``, ``"WARNING"`` by default); set them with
        ``iduedu.config.configure_logging`` after this call.
        """
        self.logger.remove()
        self.logger.add(sys.stderr, level=lvl, filter=_not_iduedu)
        # logger.remove() also dropped IduEdu's sink: give it back without a second sink for other packages
        iduedu_config.configure_logging(level=os.getenv("LOG_LEVEL", "WARNING").upper())

    def set_enable_tqdm(self, enable: bool):
        self.enable_tqdm_bar = enable


config = Config()
config.change_logger_lvl("WARNING")
