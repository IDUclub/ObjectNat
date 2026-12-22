"""Unit tests for the global configuration object."""

import pytest
from loguru import logger

from objectnat import config
from objectnat._config import Config


def test_set_enable_tqdm_toggles_flag():
    cfg = Config()
    assert cfg.enable_tqdm_bar is True
    cfg.set_enable_tqdm(False)
    assert cfg.enable_tqdm_bar is False
    cfg.set_enable_tqdm(True)
    assert cfg.enable_tqdm_bar is True


def test_change_logger_lvl_reconfigures_without_error():
    # Swapping levels rewires the loguru sink; restore INFO afterwards so other
    # tests keep the default configured in conftest/_config.
    try:
        config.change_logger_lvl("DEBUG")
        config.change_logger_lvl("ERROR")
    finally:
        config.change_logger_lvl("INFO")


@pytest.fixture
def restore_logging():
    # Requested before capfd, so it is torn down after it: the sinks are rebuilt on the stderr that later tests
    # write to, not on the capfd stream, which is closed at the end of the test.
    yield
    config.change_logger_lvl("INFO")


def test_iduedu_messages_keep_their_own_sink_and_level(restore_logging, capfd):
    iduedu_logger = logger.patch(lambda record: record.update(name="iduedu.graph"))
    config.change_logger_lvl("DEBUG")
    iduedu_logger.warning("iduedu warning")
    iduedu_logger.info("iduedu info")
    logger.debug("objectnat debug")
    err = capfd.readouterr().err

    assert err.count("iduedu warning") == 1  # printed once, by IduEdu's sink
    assert "iduedu info" not in err  # IduEdu keeps its WARNING level when ObjectNat logs DEBUG
    assert err.count("objectnat debug") == 1
