"""The log of a reduction, processing.log, with numina run"""

import logging
import warnings

import pytest

from numina.core import BaseRecipe
from numina.core.requirements import ObservationResultRequirement
from numina.exceptions import RecipeError, ValidationError

from tests.support.drpdef import make_drp

from .testdrp import create_basedir, make_config, run_obs


class WarningRecipe(BaseRecipe):
    """Issues a warning, and logs a message"""

    obresult = ObservationResultRequirement()

    def __init__(self, *args, **kwargs):
        super().__init__(version=1)

    def run(self, recipe_input):
        self.logger.info("message of the recipe")
        warnings.warn("a warning of the recipe", RuntimeWarning)
        return self.create_result()


def work_in_pool(value):
    logging.getLogger("numina.test_pool_recipe").info("message of the process for %d", value)
    return value


class PoolRecipe(BaseRecipe):
    """Logs from the processes of a pool"""

    obresult = ObservationResultRequirement()

    def __init__(self, *args, **kwargs):
        super().__init__(version=1)

    def run(self, recipe_input):
        from numina.util.parallel import logging_pool

        with logging_pool(2) as pool:
            pool.map(work_in_pool, [1, 2])
        return self.create_result()


class DataErrorRecipe(BaseRecipe):
    """Can not process its data"""

    obresult = ObservationResultRequirement()

    def __init__(self, *args, **kwargs):
        super().__init__(version=1)

    def run(self, recipe_input):
        if recipe_input.obresult.frames[0].filename == "image2.fits":
            raise ValidationError("the headers of the image are incomplete")
        raise RecipeError("there is no light in the image")


DRP_LOG = make_drp(
    {
        "fail": "numina.core.utils.AlwaysFailRecipe",
        "pool": PoolRecipe,
        "warn": WarningRecipe,
        "dataerror": DataErrorRecipe,
    }
)


@pytest.fixture
def basedir(drpmocker, tmp_path, monkeypatch):
    return create_basedir(drpmocker, tmp_path, monkeypatch, drp=DRP_LOG)


def processing_log(basedir, obsid):
    return (basedir / f"obsid{obsid}_results" / "processing.log").read_text()


def test_recipe_error(basedir):
    """A RecipeError is logged with its message, marked as logged"""
    with pytest.raises(RecipeError, match="there is no light in the image") as excinfo:
        run_obs(make_config(basedir), {"id": 4, "mode": "dataerror", "instrument": "TEST1", "images": ["image1.fits"]})
    assert excinfo.value.numina_logged
    log = processing_log(basedir, 4)
    assert "ERROR - the recipe failed: there is no light in the image" in log
    assert "Traceback (most recent call last)" in log


def test_validation_error_in_the_recipe(basedir):
    """A ValidationError raised by the recipe, as a RecipeError"""
    with pytest.raises(ValidationError, match="incomplete") as excinfo:
        run_obs(make_config(basedir), {"id": 5, "mode": "dataerror", "instrument": "TEST1", "images": ["image2.fits"]})
    assert excinfo.value.numina_logged
    assert "ERROR - the recipe failed: the headers of the image are incomplete" in processing_log(basedir, 5)


def test_error_of_the_recipe(basedir):
    """The error and its traceback are in the log"""
    with pytest.raises(TypeError, match="This Recipe always fails"):
        run_obs(make_config(basedir), {"id": 2, "mode": "fail", "instrument": "TEST1", "images": ["image1.fits"]})
    log = processing_log(basedir, 2)
    assert "the recipe failed, TypeError: This Recipe always fails" in log
    assert "Traceback (most recent call last)" in log


@pytest.mark.filterwarnings("default:a warning of the recipe")
def test_warnings_of_the_recipe(basedir):
    run_obs(make_config(basedir), {"id": 3, "mode": "warn", "instrument": "TEST1", "images": ["image1.fits"]})
    log = processing_log(basedir, 3)
    assert "message of the recipe" in log
    assert "RuntimeWarning: a warning of the recipe" in log


@pytest.mark.filterwarnings("default:a warning of the recipe")
def test_logging_state_is_restored(basedir):
    """After the reduction, the warnings are not captured and the levels are restored"""
    numina_level = logging.getLogger("numina").level
    run_obs(make_config(basedir), {"id": 3, "mode": "warn", "instrument": "TEST1", "images": ["image1.fits"]})
    assert logging.getLogger("numina").level == numina_level
    assert getattr(logging, "_warnings_showwarning", None) is None
    assert not logging.getLogger("py.warnings").handlers


def test_messages_of_a_pool_of_processes(basedir):
    """The messages of the processes of logging_pool are in the log"""
    run_obs(make_config(basedir), {"id": 4, "mode": "pool", "instrument": "TEST1", "images": ["image1.fits"]})
    log = processing_log(basedir, 4)
    assert "message of the process for 1" in log
    assert "message of the process for 2" in log


@pytest.mark.parametrize("level", [logging.NOTSET, logging.INFO])
def test_config_recipe_logger_restores_own_level(level):
    """The logger of the recipe gets back its own level, not the effective one"""
    from numina.user.baserun import config_recipe_logger

    logger = logging.getLogger("test_config_recipe_logger_pkg")
    logger.setLevel(level)
    with config_recipe_logger("test_config_recipe_logger_pkg"):
        assert logger.level == logging.DEBUG
        assert not logger.propagate
    assert logger.level == level
    assert logger.propagate
    assert not logger.handlers
