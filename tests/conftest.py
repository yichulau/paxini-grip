import pytest

from paxini_grip.bread_model import SampleSpec
from paxini_grip.session import Session, meta_from_spec


@pytest.fixture
def run_mock():
    """run_mock(test, **spec_kw) -> TestResult (mock, not saved)."""

    def _run(test, **kw):
        kw.setdefault("seed", 7)
        spec = SampleSpec(**kw)
        sess = Session.mock(spec, save=False)
        return sess.run_test(test, meta_from_spec(spec))

    return _run


@pytest.fixture(autouse=True)
def _reset_sensor_generation():
    """--sensor-gen / set_generation() is process-global; every test starts and ends on GEN3."""
    from paxini_grip.gen import set_generation

    set_generation(3)
    yield
    set_generation(3)
