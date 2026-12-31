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


@pytest.fixture(autouse=True)
def _reset_canonical_training_protection():
    """Ensure every test starts and ends with the real canonical WS-B training protection pins."""
    import paxini_grip.training_protection as tp

    orig_split = tp.CANONICAL_WS_B_SPLIT_PATH
    orig_rule = tp.CANONICAL_PROSPECTIVE_RULE_PATH
    orig_sha = tp.CANONICAL_EXPECTED_WS_B_SHA256
    yield
    tp.CANONICAL_WS_B_SPLIT_PATH = orig_split
    tp.CANONICAL_PROSPECTIVE_RULE_PATH = orig_rule
    tp.CANONICAL_EXPECTED_WS_B_SHA256 = orig_sha
