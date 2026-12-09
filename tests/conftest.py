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
