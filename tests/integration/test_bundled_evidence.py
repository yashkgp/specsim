"""The evidence specsim cites must ship with specsim, and `info` must describe it truly.

Two failure modes, both silent, both of which make specsim dishonest rather than broken:

**A packaging change drops the data file.** `specsim/validate/self_measured/*.sqlite` is not
importable Python, so nothing fails at import time if the wheel stops carrying it. The
README and VALIDATION.md keep pointing at a measurement the installed package no longer
contains, and the only symptom is that `specsim info` lists nothing.

**A claim outlives the thing it described.** `specsim info` printed "specsim v0.1 has an
empty SELF_MEASURED provenance tier" for as long as that was true and for one commit
after. Text is not checked by the type system; this test checks it.
"""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from specsim.cli import main
from specsim.cost.analytic import CALIBRATED_DEVICE
from specsim.profile.db import ProfileDB, bundled_profile_dbs


class TestBundledProfileDB:
    def test_at_least_one_ships(self) -> None:
        assert bundled_profile_dbs(), (
            "no self-measured ProfileDB found in the package. Either the sweep artifact "
            "was deleted, or a packaging change stopped shipping *.sqlite -- in which "
            "case every SELF_MEASURED claim in the docs is now unbacked."
        )

    def test_every_bundled_db_opens_and_carries_samples(self) -> None:
        for path in bundled_profile_dbs():
            with ProfileDB.open(path) as db:
                runs = db.runs()
                assert runs, f"{path.name} has no runs"
                for run in runs:
                    assert db.step_samples(run.run_id), f"{path.name} run {run.run_id} is empty"

    def test_clocks_were_locked(self) -> None:
        """D-013: an unlocked sweep does not widen the intervals, it invalidates them.

        A DB measured with drifting clocks may not sit in the shipped evidence directory
        pretending to be calibration data.
        """
        for path in bundled_profile_dbs():
            with ProfileDB.open(path) as db:
                for run in db.runs():
                    assert run.clocks_locked, f"{path.name} run {run.run_id} has unlocked clocks"

    def test_no_bundled_db_claims_the_calibrated_device(self) -> None:
        """The one thing the L40S run must never be mistaken for.

        specsim's shipped operator model is H100 and third-party. If a future sweep ever
        does measure `CALIBRATED_DEVICE`, this test failing is the reminder to go rewrite
        the provenance tags in constants.py rather than quietly keeping the old wording.
        """
        for path in bundled_profile_dbs():
            with ProfileDB.open(path) as db:
                for run in db.runs():
                    assert run.device != CALIBRATED_DEVICE, (
                        f"{path.name} measures {CALIBRATED_DEVICE}, which specsim still "
                        "describes as THIRD_PARTY everywhere. Update the provenance."
                    )


class TestInfoTellsTheTruth:
    @pytest.fixture
    def out(self) -> str:
        result = CliRunner().invoke(main, ["info"])
        assert result.exit_code == 0, result.output
        return result.output

    def test_lists_every_bundled_db(self, out: str) -> None:
        for path in bundled_profile_dbs():
            assert path.name in out

    def test_does_not_claim_the_tier_is_empty(self, out: str) -> None:
        lowered = out.lower()
        for stale in ("empty self_measured", "no self-measured data"):
            assert stale not in lowered, f"`specsim info` still claims: {stale!r}"

    def test_still_says_the_calibrated_device_is_third_party(self, out: str) -> None:
        """Having *some* self-measured data must not be reported as having measured H100."""
        assert CALIBRATED_DEVICE in out
        assert "NOT self-measured" in out
