import pytest
import os

from astropy import units as u
import pint.models
import pint.toa
import pint.residuals
import pint.simulation
import pint.config
from pinttestdata import datadir


parfile = os.path.join(datadir, "NGC6440E.par")
timfile = os.path.join(datadir, "zerophase.tim")
example_parfile = pint.config.examplefile("NGC6440E.par")


class TestAbsPhase:
    def test_phase_zero(self):
        # Check that model phase is 0.0 for a TOA at exactly the TZRMJD
        model = pint.models.get_model(parfile)
        toas = pint.toa.get_TOAs(timfile)

        ph = model.phase(toas, abs_phase=True)
        # Check that integer and fractional phase values are very close to 0.0
        assert ph.int.value == pytest.approx(0.0)
        assert ph.frac.value == pytest.approx(0.0)


def test_tzr_attr():
    model = pint.models.get_model(parfile)
    toas = pint.toa.get_TOAs(timfile)

    assert not toas.tzr
    assert model.components["AbsPhase"].get_TZR_toa(toas).tzr


def test_zero_TZR():
    model = pint.models.get_model(parfile)
    toas = pint.simulation.make_fake_toas_uniform(50000, 51000, 20, model=model)
    toas.adjust_TOAs(10 * u.s)
    r = pint.residuals.Residuals(toas, model)
    assert r.calc_time_mean() > 9 * u.s
    r.zero_TZR()
    r.update()
    assert r.calc_time_mean() < 1 * u.ms


def test_tzr_bipm_version():
    model = pint.models.get_model(example_parfile)

    toas = pint.toa.get_TOAs(timfile, model=model)

    tzr = model.components["AbsPhase"].get_TZR_toa(toas)

    assert tzr.clock_corr_info["bipm_version"] == (toas.clock_corr_info["bipm_version"])


def test_tzr_bipm_version_cache():
    model = pint.models.get_model(example_parfile)
    abs_phase = model.components["AbsPhase"]

    toas_2019 = pint.toa.get_TOAs(timfile, model=model, bipm_version="BIPM2019")
    tzr_2019 = abs_phase.get_TZR_toa(toas_2019)

    toas_2023 = pint.toa.get_TOAs(timfile, model=model, bipm_version="BIPM2023")
    tzr_2023 = abs_phase.get_TZR_toa(toas_2023)

    assert tzr_2019 is not tzr_2023
    assert tzr_2019.clock_corr_info["bipm_version"] == "BIPM2019"
    assert tzr_2023.clock_corr_info["bipm_version"] == "BIPM2023"
