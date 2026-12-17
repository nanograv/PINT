"""Test for pint solar wind module"""

import os
import copy
import warnings
from io import StringIO
import pytest
import numpy as np
from numpy.testing import assert_allclose

from astropy.time import Time
from astropy import units as u
from pint.models import get_model, get_model_and_toas
from pint.fitter import Fitter
from pint.simulation import make_fake_toas_uniform
from pint.models.solar_wind_dispersion import (
    SolarWindDispersionX,
    SolarWindProxyRegression,
)
from pint.solar_indices import SolarIndexSeries, sfu
import pint.utils
from pinttestdata import datadir


par = """
PSR J1234+5678
F0 1
DM 10
ELAT 0
ELONG 0
PEPOCH 54000
"""

# a model with ELAT > 0
par2 = """
PSR J1234+5678
F0 1
DM 10
ELAT 10
ELONG 0
PEPOCH 54000
"""

march_equinox = Time("2015-03-20 22:45:00").mjd
year = 365.25  # in mjd


@pytest.mark.parametrize("frac", [0, 0.25, 0.5, 0.123])
def test_sun_angle_ecliptic(frac):
    model = get_model(StringIO(par))
    toas = make_fake_toas_uniform(
        march_equinox, march_equinox + 2 * year, 10, model=model, obs="gbt"
    )
    # Sun longitude, from Astronomical Almanac
    sun_n = toas.get_mjds().value - 51544.5
    sun_L = 280.460 + 0.9856474 * sun_n
    sun_g = 357.528 + 0.9856003 * sun_n
    sun_longitude = (
        sun_L
        + 1.915 * np.sin(np.deg2rad(sun_g))
        + 0.020 * np.sin(2 * np.deg2rad(sun_g))
    )
    sun_longitude = (sun_longitude + 180) % 360 - 180
    angles = np.rad2deg(model.sun_angle(toas).value)
    assert_allclose(angles, np.abs(sun_longitude), atol=1)


def test_conjunction():
    model = get_model(StringIO(par))
    t0, elongation = pint.utils.get_conjunction(
        model.get_psr_coords(),
        Time(march_equinox, format="mjd") - 2 * u.d,
        precision="high",
    )
    assert np.isclose(t0.mjd, 57102.1792, atol=1e-4)
    assert np.isclose(elongation, 0 * u.deg, atol=0.1 * u.deg)


def test_solar_wind_delays_positive():
    model = get_model(StringIO("\n".join([par, "NE_SW 1"])))
    toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")
    assert np.all(model.components["SolarWindDispersion"].solar_wind_dm(toas) > 0)


def test_solar_wind_generalmodel():
    # default model
    model = get_model(StringIO("\n".join([par, "NE_SW 1"])))
    # model with general power-law index
    model2 = get_model(StringIO("\n".join([par, "NE_SW 1\nSWM 1"])))
    toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")

    assert np.allclose(
        model2.components["SolarWindDispersion"].solar_wind_delay(toas),
        model.components["SolarWindDispersion"].solar_wind_delay(toas),
    )


def test_solar_wind_generalmodel_deriv():
    # default model
    model = get_model(StringIO("\n".join([par, "NE_SW 1"])))
    # model with general power-law index but the default is p==2 (same as SWM==0)
    model2 = get_model(StringIO("\n".join([par, "NE_SW 1\nSWM 1"])))
    toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")

    assert np.allclose(
        model2.components["SolarWindDispersion"].d_dm_d_ne_sw(toas, "NE_SW").to(u.cm),
        model.components["SolarWindDispersion"].d_dm_d_ne_sw(toas, "NE_SW").to(u.cm),
    )


def test_solar_wind_swm2():
    # should fail for SWM != 0 or 1
    model = get_model(StringIO("\n".join([par, "NE_SW 1\nSWM 2"])))
    with pytest.raises(NotImplementedError):
        toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")


def test_solar_wind_generalmodel_p1():
    # model with general power-law index
    model = get_model(StringIO("\n".join([par, "NE_SW 1\nSWM 1\nSWP 1"])))
    with pytest.raises(NotImplementedError):
        toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")


def test_swx_frozen():
    # SWX model with a single segment to match the default model
    model = get_model(
        StringIO(
            "\n".join(
                [par2, "SWXDM_0001 1\nSWXP_0001 2\nSWXR1_0001 53999\nSWXR2_0001 55000"]
            )
        )
    )
    assert model.SWXP_0001.frozen is True
    assert model.SWXDM_0001.frozen is True
    model = get_model(
        StringIO(
            "\n".join(
                [
                    par2,
                    "SWXDM_0001 1\nSWXP_0001 2 1\nSWXR1_0001 53999\nSWXR2_0001 55000",
                ]
            )
        )
    )
    assert model.SWXP_0001.frozen is False
    model.add_swx_range(54000, 54180, swxdm=10, swxp=1.5, frozen=False)
    assert model.SWXP_0002.frozen is True
    assert model.SWXDM_0002.frozen is False


def test_swx_empty():
    model = get_model(
        StringIO(
            "\n".join(
                [
                    par2,
                    "SWXDM_0001 1\nSWXP_0001 2 1\nSWXR1_0001 54000\nSWXR2_0001 55000",
                ]
            )
        )
    )
    model.add_swx_range(55000, 55500, swxdm=10, swxp=1.5, frozen=False)
    model.add_swx_range(55500, 55501, swxdm=10, swxp=1.5, frozen=False)
    t = make_fake_toas_uniform(54000, 56000, 100, model)
    tofreeze = model.find_empty_masks(t)
    assert "SWXDM_0003" in tofreeze


def test_swx_minmax():
    # default model
    model = get_model(StringIO("\n".join([par2, "NE_SW 1"])))
    # SWX model with a single segment to match the default model
    model2 = get_model(
        StringIO(
            "\n".join(
                [par2, "SWXDM_0001 1\nSWXP_0001 2\nSWXR1_0001 53999\nSWXR2_0001 55000"]
            )
        )
    )
    # because of the way SWX is scaled, scale the input
    scale = model2.get_swscalings()[0]
    model2.SWXDM_0001.quantity = model.get_max_dm() * scale
    assert np.isclose(model.get_max_dm(), model2.get_max_dms()[0] / scale)
    assert np.isclose(model.get_min_dm(), model2.get_min_dms()[0] / scale)


def test_swx_dm():
    # default model
    model = get_model(StringIO("\n".join([par2, "NE_SW 1"])))
    # SWX model with a single segment to match the default model
    model2 = get_model(
        StringIO(
            "\n".join(
                [par2, "SWXDM_0001 1\nSWXP_0001 2\nSWXR1_0001 53999\nSWXR2_0001 55000"]
            )
        )
    )
    # because of the way SWX is scaled, scale the input
    scale = model2.get_swscalings()[0]
    model2.SWXDM_0001.quantity = model.get_max_dm() * scale
    toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")
    assert np.allclose(
        model2.swx_dm(toas) + model.get_min_dm(), model.solar_wind_dm(toas)
    )


def test_swx_delay():
    # default model
    model = get_model(StringIO("\n".join([par2, "NE_SW 1"])))
    # SWX model with a single segment to match the default model
    model2 = get_model(
        StringIO(
            "\n".join(
                [par2, "SWXDM_0001 1\nSWXP_0001 2\nSWXR1_0001 53999\nSWXR2_0001 55000"]
            )
        )
    )
    scale = model2.get_swscalings()[0]
    model2.SWXDM_0001.quantity = model.get_max_dm() * scale
    # change the DM to handle the minimum
    model2.DM.quantity = model.get_min_dm()
    toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")
    assert np.allclose(
        model2.swx_delay(toas)
        + model2.components["DispersionDM"].dispersion_type_delay(toas),
        model.solar_wind_delay(toas),
    )


# def test_swx_derivs():
#     # default model
#     model = get_model(StringIO("\n".join([par2, "NE_SW 1"])))
#     # SWX model with a single segment to match the default model
#     model2 = get_model(
#         StringIO(
#             "\n".join(
#                 [par2, "SWXDM_0001 1\nSWXP_0001 2\nSWXR1_0001 53999\nSWXR2_0001 55000"]
#             )
#         )
#     )
#     model2.SWXDM_0001.quantity = model.get_max_dm() * model2.get_swscalings()[0]
#     toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")
#     assert np.allclose(
#         model2.d_dm_d_param(toas, "SWXDM_0001")
#         * model2.conjunction_solar_wind_geometry(model2.SWXP_0001.value),
#         model.d_dm_d_param(toas, "NE_SW"),
#     )
#     assert np.allclose(
#         model2.d_delay_d_param(toas, "SWXDM_0001")
#         * model2.fiducial_solar_wind_geometry(model2.SWXP_0001.value),
#         model.d_delay_d_param(toas, "NE_SW"),
#     )


def test_swx_getset():
    # default model
    model = get_model(StringIO("\n".join([par2, "NE_SW 1"])))
    # SWX model with a single segment to match the default model
    model2 = get_model(
        StringIO(
            "\n".join(
                [par2, "SWXDM_0001 1\nSWXP_0001 2\nSWXR1_0001 53999\nSWXR2_0001 55000"]
            )
        )
    )
    model2.SWXDM_0001.quantity = model.get_max_dm()
    toas = make_fake_toas_uniform(54000, 54000 + year, 13, model=model, obs="gbt")
    assert np.isclose(model2.get_ne_sws()[0], model.NE_SW.quantity)
    model2.set_ne_sws(model.NE_SW.quantity * 2)
    assert np.isclose(model2.get_ne_sws()[0], 2 * model.NE_SW.quantity)
    model2.set_ne_sws(np.array([model.NE_SW.value * 2]) * model.NE_SW.quantity.unit)
    assert np.isclose(model2.get_ne_sws()[0], 2 * model.NE_SW.quantity)
    with pytest.raises(ValueError):
        model2.set_ne_sws(
            np.array([model.NE_SW.value * 2, model.NE_SW.value])
            * model.NE_SW.quantity.unit
        )


def test_swfit_swm1():
    # default model and TOAs
    model0, t = get_model_and_toas(
        os.path.join(datadir, "2145_swfit.par"), os.path.join(datadir, "2145_swfit.tim")
    )
    # default SWM=0 model
    model1 = copy.deepcopy(model0)
    model1.SWM.value = 0
    # SWM=1 model with p=2
    model2 = copy.deepcopy(model0)
    model2.SWM.value = 1
    model2.SWP.value = 2
    model2.SWP.frozen = True

    f1 = Fitter.auto(t, model1)
    f2 = Fitter.auto(t, model2)

    f1.fit_toas()
    f2.fit_toas()
    assert np.isclose(f1.model.NE_SW.value, f2.model.NE_SW.value)


def test_swfit_swx():
    # default model and TOAs
    model0, t = get_model_and_toas(
        os.path.join(datadir, "2145_swfit.par"), os.path.join(datadir, "2145_swfit.tim")
    )
    # default SWM=0 model
    model1 = copy.deepcopy(model0)
    model1.SWM.value = 0
    # SWX model
    model3 = copy.deepcopy(model0)
    model3.remove_component("SolarWindDispersion")
    model3.add_component(SolarWindDispersionX())
    model3.SWXR1_0001.value = t.get_mjds().min().value
    model3.SWXR2_0001.value = t.get_mjds().max().value
    model3.SWXP_0001.value = 2
    model3.SWXDM_0001.value = 1e-3
    model3.SWXDM_0001.frozen = False

    f1 = Fitter.auto(t, model1)
    f3 = Fitter.auto(t, model3)

    f1.fit_toas()
    f3.fit_toas()
    # make sure to scale SWX model for different definition
    assert np.isclose(
        f1.model.NE_SW.value,
        f3.model.get_ne_sws()[0].value / f3.model.get_swscalings()[0],
    )


def test_swp_fit():
    model = get_model(StringIO("\n".join([par2, "NE_SW 1\nSWM 1\nSWP 2"])))
    toas = make_fake_toas_uniform(54000, 54000 + 365, 153, model=model, obs="gbt")
    for param in model.free_params:
        getattr(model, param).frozen = True
    model.SWP.value = 2.5
    model.SWP.frozen = False
    f = Fitter.auto(toas, model)
    f.fit_toas()
    assert np.isclose(f.model.SWP.value, 2, atol=0.5)


def test_swxp_fit():
    model = get_model(StringIO(par2))
    model.add_component(SolarWindDispersionX())
    model.SWXR1_0001.value = 54000
    model.SWXR2_0001.value = 54365
    model.SWXDM_0001.value = 1e-3
    model.SWXP_0001.value = 2
    toas = make_fake_toas_uniform(54000, 54000 + 365, 153, model=model, obs="gbt")
    for param in model.free_params:
        getattr(model, param).frozen = True
    model.SWXP_0001.value = 2.5
    model.SWXP_0001.frozen = False
    f = Fitter.auto(toas, model)
    f.fit_toas()
    assert np.isclose(f.model.SWXP_0001.value, 2, atol=0.1)


def test_overlapping_swx():
    model = get_model(StringIO(par2))
    model.add_component(SolarWindDispersionX())
    model.SWXR1_0001.value = 54000
    model.SWXR2_0001.value = 54365
    model.SWXDM_0001.value = 10
    model.SWXP_0001.value = 5
    toas = make_fake_toas_uniform(54000, 54000 + 365, 150, model=model, obs="gbt")

    dm = model.components["SolarWindDispersionX"].swx_dm(toas)

    model2 = copy.deepcopy(model)
    model3 = copy.deepcopy(model)

    model2.add_swx_range(54000, 54180, swxdm=10, swxp=1.5)
    dm2 = model2.components["SolarWindDispersionX"].swx_dm(toas)

    model3.SWXR2_0001.value = 54180
    model3.SWXP_0001.value = 1.5
    dm3 = model3.components["SolarWindDispersionX"].swx_dm(toas)
    dm3[toas.get_mjds() >= 54180 * u.d] = 0
    assert np.allclose(dm2 - dm, dm3)


def test_nesw_derivatives():
    par = """
        PSRJ            J1744-1134
        ELONG           266.119458498                 6.000e-09
        ELAT            11.80517508                   3.000e-08
        DM              3.1379                        4.000e-04
        PEPOCH          55000
        F0              245.4261196898081             5.000e-13
        F1              -5.38156E-16                  3.000e-21
        POSEPOCH        59150
        DMEPOCH         55000
        CLK             TT(BIPM2018)
        EPHEM           DE436
        RM              1.62                          9.000e-02
        PX              2.61                          9.000e-02
        DM1             -7.0E-5                       3.000e-05
        PMELONG         19.11                         2.000e-02
        DM2             1.7E-5                        4.000e-06
        PMELAT          -9.21                         1.300e-01
        UNITS           TDB        
        NE_SW           8           1
        NE_SW1          0           1
        NE_SW2          0           1
        SWEPOCH         55000
    """
    m = get_model(StringIO(par))
    t = make_fake_toas_uniform(54500, 55500, 1000, m, add_noise=True)
    ftr = Fitter.auto(t, m)
    ftr.fit_toas()

    assert (
        m.NE_SW.value - ftr.model.NE_SW.value
    ) / ftr.model.NE_SW.uncertainty_value < 3
    assert (
        m.NE_SW1.value - ftr.model.NE_SW1.value
    ) / ftr.model.NE_SW1.uncertainty_value < 3
    assert (
        m.NE_SW2.value - ftr.model.NE_SW2.value
    ) / ftr.model.NE_SW2.uncertainty_value < 3

    m.components["SolarWindDispersion"]


def test_expression():
    par = """
        PSRJ            J1744-1134
        ELONG           266.119458498                 6.000e-09
        ELAT            11.80517508                   3.000e-08
        DM              3.1379                        4.000e-04
        PEPOCH          55000
        F0              245.4261196898081             5.000e-13
        F1              -5.38156E-16                  3.000e-21
        POSEPOCH        59150
        DMEPOCH         55000
        CLK             TT(BIPM2018)
        EPHEM           DE436
        PX              2.61                          9.000e-02
        PMELONG         19.11                         2.000e-02
        PMELAT          -9.21                         1.300e-01
        UNITS           TDB        
        NE_SW           8           1
        NE_SW1          1           1
        SWEPOCH         55000
    """
    m = get_model(StringIO(par))
    t = make_fake_toas_uniform(54500, 55500, 10, m, add_noise=True)

    t0 = m.SWEPOCH.value * u.day
    t1 = t["tdbld"][-1] * u.day
    dt = t1 - t0

    assert np.isclose(
        (
            m.components["SolarWindDispersion"].solar_wind_dm(t)
            / m.components["SolarWindDispersion"].solar_wind_geometry(t)
        )[-1],
        (m.NE_SW.quantity + dt * m.NE_SW1.quantity),
    )


# Par string shared by proxy tests.  ELAT != 0 so S(t) is not degenerate.
_PROXY_PAR = """
PSR J1234+5678
F0 1
DM 10
ELAT 10
ELONG 0
PEPOCH 54000
"""

_TSTART = 54000
_TEND = 54000 + 365.25 * 2  # two years

_BETA0_TRUE = 7.9  # cm^-3, the regression intercept (density at zero proxy flux)
_BETA1_TRUE = 0.42  # cm^-3 per proxy unit; the toy proxy below averages 5.0


def _make_proxy(toas=None):
    """Return (proxy_mjd, proxy_vals) — a sinusoidal solar-cycle proxy."""
    mjds = np.linspace(_TSTART - 100, _TEND + 100, 2000)
    vals = 5.0 + 3.0 * np.sin(2 * np.pi * (mjds - _TSTART) / (11 * 365.25))
    return mjds, vals


def _proxy_model(beta0=_BETA0_TRUE, beta1=_BETA1_TRUE, swm=0):
    """Build a SolarWindProxyRegression model with one proxy loaded.

    The proxy is loaded before the TOAs are made, since evaluating the model with a
    non-zero SWPRBETA1 and no proxy raises.
    """
    base = get_model(StringIO(_PROXY_PAR))
    comp = SolarWindProxyRegression()
    base.add_component(comp)
    base.SWPRBETA0.value = beta0
    base.SWPRBETA1.value = beta1
    base.SWM.value = swm
    proxy_mjd, proxy_vals = _make_proxy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        base.components["SolarWindProxyRegression"].set_proxy(proxy_mjd, proxy_vals)
    toas = make_fake_toas_uniform(_TSTART, _TEND, 50, base, obs="gbt")
    return base, toas, proxy_mjd, proxy_vals


def test_sw_proxy_instantiation():
    """Component can be programmatically added and has the expected parameters."""
    model = get_model(StringIO(_PROXY_PAR))
    model.add_component(SolarWindProxyRegression())
    assert "SolarWindProxyRegression" in model.components
    for par in ("SWPRBETA0", "SWPRBETA1", "SWPRLAG", "SWPRSMOOTH"):
        assert hasattr(model, par), par


def test_sw_proxy_has_no_prefix_parameters():
    """One proxy series only, so the coefficients are plain parameters.

    The digit in SWPRBETA0 / SWPRBETA1 is the order of the regression coefficient,
    not a proxy index.
    """
    model = get_model(StringIO(_PROXY_PAR))
    model.add_component(SolarWindProxyRegression())
    comp = model.components["SolarWindProxyRegression"]
    assert comp.get_prefix_mapping_component("SWPRBETA") == {}
    assert "SWPRLAG" in comp.params and "SWPRLAG1" not in comp.params
    for par in ("SWPRBETA0", "SWPRBETA1", "SWPRLAG"):
        assert (
            getattr(model, par).prefix is None
            if hasattr(getattr(model, par), "prefix")
            else True
        )


def test_sw_proxy_does_not_inherit_ne_sw():
    """The component owns SWPRBETA0 and does not bring NE_SW along.

    SWPRBETA0 is the density at zero proxy flux, while NE_SW is the time-averaged
    density at 1 AU.
    """
    model = get_model(StringIO(_PROXY_PAR))
    model.add_component(SolarWindProxyRegression())
    comp = model.components["SolarWindProxyRegression"]
    assert "NE_SW" not in comp.params
    assert "SWEPOCH" not in comp.params
    assert "SWPRBETA0" in comp.params


def test_sw_proxy_is_mutually_exclusive_with_the_constant_model():
    """Both live in the same category, so only one can be in a model at a time."""
    from pint.models.solar_wind_dispersion import SolarWindDispersion

    assert SolarWindProxyRegression.category == SolarWindDispersion.category


def test_sw_proxy_dm_zero_when_coefficients_zero():
    """DM is zero when both regression coefficients are zero."""
    model, toas, _, _ = _proxy_model(beta0=0.0, beta1=0.0)
    dm = model.components["SolarWindProxyRegression"].solar_wind_dm(toas)
    assert np.all(dm.value == 0.0)


def test_sw_proxy_dm_positive():
    """DM values are positive when the coefficients give a positive density."""
    model, toas, _, _ = _proxy_model()
    dm = model.components["SolarWindProxyRegression"].solar_wind_dm(toas)
    assert np.all(dm.value > 0)


def test_sw_proxy_is_linear_in_the_coefficients():
    """n_E = beta0 + beta1 * u, so the DM is affine in both coefficients."""
    m0, toas, _, _ = _proxy_model(beta0=0.0, beta1=0.0)
    c0 = m0.components["SolarWindProxyRegression"]
    c0.SWPRSMOOTH.value = 0.0  # isolate linearity from the default 81 d smoothing
    geom = c0.solar_wind_geometry(toas)

    m1, _, _, _ = _proxy_model(beta0=1.0, beta1=0.0)
    c1 = m1.components["SolarWindProxyRegression"]
    c1.SWPRSMOOTH.value = 0.0
    ne_b0 = (c1.solar_wind_dm(toas) / geom).to_value(u.cm**-3)
    assert_allclose(ne_b0, 1.0, rtol=1e-10)

    m2, _, _, _ = _proxy_model(beta0=0.0, beta1=1.0)
    c2 = m2.components["SolarWindProxyRegression"]
    c2.SWPRSMOOTH.value = 0.0
    ne_b1 = (c2.solar_wind_dm(toas) / geom).to_value(u.cm**-3)
    mjd, vals = _make_proxy()
    p_expected = np.interp(np.asarray(toas.table["tdbld"].data, dtype=float), mjd, vals)
    assert_allclose(ne_b1, p_expected, rtol=1e-10)


def test_sw_proxy_beta1_is_per_proxy_unit():
    """SWPRBETA1 is cm^-3 per unit of the proxy, with no normalisation anywhere.

    Scaling the proxy values by k and SWPRBETA1 by 1/k leaves the model unchanged.
    """
    model, toas, mjd, vals = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]
    before = comp.solar_wind_dm(toas).value.copy()

    k = 7.0
    comp.set_proxy(mjd, k * vals)
    comp.SWPRBETA1.value = _BETA1_TRUE / k
    assert_allclose(before, comp.solar_wind_dm(toas).value, rtol=1e-12)


def test_sw_proxy_extending_the_series_does_not_redefine_beta1():
    """Appending later rows leaves n_E unchanged over the original epochs."""
    model, toas, mjd, vals = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]
    before = comp.solar_wind_dm(toas).value.copy()

    extra_mjd = np.linspace(mjd[-1] + 30, mjd[-1] + 5000, 300)
    extra_vals = 5.0 + 3.0 * np.sin(2 * np.pi * (extra_mjd - _TSTART) / (11 * 365.25))
    comp.set_proxy(np.concatenate([mjd, extra_mjd]), np.concatenate([vals, extra_vals]))
    after = comp.solar_wind_dm(toas).value

    assert_allclose(before, after, rtol=1e-12)


def test_sw_proxy_normalisation_is_span_independent():
    """Two models covering different spans normalise the proxy identically.

    Both components are evaluated on the same TOAs, so the only thing under test is
    the normalisation.
    """
    mjd, vals = _make_proxy()
    comps = []
    for tend in (_TSTART + 365.25, _TEND):
        base = get_model(StringIO(_PROXY_PAR))
        base.add_component(SolarWindProxyRegression())
        base.SWPRBETA0.value = _BETA0_TRUE
        base.SWPRBETA1.value = _BETA1_TRUE
        comp = base.components["SolarWindProxyRegression"]
        comp.set_proxy(mjd, vals)
        make_fake_toas_uniform(_TSTART, tend, 20, base, obs="gbt")
        comps.append(comp)

    shared = make_fake_toas_uniform(_TSTART, _TEND, 20, comps[1]._parent, obs="gbt")
    p_short = comps[0].get_proxy_at_toas(shared)
    p_long = comps[1].get_proxy_at_toas(shared)
    assert_allclose(p_short, p_long, rtol=1e-12)


def test_sw_proxy_get_mean_ne():
    """get_mean_ne returns beta0 + beta1 * <u>, the quantity to quote."""
    model, toas, mjd, vals = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]
    comp.SWPRSMOOTH.value = 0.0  # compare against the raw series, not the smoothed one
    p_toas = np.interp(np.asarray(toas.table["tdbld"].data, dtype=float), mjd, vals)
    expected = _BETA0_TRUE + _BETA1_TRUE * p_toas.mean()
    assert_allclose(comp.get_mean_ne(toas).to_value(u.cm**-3), expected, rtol=1e-8)


def test_sw_proxy_d_dm_d_beta0_is_the_geometry():
    """dDM/dSWPRBETA0 = S(t) exactly."""
    model, toas, _, _ = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]
    d = comp.d_dm_d_swprbeta0(toas, "SWPRBETA0")
    assert d.shape == (len(toas),)
    assert_allclose(
        d.to_value(u.pc / u.cm**3 / u.cm**-3),
        comp.solar_wind_geometry(toas).to_value(u.pc),
        rtol=1e-12,
    )


def test_sw_proxy_d_dm_d_beta1_units():
    """d_dm_d_beta1 has units pc cm^-3 / cm^-3 = pc and correct shape."""
    model, toas, _, _ = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]

    d = comp.d_dm_d_swprbeta1(toas, "SWPRBETA1")
    assert d.shape == (len(toas),)
    assert d.unit.is_equivalent(u.pc / u.cm**3 / (u.cm**-3))


def test_sw_proxy_d_dm_d_lag1_shape():
    """d_dm_d_lag1 has the right shape."""
    model, toas, _, _ = _proxy_model()
    # Give the lag a non-trivial value for a meaningful derivative
    model.SWPRLAG.value = 5.0
    comp = model.components["SolarWindProxyRegression"]
    d = comp.d_dm_d_swprlag(toas, "SWPRLAG")
    assert d.shape == (len(toas),)


def test_sw_proxy_print_par_reads_back_the_same_model():
    """print_par carries everything needed to rebuild the same n_E(t).

    A par file plus a resolvable proxy series must determine the model.
    """
    model, toas, mjd, vals = _proxy_model(swm=0)
    model.SWPRSMOOTH.value = 60.0
    src = model.components["SolarWindProxyRegression"]
    before = src.solar_wind_dm(toas).value.copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        par_text = src.print_par()
    for par in (
        "SWPRBETA0",
        "SWPRBETA1",
        "SWPRSMOOTH",
        "SWPRSMOOTHKERNEL",
        "SWPRSOURCE",
    ):
        assert par in par_text, par
    assert "SWPRNORM" not in par_text
    assert "NE_SW" not in par_text

    rebuilt = get_model(StringIO(_PROXY_PAR))
    rebuilt.add_component(SolarWindProxyRegression())
    for line in par_text.strip().splitlines():
        name, value = line.split()[0], line.split()[1]
        par = getattr(rebuilt, name)
        # SWPRSOURCE and SWPRSMOOTHKERNEL are named, not numeric
        try:
            par.value = float(value)
        except ValueError:
            par.value = value
    dst = rebuilt.components["SolarWindProxyRegression"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dst.set_proxy(mjd, vals)

    assert_allclose(before, dst.solar_wind_dm(toas).value, rtol=1e-12)


def test_sw_proxy_set_proxy_warns_model_is_not_serialisable():
    """Loading arrays at runtime warns that the model cannot be written to a par.

    A par file can name a series through SWPRSOURCE but has nowhere to put several
    thousand numbers.
    """
    base = get_model(StringIO(_PROXY_PAR))
    base.add_component(SolarWindProxyRegression())
    comp = base.components["SolarWindProxyRegression"]
    mjd, vals = _make_proxy()

    with pytest.warns(UserWarning, match="CANNOT be written to a par file"):
        comp.set_proxy(mjd, vals)
    assert comp.proxy_is_ephemeral

    with pytest.warns(UserWarning, match="will NOT reproduce the model"):
        comp.print_par()


def test_sw_proxy_smoothing_defaults_to_the_f107a_window():
    """SWPRSMOOTH defaults to 81 d, three solar rotations.

    That is the conventional F10.7A window.
    """
    base = get_model(StringIO(_PROXY_PAR))
    base.add_component(SolarWindProxyRegression())
    assert base.SWPRSMOOTH.value == 81.0


def test_sw_proxy_source_defaults_and_is_validated():
    """SWPRSOURCE names the series, defaults to F107, and rejects nonsense."""
    base = get_model(StringIO(_PROXY_PAR))
    base.add_component(SolarWindProxyRegression())
    comp = base.components["SolarWindProxyRegression"]
    assert comp.SWPRSOURCE.value == "F107"

    comp.SWPRSOURCE.value = "not_a_series"
    with pytest.raises(ValueError, match="not a known series"):
        comp.validate()


def test_sw_proxy_delay_positive():
    """solar_wind_delay is positive (delays are positive for dispersion)."""
    model, toas, _, _ = _proxy_model()
    delay = model.components["SolarWindProxyRegression"].solar_wind_delay(toas)
    assert np.all(delay.to_value(u.s) > 0)


def test_sw_proxy_reports_coverage_once_when_it_meets_the_toas():
    """A TOA past the end of the proxy is held at the endpoint, and says so once.

    The report belongs in validate_toas, which runs when the model is paired with
    TOAs and before a fit starts. get_proxy_at_toas runs once per fit iteration and
    again per finite-difference step of the SWPRLAG derivative, so warning there
    repeated the same message tens of times in a real fit.
    """
    model, toas, mjd, vals = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]
    keep = mjd < (_TSTART + _TEND) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        comp.set_proxy(mjd[keep], vals[keep])

    with pytest.warns(UserWarning, match="does not cover"):
        model.validate_toas(toas)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            comp.get_proxy_at_toas(toas)
            comp.d_dm_d_swprlag(toas, "SWPRLAG")
    assert not [w for w in caught if "does not cover" in str(w.message)]


def _rippled_proxy(
    cadence_days, span_days=11 * 365.25, ripple_days=27.0, ripple_amp=15.0
):
    """Solar-cycle proxy with a 27-day ripple, sampled at a given cadence.

    The ripple stands in for the solar-rotation signal that the conventional
    81-day F10.7 mean is meant to remove.  Set ``ripple_amp=0`` for a pure
    11-year cycle: the ripple is undersampled at cadences approaching or
    exceeding 27 d, where it aliases to a long-period beat that no smoothing
    window can remove, so it must be left out of any test that compares
    results across cadences.
    """
    mjds = np.arange(_TSTART, _TSTART + span_days, cadence_days)
    cycle = 100.0 + 50.0 * np.sin(2 * np.pi * (mjds - _TSTART) / (11 * 365.25))
    ripple = ripple_amp * np.sin(2 * np.pi * (mjds - _TSTART) / ripple_days)
    return mjds, cycle + ripple


def _load_proxy(proxy_mjd, proxy_vals, smooth_days):
    """Return the smoothed proxy values for one SWPRSMOOTH setting."""
    model = get_model(StringIO(_PROXY_PAR))
    model.add_component(SolarWindProxyRegression())
    comp = model.components["SolarWindProxyRegression"]
    comp.SWPRSMOOTH.value = smooth_days
    comp.set_proxy(proxy_mjd, proxy_vals)
    return comp.smoothed_proxy().values.value


def test_sw_proxy_smoothing_window_is_in_days_not_samples():
    """An 81-day window keeps the 11-year cycle in a monthly series.

    Without the cadence conversion a monthly series smoothed with SWPRSMOOTH=81
    would be averaged over 81 months and the solar cycle would be erased.
    """
    mjd, vals = _rippled_proxy(cadence_days=30.0)  # monthly sampling
    smoothed = _load_proxy(mjd, vals, smooth_days=81)

    assert np.ptp(smoothed) > 80.0, (
        f"solar cycle was erased by smoothing (ptp={np.ptp(smoothed):.1f}); "
        "SWPRSMOOTH is probably being applied as a sample count"
    )


def test_sw_proxy_smoothing_is_cadence_independent():
    """The same SWPRSMOOTH gives the same physical window at any cadence.

    Uses a pure 11-year cycle, which every cadence tested resolves.
    """
    results = {}
    for cadence in (1.0, 5.0, 30.0):
        mjd, vals = _rippled_proxy(cadence_days=cadence, ripple_amp=0.0)
        smoothed = _load_proxy(mjd, vals, smooth_days=81)
        grid = np.arange(_TSTART + 500, _TSTART + 11 * 365.25 - 500, 10.0)
        results[cadence] = np.interp(grid, mjd, smoothed)

    ref = results[1.0]
    for cadence, curve in results.items():
        assert np.allclose(curve, ref, atol=1.0), (
            f"cadence {cadence} d disagrees with daily sampling by "
            f"{np.abs(curve - ref).max():.2f}"
        )


def test_sw_proxy_smoothing_daily_series_unchanged():
    """For a daily series, days == samples, so behaviour is backward compatible."""
    from scipy.ndimage import uniform_filter1d

    mjd, vals = _rippled_proxy(cadence_days=1.0)
    got = _load_proxy(mjd, vals, smooth_days=81)
    expected = uniform_filter1d(vals, size=81, mode="nearest")
    assert np.allclose(got, expected)


def test_sw_proxy_smoothing_noop_when_series_coarser_than_window():
    """Requesting a window finer than the sampling leaves the series alone."""
    mjd, vals = _rippled_proxy(cadence_days=30.0)
    got = _load_proxy(mjd, vals, smooth_days=7)  # < one sample
    assert np.allclose(got, vals)


def test_sw_proxy_smoothing_follows_the_parameter_without_reloading():
    """Changing SWPRSMOOTH changes the model; the raw series is kept intact."""
    mjd, vals = _rippled_proxy(cadence_days=1.0)
    model = get_model(StringIO(_PROXY_PAR))
    model.add_component(SolarWindProxyRegression())
    comp = model.components["SolarWindProxyRegression"]
    comp.set_proxy(mjd, vals)

    comp.SWPRSMOOTH.value = 0.0
    assert np.allclose(comp.smoothed_proxy().values.value, vals)

    comp.SWPRSMOOTH.value = 81.0
    assert not np.allclose(comp.smoothed_proxy().values.value, vals)
    assert np.allclose(comp.proxy_vals.value, vals)
    assert comp.proxy_series.smooth_days == 0.0
    assert comp.smoothed_proxy().smooth_days == 81.0


def test_sw_proxy_set_proxy_sorts_by_epoch():
    """Unsorted input is sorted, so np.interp() downstream stays valid."""
    mjd, vals = _rippled_proxy(cadence_days=30.0)
    shuffled = np.random.default_rng(0).permutation(len(mjd))

    model = get_model(StringIO(_PROXY_PAR))
    model.add_component(SolarWindProxyRegression())
    comp = model.components["SolarWindProxyRegression"]
    comp.set_proxy(mjd[shuffled], vals[shuffled])

    assert np.all(np.diff(comp.proxy_mjd) > 0)
    assert np.allclose(comp.proxy_mjd, mjd)
    assert np.allclose(comp.proxy_vals.value, vals)


def test_sw_proxy_reaches_the_fit_as_bare_magnitudes():
    """The proxy loses its unit at the model boundary.

    ``SWPRBETA1`` is declared in cm^-3 but is physically cm^-3 per proxy unit, and a
    PINT parameter cannot carry a unit that depends on ``SWPRSOURCE``.
    """
    model, toas, mjd, vals = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]

    assert comp.proxy_series.unit == u.dimensionless_unscaled  # set from plain arrays
    assert not isinstance(comp.get_proxy_at_toas(toas), u.Quantity)
    assert comp.sw_proxy_ne(toas).unit == u.cm**-3
    assert comp.solar_wind_dm(toas).unit.is_equivalent(u.pc / u.cm**3)
    assert comp.get_mean_ne(toas).unit == u.cm**-3


def test_sw_proxy_smoothing_kernel_comes_from_the_par_file():
    """Which kernel is applied is part of the model, not of the calling script."""
    model, toas, mjd, vals = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]

    assert comp.SWPRSMOOTHKERNEL.value == "BOX"
    box = comp.smoothed_proxy()
    assert box.smooth_kernel == "box"
    assert box.smooth_days == comp.SWPRSMOOTH.value

    comp.SWPRSMOOTHKERNEL.value = "GAUSSIAN"
    gaussian = comp.smoothed_proxy()
    assert gaussian.smooth_kernel == "gaussian"
    assert not np.allclose(box.values.value, gaussian.values.value)
    assert comp.proxy_series.smooth_days == 0.0  # the stored series stays raw

    dm_gaussian = comp.solar_wind_dm(toas).value
    comp.SWPRSMOOTHKERNEL.value = "BOX"
    assert not np.allclose(dm_gaussian, comp.solar_wind_dm(toas).value)

    comp.SWPRSMOOTHKERNEL.value = "gaussian"
    model.validate()
    assert_allclose(comp.smoothed_proxy().values.value, gaussian.values.value)
    assert "SWPRSMOOTHKERNEL GAUSSIAN" in " ".join(comp.print_par().split())

    comp.SWPRSMOOTHKERNEL.value = "lanczos"
    with pytest.raises(ValueError, match="not a known smoothing kernel"):
        model.validate()


def test_sw_proxy_set_proxy_takes_an_explicit_unit():
    """The series can be labelled, and a wrong label is caught rather than carried."""
    model = get_model(StringIO(_PROXY_PAR))
    model.add_component(SolarWindProxyRegression())
    comp = model.components["SolarWindProxyRegression"]
    mjd, vals = _make_proxy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        comp.set_proxy(mjd, vals, unit=sfu)
    assert comp.proxy_series.unit == sfu
    assert comp.proxy_series.get_metadata()["unit"] == "sfu"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        comp.set_proxy(mjd, vals * 1e4 * u.Jy, unit=sfu)
    assert comp.proxy_series.unit == sfu
    assert_allclose(comp.proxy_series.values.value, vals, rtol=1e-12)

    with pytest.raises(u.UnitConversionError):
        comp.set_proxy(mjd, vals * u.cm**-3, unit=sfu)


def test_sw_proxy_smoothed_proxy_returns_a_series():
    """One object carries the epochs, the values and their unit."""
    model, toas, mjd, vals = _proxy_model()
    comp = model.components["SolarWindProxyRegression"]
    smoothed = comp.smoothed_proxy()
    assert isinstance(smoothed, SolarIndexSeries)
    assert len(smoothed) == len(mjd)
    assert smoothed.smooth_days == comp.SWPRSMOOTH.value
    assert comp.proxy_series.smooth_days == 0.0


def test_sw_proxy_set_proxy_rejects_mismatched_shapes():
    """Mismatched input lengths are caught rather than silently misaligning."""
    model = get_model(StringIO(_PROXY_PAR))
    model.add_component(SolarWindProxyRegression())
    comp = model.components["SolarWindProxyRegression"]
    with pytest.raises(ValueError):
        comp.set_proxy(np.arange(10.0), np.arange(9.0))


def test_sw_proxy_is_selected_by_the_model_builder():
    """A par file carrying SWPRBETA0/SWPRBETA1 builds the component on its own.

    The component is registered, so no add_component call is needed, and the series
    is resolved lazily, so building the model touches no data.
    """
    par = _PROXY_PAR + "SWPRBETA0 0.0307\nSWPRBETA1 0.0695\nSWPRSOURCE F107\n"
    model = get_model(StringIO(par))
    assert "SolarWindProxyRegression" in model.components
    assert model.SWPRBETA0.value == 0.0307
    assert model.SWPRBETA1.value == 0.0695
    assert model.SWPRSOURCE.value == "F107"
    # Lazily: nothing is loaded by building the model.
    assert model.components["SolarWindProxyRegression"].proxy_series is None
    assert model.components["SolarWindProxyRegression"].proxy_mjd is None

    # Registering it must not change what a conventional par file builds.
    const = get_model(StringIO(_PROXY_PAR + "NE_SW 7.0\n"))
    assert "SolarWindDispersion" in const.components
    assert "SolarWindProxyRegression" not in const.components

    bare = get_model(StringIO(_PROXY_PAR))
    assert not [c for c in bare.components if c.startswith("SolarWind")]


def _drao_table(mjds, fluxes):
    """A minimal DRAO fluxtable.txt, in the fixed-width two-line format."""
    header = (
        "fluxdate    fluxtime    fluxjulian    fluxcarrington  "
        "fluxobsflux  fluxadjflux  fluxursi\n"
        "----------  ----------  ------------  --------------  "
        "-----------  -----------  ----------\n"
    )
    rows = []
    for mjd, flux in zip(mjds, fluxes):
        date = Time(mjd, format="mjd").strftime("%Y%m%d")
        rows.append(
            f"{date:<10}  {'170000':<10}  {mjd + 2400000.5:<12.3f}  "
            f"{'002022.605':<14}  {flux:<11.1f}  {flux:<11.1f}  {flux:<10.1f}"
        )
    return header + "\n".join(rows) + "\n"


@pytest.fixture
def proxy_fluxtable(tmp_path):
    """A DRAO table spanning the TOAs the proxy tests simulate."""
    mjds = np.arange(_TSTART - 200, _TEND + 200, 10.0)
    fluxes = 100.0 + 50.0 * np.sin(2 * np.pi * (mjds - _TSTART) / (11 * 365.25))
    p = tmp_path / "fluxtable.txt"
    p.write_text(_drao_table(mjds, fluxes))
    return p


def test_sw_proxy_loads_a_named_series_from_a_path(proxy_fluxtable):
    """load_proxy_from_source reads SWPRSOURCE, and a path makes it ephemeral.

    A path is machine-specific, so the model it produces cannot be rebuilt from
    the par file and has to say so.
    """
    model = get_model(
        StringIO(_PROXY_PAR + "SWPRBETA0 2.0\nSWPRBETA1 0.05\nSWPRSOURCE F107\n")
    )
    comp = model.components["SolarWindProxyRegression"]
    with pytest.warns(UserWarning, match="CANNOT be written to a par file"):
        comp.load_proxy_from_source(path=proxy_fluxtable)

    assert comp.proxy_series.name == "f107"
    assert comp.proxy_series.unit == sfu
    assert comp.proxy_is_ephemeral


def test_sw_proxy_resolves_its_series_on_first_use(proxy_fluxtable, monkeypatch):
    """smoothed_proxy() resolves SWPRSOURCE rather than setup() doing it.

    A model built from a par file alone evaluates, and stays serialisable because
    the series came from the name the par file carries.
    """
    monkeypatch.setenv("PINT_SOLAR_INDICES", str(proxy_fluxtable.parent))
    model = get_model(
        StringIO(_PROXY_PAR + "SWPRBETA0 2.0\nSWPRBETA1 0.05\nSWPRSOURCE F107\n")
    )
    comp = model.components["SolarWindProxyRegression"]
    assert comp.proxy_series is None

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        smoothed = comp.smoothed_proxy()

    assert len(smoothed) > 100
    assert not comp.proxy_is_ephemeral


def test_sw_proxy_geometry_follows_swm1():
    """SWM=1 uses the You et al. path length, which differs from SWM=0 at p != 2."""
    model0, toas, _, _ = _proxy_model(swm=0)
    model1, _, _, _ = _proxy_model(swm=1)
    model1.SWP.value = 2.5
    geom0 = model0.components["SolarWindProxyRegression"].solar_wind_geometry(toas)
    geom1 = model1.components["SolarWindProxyRegression"].solar_wind_geometry(toas)
    assert geom1.unit.is_equivalent(u.pc)
    assert geom1.shape == geom0.shape
    assert not np.allclose(geom1.to_value(u.pc), geom0.to_value(u.pc))


def test_sw_proxy_d_dm_d_swp_is_the_density_times_the_geometry_derivative():
    """dDM/dSWP = n_E(t) dS(t)/dSWP, with n_E the full regression."""
    model, toas, _, _ = _proxy_model(swm=1)
    model.SWP.value = 2.0
    comp = model.components["SolarWindProxyRegression"]

    d = comp.d_dm_d_swp(toas, "SWP")
    expected = comp.sw_proxy_ne(toas) * comp.d_solar_wind_geometry_d_swp(toas, "SWP")
    assert_allclose(
        d.to_value(u.pc / u.cm**3), expected.to_value(u.pc / u.cm**3), rtol=1e-12
    )
    assert np.all(np.isfinite(d.value)) and np.any(d.value != 0.0)

    # The density is the regression rather than a constant, so scaling both
    # coefficients scales the derivative with it.
    model.SWPRBETA0.value *= 3.0
    model.SWPRBETA1.value *= 3.0
    assert_allclose(
        comp.d_dm_d_swp(toas, "SWP").to_value(u.pc / u.cm**3),
        3.0 * d.to_value(u.pc / u.cm**3),
        rtol=1e-12,
    )


def test_sw_proxy_swp_derivative_needs_a_variable_index():
    """SWP has no meaning under SWM=0, so its derivative refuses rather than returns 0."""
    model, toas, _, _ = _proxy_model(swm=0)
    comp = model.components["SolarWindProxyRegression"]
    with pytest.raises(ValueError, match="power-law index not valid"):
        comp.d_solar_wind_geometry_d_swp(toas, "SWP")


def test_sw_proxy_rejects_an_unsupported_swm():
    """Only the two published geometries exist, and each entry point says so."""
    model, toas, _, _ = _proxy_model(swm=0)
    comp = model.components["SolarWindProxyRegression"]
    with pytest.raises(ValueError, match="not implemented for SWM 2"):
        model.SWM.value = 2
        model.validate()

    # Reached only by setting SWM past validate(), so each guard is its own check.
    for call in (
        lambda: comp.solar_wind_dm(toas),
        lambda: comp.solar_wind_geometry(toas),
        lambda: comp.d_solar_wind_geometry_d_swp(toas, "SWP"),
    ):
        with pytest.raises(NotImplementedError, match="not implemented for SWM 2"):
            call()


def test_sw_proxy_delay_derivatives_are_the_dm_derivatives_scaled():
    """Every delay derivative goes through d_delay_d_dmparam.

    That is what the fitter calls, so the registered delay functions have to be
    the DM derivatives times dDelay/dDM rather than anything of their own.
    """
    model, toas, _, _ = _proxy_model(swm=1)
    model.SWPRLAG.value = 5.0
    model.SWP.value = 2.0
    comp = model.components["SolarWindProxyRegression"]

    for par in ("SWPRBETA0", "SWPRBETA1", "SWPRLAG", "SWP"):
        delay_deriv = getattr(comp, f"d_delay_d_{par.lower()}")(toas, par)
        assert_allclose(
            delay_deriv.to_value(u.s / getattr(model, par).units),
            comp.d_delay_d_dmparam(toas, par).to_value(u.s / getattr(model, par).units),
            rtol=1e-12,
        )


def test_sw_proxy_print_par_is_silent_when_the_series_is_named(
    proxy_fluxtable, monkeypatch
):
    """A model whose series came from SWPRSOURCE round-trips, so nothing is warned.

    The warning exists for a proxy handed over as arrays; a named series is
    exactly what the par file can reproduce.
    """
    monkeypatch.setenv("PINT_SOLAR_INDICES", str(proxy_fluxtable.parent))
    model = get_model(
        StringIO(_PROXY_PAR + "SWPRBETA0 2.0\nSWPRBETA1 0.05\nSWPRSOURCE F107\n")
    )
    comp = model.components["SolarWindProxyRegression"]
    comp.load_proxy_from_source(download_policy="never")

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        par = comp.print_par()
    assert "F107" in par and "SWPRSOURCE" in par
