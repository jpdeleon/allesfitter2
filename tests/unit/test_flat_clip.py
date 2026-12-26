"""Tests for the flux_min_flat / flux_max_flat clip (Basement.apply_flat_clip)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("celerite")

from allesfitter import config
from allesfitter.computer import calculate_lnlike_total, update_params

N_POINTS = 200
OUTLIERS = [20, 90, 150]
FLUX_MIN = 0.98

PARAMS = """#name,value,fit,bounds,label,unit,coupled_with
b_rr,0.05,1,uniform 0.0 0.3,,,
b_rsuma,0.15,1,uniform 0.05 0.3,,,
b_cosi,0.0,1,uniform 0 1,,,
b_epoch,0.5,1,uniform 0.0 1.0,,,
b_period,3.5,1,normal 3.5 0.1,,,
b_f_c,0,0,uniform -1 1,,,
b_f_s,0,0,uniform -1 1,,,
"""
INST_PARAMS = """dil_{i},0,0,uniform -1 1,,,
host_ldc_q1_{i},0.5,1,uniform 0 1,,,
host_ldc_q2_{i},0.5,1,uniform 0 1,,,
ln_err_flux_{i},-6,1,uniform -10 -1,,,
"""
STELLAR_GP_PARAMS = """stellar_var_gp_matern32_lnsigma_flux,-7,1,uniform -15 0,,,
stellar_var_gp_matern32_lnrho_flux,0,1,uniform -5 5,,,
"""
BASELINE_GP_PARAMS = """baseline_gp_matern32_lnsigma_flux_lco,-9,1,uniform -15 0,,,
baseline_gp_matern32_lnrho_flux_lco,-1,1,uniform -5 5,,,
"""


def _write_datadir(path, settings="", params="", insts=("lco",)):
    lines = [
        "#name,value",
        "companions_phot,b",
        "companions_rv,",
        "inst_phot," + " ".join(insts),
        "inst_rv,",
        "multiprocess,False",
        "print_progress,False",
        "fast_fit,False",
        "shift_epoch,False",
        f"flux_min_flat,{FLUX_MIN}",
    ]
    all_params = PARAMS
    rng = np.random.default_rng(0)
    for k, inst in enumerate(insts):
        lines += [f"host_ld_law_{inst},quad", f"error_flux_{inst},sample"]
        all_params += INST_PARAMS.format(i=inst)
        time = np.linspace(0, 1, N_POINTS) + 0.001 * k
        flux = 1 + rng.normal(0, 1e-3, N_POINTS)
        flux[OUTLIERS] = 0.9
        airmass = 1 + 0.5 * np.cos(np.pi * time)
        np.savetxt(
            path / f"{inst}.csv",
            np.column_stack([time, flux, np.full(N_POINTS, 1e-3), airmass]),
            delimiter=",",
            header="time,flux,flux_err,airmass",
        )
    (path / "settings.csv").write_text("\n".join(lines) + "\n" + settings)
    (path / "params.csv").write_text(all_params + params)
    return str(path)


def _lnlike():
    return calculate_lnlike_total(update_params(config.BASEMENT.theta_0))


@pytest.mark.parametrize(
    "settings, params",
    [
        ("", ""),
        ("baseline_flux_lco,sample_linear_multi\nbaseline_flux_lco_cols,airmass bias\n", ""),
        ("baseline_flux_lco,hybrid_linear_multi\nbaseline_flux_lco_cols,airmass bias\n", ""),
        ("stellar_var_flux,sample_GP_Matern32\n", STELLAR_GP_PARAMS),
        (
            "baseline_flux_lco,sample_GP_Matern32\nbaseline_flux_lco_against,airmass\n",
            BASELINE_GP_PARAMS,
        ),
    ],
    ids=["none", "sample_linear", "hybrid_linear", "stellar_gp", "covariate_gp"],
)
def test_clip_drops_outliers_and_keeps_every_array_aligned(tmp_path, settings, params):
    config.init(_write_datadir(tmp_path, settings, params), quiet=True)

    data = config.BASEMENT.data
    n_kept = N_POINTS - len(OUTLIERS)
    assert len(data["lco"]["time"]) == n_kept
    assert data["lco"]["flux"].min() > FLUX_MIN
    assert {len(v) for v in data["lco"]["covariates"].values()} == {n_kept}
    assert len(data["inst_phot"]["time"]) == n_kept
    assert np.isfinite(_lnlike())


def test_clip_handles_several_instruments_sharing_a_stellar_gp(tmp_path):
    settings = "stellar_var_flux,sample_GP_Matern32\n"

    config.init(
        _write_datadir(tmp_path, settings, STELLAR_GP_PARAMS, insts=("lco", "tess")), quiet=True
    )

    data = config.BASEMENT.data
    n_kept = N_POINTS - len(OUTLIERS)
    assert len(data["lco"]["time"]) == len(data["tess"]["time"]) == n_kept
    assert len(data["inst_phot"]["time"]) == 2 * n_kept
    assert np.all(np.diff(data["inst_phot"]["time"]) > 0)
    assert np.isfinite(_lnlike())


def test_clip_raises_when_the_trend_cannot_be_computed(tmp_path, monkeypatch):
    def _fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("allesfitter.computer.calculate_model", _fail)

    with pytest.raises(ValueError, match="flux_min_flat.*lco.*boom"):
        config.init(_write_datadir(tmp_path), quiet=True)


def test_clip_uses_the_joint_stellar_gp_of_all_instruments(tmp_path):
    """Two instruments see the same 3% stellar dimming. The noisier one ("tess",
    large assumed error) barely constrains a GP on its own, so conditioning
    the GP on it alone leaves its flux near 0.97 and flux_min_flat=0.98 would
    drop every tess point. The joint GP, informed by the precise "lco" data,
    flattens tess to ~1.0 and nothing is dropped."""
    lines = [
        "#name,value",
        "companions_phot,b",
        "companions_rv,",
        "inst_phot,lco tess",
        "inst_rv,",
        "multiprocess,False",
        "print_progress,False",
        "fast_fit,False",
        "shift_epoch,False",
        f"flux_min_flat,{FLUX_MIN}",
        "stellar_var_flux,sample_GP_Matern32",
    ]
    params = PARAMS + (
        "stellar_var_gp_matern32_lnsigma_flux,-3,1,uniform -15 0,,,\n"
        "stellar_var_gp_matern32_lnrho_flux,0,1,uniform -5 5,,,\n"
    )
    rng = np.random.default_rng(0)
    for k, (inst, noise, ln_err) in enumerate([("lco", 1e-4, -9), ("tess", 3e-3, 0)]):
        lines += [f"host_ld_law_{inst},quad", f"error_flux_{inst},sample"]
        params += INST_PARAMS.format(i=inst).replace(
            f"ln_err_flux_{inst},-6,1,uniform -10 -1",
            f"ln_err_flux_{inst},{ln_err},1,uniform -10 1",
        )
        time = np.linspace(0, 1, N_POINTS) + 0.001 * k
        flux = 0.97 + rng.normal(0, noise, N_POINTS)
        np.savetxt(
            tmp_path / f"{inst}.csv",
            np.column_stack([time, flux, np.full(N_POINTS, noise)]),
            delimiter=",",
            header="time,flux,flux_err",
        )
    (tmp_path / "settings.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "params.csv").write_text(params)

    config.init(str(tmp_path), quiet=True)

    data = config.BASEMENT.data
    assert len(data["lco"]["time"]) == N_POINTS
    assert len(data["tess"]["time"]) == N_POINTS
    assert np.isfinite(_lnlike())
