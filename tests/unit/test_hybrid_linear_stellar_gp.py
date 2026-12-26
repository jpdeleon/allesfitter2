"""hybrid_linear_multi baselines combined with a stellar-variability GP."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("celerite")

from allesfitter import computer, config

INSTS = ("lco", "tess")
ERRORS = {"lco": 2e-3, "tess": 1e-3}
LN_SIGMA, LN_RHO = -6.0, -2.0


def _write_datadir(path, baselines, gp_offset=None):
    settings = [
        "#name,value",
        "companions_phot,b",
        "companions_rv,",
        "inst_phot," + " ".join(INSTS),
        "inst_rv,",
        "multiprocess,False",
        "print_progress,False",
        "fast_fit,False",
        "shift_epoch,False",
        "stellar_var_flux,sample_GP_Matern32",
    ]
    params = [
        "#name,value,fit,bounds,label,unit,coupled_with",
        "b_rr,0.1,1,uniform 0.0 0.3,,,",
        "b_rsuma,0.15,1,uniform 0.05 0.3,,,",
        "b_cosi,0.0,1,uniform 0 1,,,",
        "b_epoch,0.5,1,uniform 0.0 1.0,,,",
        "b_period,3.5,1,normal 3.5 0.1,,,",
        "b_f_c,0,0,uniform -1 1,,,",
        "b_f_s,0,0,uniform -1 1,,,",
        f"stellar_var_gp_matern32_lnsigma_flux,{LN_SIGMA},1,uniform -15 0,,,",
        f"stellar_var_gp_matern32_lnrho_flux,{LN_RHO},1,uniform -5 5,,,",
    ]
    if gp_offset is not None:
        params.append(f"stellar_var_gp_offset_flux,{gp_offset},1,uniform -1 1,,,")
    rng = np.random.default_rng(1)
    for k, inst in enumerate(INSTS):
        settings += [
            f"host_ld_law_{inst},quad",
            f"error_flux_{inst},sample",
            f"baseline_flux_{inst},{baselines[inst]}",
        ]
        if baselines[inst] == "hybrid_linear_multi":
            settings.append(f"baseline_flux_{inst}_cols,airmass bias")
        params += [
            f"dil_{inst},0,0,uniform -1 1,,,",
            f"host_ldc_q1_{inst},0.5,1,uniform 0 1,,,",
            f"host_ldc_q2_{inst},0.5,1,uniform 0 1,,,",
            f"ln_err_flux_{inst},{np.log(ERRORS[inst])},1,uniform -10 -1,,,",
        ]
        time = np.linspace(0, 1, 60) + 0.003 * k
        airmass = 1 + 0.5 * np.cos(np.pi * time)
        flux = 1 + 0.01 * (airmass - 1) + rng.normal(0, ERRORS[inst], time.size)
        np.savetxt(
            path / f"{inst}.csv",
            np.column_stack([time, flux, np.full(time.size, ERRORS[inst]), airmass]),
            delimiter=",",
            header="time,flux,flux_err,airmass",
        )
    (path / "settings.csv").write_text("\n".join(settings) + "\n")
    (path / "params.csv").write_text("\n".join(params) + "\n")
    return str(path)


def _dense_marginal_lnlike(params, baselines, mean):
    """log N(residuals | mean, K + diag(yerr^2) + X (sigma_p^2 I) X^T), without celerite solves."""
    data = config.BASEMENT.data
    residuals, yerr, blocks = [], [], []
    for inst in INSTS:
        residuals.append(data[inst]["flux"] - computer.calculate_model(params, inst, "flux"))
        yerr.append(computer.calculate_yerr_w(params, inst, "flux"))
        if baselines[inst] == "hybrid_linear_multi":
            blocks.append(data[inst]["design_matrix"])
        else:
            blocks.append(np.zeros((data[inst]["time"].size, 0)))
    time = np.concatenate([data[inst]["time"] for inst in INSTS])
    kernel = computer.stellar_var_get_gp(params, "flux").kernel
    cov = kernel.get_value(time[:, None] - time[None, :])
    cov += np.diag(np.concatenate(yerr) ** 2)
    start = 0
    for block in blocks:
        stop = start + block.shape[0]
        cov[start:stop, start:stop] += computer._HYBRID_LINEAR_MULTI_PRIOR_SIGMA**2 * (
            block @ block.T
        )
        start = stop
    r = np.concatenate(residuals) - mean
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, r)
    return -0.5 * z @ z - np.log(np.diag(chol)).sum() - 0.5 * r.size * np.log(2 * np.pi)


@pytest.mark.parametrize("gp_offset", [None, 0.002])
@pytest.mark.parametrize(
    "baselines",
    [
        {"lco": "hybrid_linear_multi", "tess": "none"},
        {"lco": "hybrid_linear_multi", "tess": "hybrid_linear_multi"},
        {"lco": "none", "tess": "none"},
    ],
    ids=["one_inst", "two_insts", "no_hybrid"],
)
def test_lnlike_matches_dense_marginal_likelihood(tmp_path, monkeypatch, baselines, gp_offset):
    # The default prior is so wide that the dense reference covariance is ill-conditioned.
    monkeypatch.setattr(computer, "_HYBRID_LINEAR_MULTI_PRIOR_SIGMA", 0.1)
    config.init(_write_datadir(tmp_path, baselines, gp_offset), quiet=True)
    params = computer.update_params(config.BASEMENT.theta_0)

    lnlike = computer.calculate_lnlike_total(params)

    expected = _dense_marginal_lnlike(params, baselines, gp_offset or 0.0)
    expected += computer.calculate_external_priors(params)
    assert lnlike == pytest.approx(expected, rel=1e-8)


def _write_collinear_datadir(path, cols, stellar_var):
    """One instrument with 100 ppm errors and a hybrid_linear_multi baseline
    on ``cols`` drawn from ``am`` (airmass) and ``am_copy`` (identical)."""
    err = 1e-4
    settings = [
        "#name,value",
        "companions_phot,b",
        "companions_rv,",
        "inst_phot,lco",
        "inst_rv,",
        "multiprocess,False",
        "print_progress,False",
        "fast_fit,False",
        "shift_epoch,False",
        "host_ld_law_lco,quad",
        "error_flux_lco,sample",
        "baseline_flux_lco,hybrid_linear_multi",
        "baseline_flux_lco_cols," + " ".join(cols),
    ]
    params = [
        "#name,value,fit,bounds,label,unit,coupled_with",
        "b_rr,0.1,1,uniform 0.0 0.3,,,",
        "b_rsuma,0.15,1,uniform 0.05 0.3,,,",
        "b_cosi,0.0,1,uniform 0 1,,,",
        "b_epoch,0.5,1,uniform 0.0 1.0,,,",
        "b_period,3.5,1,normal 3.5 0.1,,,",
        "b_f_c,0,0,uniform -1 1,,,",
        "b_f_s,0,0,uniform -1 1,,,",
        "dil_lco,0,0,uniform -1 1,,,",
        "host_ldc_q1_lco,0.5,1,uniform 0 1,,,",
        "host_ldc_q2_lco,0.5,1,uniform 0 1,,,",
        f"ln_err_flux_lco,{np.log(err)},1,uniform -12 -1,,,",
    ]
    if stellar_var:
        settings.append("stellar_var_flux,sample_GP_Matern32")
        params += [
            f"stellar_var_gp_matern32_lnsigma_flux,{LN_SIGMA},1,uniform -15 0,,,",
            f"stellar_var_gp_matern32_lnrho_flux,{LN_RHO},1,uniform -5 5,,,",
        ]
    rng = np.random.default_rng(3)
    time = np.linspace(0, 1, 200)
    airmass = 1 + 0.5 * np.cos(np.pi * time)
    flux = 1 + 0.01 * (airmass - 1) + rng.normal(0, err, time.size)
    np.savetxt(
        path / "lco.csv",
        np.column_stack([time, flux, np.full(time.size, err), airmass, airmass]),
        delimiter=",",
        header="time,flux,flux_err,am,am_copy",
    )
    (path / "settings.csv").write_text("\n".join(settings) + "\n")
    (path / "params.csv").write_text("\n".join(params) + "\n")
    return str(path)


def _lnlike_for(path, cols, stellar_var, design_scale=1.0):
    path.mkdir()
    config.init(_write_collinear_datadir(path, cols, stellar_var), quiet=True)
    data = config.BASEMENT.data["lco"]
    # Covariates are standardised at load time, so any rescaling has to be
    # applied to the stored design matrix itself.
    data["design_matrix"] = design_scale * data["design_matrix"]
    params = computer.update_params(config.BASEMENT.theta_0)
    return computer.calculate_lnlike_total(params)


@pytest.mark.parametrize("stellar_var", [True, False], ids=["stellar_gp", "white_noise"])
def test_collinear_covariates_keep_finite_marginal_likelihood(tmp_path, stellar_var):
    """Two identical covariates under the default (wide) weight prior have the
    same weight-marginalised covariance, σ_p²·2·x xᵀ, as one √2-scaled column,
    so both designs must give the same finite likelihood."""
    duplicated = _lnlike_for(tmp_path / "dup", ["am", "am_copy"], stellar_var)
    single = _lnlike_for(tmp_path / "single", ["am"], stellar_var, design_scale=np.sqrt(2))

    assert np.isfinite(single)
    assert np.isfinite(duplicated)
    assert duplicated == pytest.approx(single, abs=1e-6)
