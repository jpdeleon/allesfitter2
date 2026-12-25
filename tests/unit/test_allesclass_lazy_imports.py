"""Regression coverage for dependencies deferred by the package import."""

import numpy as np

SETTINGS = """#name,value
companions_phot,b
companions_rv,
inst_phot,tess
inst_rv,
multiprocess,False
print_progress,False
fast_fit,False
shift_epoch,False
host_ld_law_tess,quad
error_flux_tess,sample
"""
PARAMS = """#name,value,fit,bounds,label,unit,coupled_with
b_rr,0.1,1,uniform 0.0 0.3,,,
b_rsuma,0.15,1,uniform 0.05 0.3,,,
b_cosi,0.0,1,uniform 0 1,,,
b_epoch,0.5,1,uniform 0.0 1.0,,,
b_period,3.5,1,normal 3.5 0.1,,,
host_ldc_q1_tess,0.5,1,uniform 0 1,,,
host_ldc_q2_tess,0.5,1,uniform 0 1,,,
ln_err_flux_tess,-6,1,uniform -10 -1,,,
"""


def test_allesclass_loads_dependencies_lazily(tmp_path):
    """Constructing allesclass must not depend on former eager imports."""
    import allesfitter

    (tmp_path / "settings.csv").write_text(SETTINGS)
    (tmp_path / "params.csv").write_text(PARAMS)
    time = np.linspace(0, 1, 100)
    np.savetxt(
        tmp_path / "tess.csv",
        np.column_stack([time, np.ones_like(time), np.full_like(time, 1e-3)]),
        delimiter=",",
        header="time,flux,flux_err",
    )

    alles = allesfitter.allesclass(str(tmp_path), quiet=True)

    assert alles.BASEMENT is not None
