#!/bin/env python

from io import StringIO

import polars as pl
import numpy as np
import holoviews as hv

PLOT = False


def diagnostic_plot_single(da):
    if len(da.dims) <= 1:
        return da.hvplot()
    elif "wavelength" in da.dims and "time" in da.dims:
        # plot 30 time steps
        N = len(da.time)
        da = da.isel(time=slice(None, None, int(N / 30)))
        return da.hvplot.line(x="wavelength", by="time")


def diagnostic_plot(ds, fname):
    e = hv.Layout([diagnostic_plot_single(ds[v]) for v in ds.data_vars]).cols(2)
    hv.save(e, fname)


def load_calfile(cal_csv):
    """Load calibration file (usually called SNA1909B.CAL or similar) and return
    an xarray dataset with the following variables:
    - ENO3: extinction coefficient for nitrate
    - ESW_Tcal: extinction coefficient for seawater at calibration temperature
    - T_ESW_cal: temperature at which ESW_Tcal was measured
    - intensity_ref: reference intensity
    - wavelength: wavelength in nm
    """
    with open(cal_csv) as f:
        cal = StringIO(
            "".join([line for line in f.readlines() if line.startswith("E")])
        )
    return (
        pl.read_csv(
            cal,
            has_header=False,
            new_columns=[
                "E",
                "wavelength",
                "ENO3",
                "ESW_Tcal",
                "T_ESW_cal",
                "intensity_ref",
            ],
        )[["wavelength", "ENO3", "ESW_Tcal", "T_ESW_cal", "intensity_ref"]]
        .to_pandas()
        .set_index("wavelength")
        .to_xarray()
    )


def merge_data(lightframes_ds, darkframes_ds, cal_csv):
    """Merge light and dark frames (xarray datasets) and add calibration data."""
    if PLOT:
        diagnostic_plot(lightframes_ds, "log/lightframes.html")

    if PLOT:
        diagnostic_plot(darkframes_ds, "log/darkframes.html")

    lightframes_ds["intensity_dark"] = (
        ["time", "wavelength"],
        darkframes_ds.sel(time=lightframes_ds.time, method="nearest").intensity.values,
    )
    cal = load_calfile(cal_csv)
    if PLOT:
        diagnostic_plot(cal, "log/cal.html")

    lightframes_ds["wavelength"] = cal["wavelength"]
    lightframes_ds["wavelength"].attrs.update(
        {
            "standard_name": "radiation_wavelength",
            "units": "nm",
        }
    )

    ds = lightframes_ds.merge(cal)

    if PLOT:
        diagnostic_plot(ds, "log/all_data.html")

    return ds


def calc_absorbance(ds):
    """Calculate absorbance from raw intensity.
    Adds the following variables to the dataset in-place:
    - absorbance_raw
    - absorbance
    - baseline
    """
    # Raw absorbance: log-scaled intensity, dark spectrum factored out.
    ds["absorbance_raw"] = -np.log10(
        (ds.intensity - ds.intensity_dark) / (ds.intensity_ref - ds.intensity_dark)
    )
    ds["absorbance_raw"].attrs.update(
        {"long_name": "Absorbance measured by instrument", "units": "1"}
    )

    # Baseline: linear fit to absorbance in 240-260 nm wavelength range
    ds["baseline"] = (
        ["wavelength", "time"],
        get_baseline(ds["absorbance_raw"]),
        {
            "long_name": "Baseline absorbance found by linear fit in 240-260 nm wavelength band",
            "units": "1",
        },
    )
    ds["absorbance"] = ds["absorbance_raw"] - ds["baseline"]
    ds["absorbance"].attrs.update({"long_name": "Raw absorbance minus baseline"})


def get_baseline(da):
    """Calculate baseline absorbance by linear fit to absorbance in 240-260 nm wavelength range."""
    assert da.name == "absorbance_raw", "Input data array must be called absorbance_raw"
    # fit in the 240-260 nm wavelength range
    da0 = da.sel(wavelength=slice(240, 260))
    A0 = np.c_[np.ones_like(da0["wavelength"]), da0["wavelength"]]
    xfit, res, rank, s = np.linalg.lstsq(
        A0, da0.transpose("wavelength", "time").values, rcond=None
    )
    # apply fit across whole wavelength range
    A = np.c_[np.ones_like(da["wavelength"]), da["wavelength"]]
    baseline = A @ xfit
    return baseline


def fit_spectra(ds):
    """Fit spectra to get nitrate concentration.
    Adds the following variables to the dataset in-place:
    - absorbance_corrected
    - absorbance_fit
    - rmse_fit
    - nitrate
    - ASW_Tcal: absorbance at calibration temperature
    - ASW_Tis: absorbance at in situ temperature
    - ESW_Tis: extinction coefficient at in situ temperature
    - ASE_Tis: absorbance spectrum expected due to seawater
    """

    calc_absorbance_seawater_estimated(ds)

    extinction_nitrate = ds.ENO3
    wavelengths = ds.wavelength

    # Eqn. 7
    ds["absorbance_corrected"] = ds["absorbance"] - ds["ASE_Tis"]
    ds["absorbance_corrected"].attrs.update(
        {
            "long_name": "Absorbance corrected for baseline, temperature, and salinity (Eq. 7)"
        }
    )

    A = np.c_[np.ones_like(wavelengths), extinction_nitrate, wavelengths]
    xfit, res, rank, s = np.linalg.lstsq(
        A, ds.absorbance_corrected.transpose("wavelength", "time").values, rcond=None
    )
    ds["absorbance_fit"] = (
        ["wavelength", "time"],
        A @ xfit,
        {"long_name": "Absorbance predicted by linear fit"},
    )
    ds["rmse_fit"] = np.sqrt(
        ((ds["absorbance_fit"] - ds["absorbance"]) ** 2).mean("wavelength")
    )
    ds["rmse_fit"].attrs.update(
        {"long_name": "Root mean square error of fitted absorbance spectra"}
    )
    ds["nitrate"] = (
        ["time"],
        xfit[1, :],
        {
            "standard_name": "moles_of_nitrate_per_unit_mass_in_sea_water",
            "units": "m mol m-3",
            "long_name": "Nitrate concentration corrected for in situ temperature and salinity",
            "coverage_content_type": "physicalMeasurement",
            "valid_min": 0.0,
            "comment": "Post-processed using the temperate and salinity correction following Sakamoto et al. 2009, doi:10.4319/lom.2009.7.132",
        },
    )

    return xfit, res, rank, s, A


def get_ASW(temp, wavelen):
    """Calculate absorbance due to seawater.
    Based on Sakamoto et al. 2009, doi:10.4319/lom.2009.7.132
    Input arrays must be broadcastable:
        temp: temperature in degrees Celsius
        wavelen: wavelength in nm"""
    coefA = 1.1500276
    coefB = 0.02840
    coefC = -0.3101349
    coefD = 0.001222
    return (coefA + coefB * temp) * np.exp((coefC + coefD * temp) * (wavelen - 210.0))


def calc_absorbance_seawater_estimated(ds):
    """Calculate absorbance due to seawater.
    Adds the following variables to the dataset in-place:
    - ASW_Tcal: absorbance at calibration temperature
    - ASW_Tis: absorbance at in situ temperature
    - ESW_Tis: extinction coefficient at in situ temperature
    - ASE_Tis: absorbance spectrum expected due to seawater"""

    Tcal = 20  # calibration temperature

    # Eqn. 4
    ds["ASW_Tcal"] = get_ASW(Tcal, ds["wavelength"])
    ds["ASW_Tcal"].attrs.update(
        {"long_name": "Seawater absorbance at calibration temperature"}
    )

    ds["ASW_Tis"] = get_ASW(ds["temperature"], ds["wavelength"])
    ds["ASW_Tis"].attrs.update(
        {"long_name": "Seawater absorbance at in situ temperature"}
    )

    # Eqn . 5
    ds["ESW_Tis"] = ds["ESW_Tcal"] * ds["ASW_Tis"] / ds["ASW_Tcal"]
    ds["ESW_Tis"].attrs.update(
        {"long_name": "Sea salt extinction coefficient at in situ temperature"}
    )

    # Eqn. 6
    ds["ASE_Tis"] = ds["ESW_Tis"] * ds["salinity"]
    ds["ASE_Tis"].attrs.update(
        {"long_name": "Absorbance spectrum expected due to seawater"}
    )


def check_dataset(ds, vars):
    """Check the dataset for dimensions and variables."""
    assert ds.dims[0] == "time", "First dimension must be time"
    assert ds.dims[1] == "wavelength", "Second dimension must be wavelength"
    for v in vars:
        assert v in ds.data_vars, f"Dataset must have {v} variable"
