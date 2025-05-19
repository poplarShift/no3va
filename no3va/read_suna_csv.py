#!/bin/env python

import polars as pl
import xarray as xr

PLOT = False  #
channel_names = [f"CHANNEL{i:03d}" for i in range(1, 257)]

headers = (
    [
        "headersno",
        "DATE",
        "TIME",
        "Nitrate concentration [μM]",
        "Nitrogen in nitrate [mg l-1]",
        "Absorbance at 254 nm",
        "Absorbance at 350 nm",
        "Bromide trace [mg l-1]",
        "Spectrum average",
        "Dark value used for fit",
        "Integration time factor",
    ]
    + channel_names
    + [
        "Internal temperature [deg C]",
        "Spectrometer temperature [deg C]",
        "Lamp temperature [deg C]",
        "Cumulative lamp on-time [s]",
        "Relative Humidity [%]",
        "Main Voltage [V]",
        "Lamp Voltage [V]",
        "Internal Voltage [V]",
        "Main Current [mA]",
        "Fit Aux 1",
        "Fit Aux 2",
        "Fit Base 1",
        "Fit Base 2",
        "Fit RMSE",
        "CTD Time [seconds since 1970]",
        "CTD Salinity [PSU]",
        "CTD Temperature [deg C]",
        "CTD Pressure [dBar]",
        "checksum",
    ]
)

headers_without_channels = [n for n in headers if n not in channel_names]


def load_data_csv(data_csv) -> xr.Dataset:
    df = pl.read_csv(data_csv, has_header=False, new_columns=headers).sort(
        by=["DATE", "TIME"]
    )

    year = (df["DATE"] / 1e3).floor()
    doy = df["DATE"] - year * 1e3
    doy_int = doy.cast(int)

    hours_int = df["TIME"].floor().cast(int)
    minutes = (df["TIME"] - hours_int) * 60
    minutes_int = minutes.floor()
    seconds = (minutes - minutes_int) * 60
    seconds_int = seconds.floor()
    milliseconds_int = ((seconds - seconds_int) * 1e3).floor()

    df = df.with_columns(doy=doy_int)
    df = df.with_columns(
        time=pl.datetime(
            year,
            month=1,
            day=1,
            hour=hours_int,
            minute=minutes_int,
            second=seconds_int,
            microsecond=milliseconds_int * 1e3,
        )
        + pl.duration(
            days=pl.col("doy"),
        ),
    )

    d = df[["time"] + channel_names]
    d_xarr = (
        d.melt(id_vars=["time"], variable_name="wavelength", value_name="intensity")
        .to_pandas()
        .set_index(["time", "wavelength"])
        .to_xarray()
    )
    ds = xr.merge(
        (
            df[headers_without_channels + ["time"]]
            .to_pandas()
            .set_index("time")
            .to_xarray(),
            d_xarr,
        )
    )

    return ds
