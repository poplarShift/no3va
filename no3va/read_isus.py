#!/bin/env python

from io import StringIO
import polars as pl
import xarray as xr
import numpy as np
import holoviews as hv

PLOT = False  #
channel_names = [f"CHANNEL{i:03d}" for i in range(1, 257)]

headers = (
    [
        "INSTRUMENT",
        "DATE",
        "TIME",
        "NTR_CONC",
        "AUX1",
        "AUX2",
        "AUX3",
        "RMSE",
        "T_INT",
        "T_SPEC",
        "T_LAMP",
        "LAMP_TIME",
        "HUMIDITY",
        "VOLT_12",
        "VOLT_5",
        "VOLT_MAIN",
        "REF_AVG",
        "REF_STD",
        "SW_DARK",
        "SPEC_AVG",
    ]
    + channel_names
    + [
        "CHECKSUM",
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
