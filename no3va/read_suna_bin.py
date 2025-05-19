from collections import namedtuple

EncodedValue = namedtuple(
    "EncodedValue", "type length"
)  # helper tuple, corresponds to one value to decode to

channel_names = {f"channel{i:03d}": EncodedValue("H", 2) for i in range(1, 257)}

hdr_dark = "SATSDB"
hdr_light = "SATSLB"


def get_datastruct():
    values1 = {
        "header": EncodedValue("6s", 6),
        "sno": EncodedValue("4s", 4),
        "DATE": EncodedValue("i", 4),
        "TIME": EncodedValue("d", 8),
        "Nitrate concentration [μM]": EncodedValue("f", 4),
        "Nitrogen in nitrate [mg l-1]": EncodedValue("f", 4),
        "Absorbance at 254 nm": EncodedValue("f", 4),
        "Absorbance at 350 nm": EncodedValue("f", 4),
        "Bromide trace [mg l-1]": EncodedValue("f", 4),
        "Spectrum average": EncodedValue("H", 2),
        "Dark value used for fit": EncodedValue("H", 2),
        "Integration time factor": EncodedValue("B", 1),
    }

    values3 = {
        "Internal temperature [deg C]": EncodedValue("f", 4),
        "Spectrometer temperature [deg C]": EncodedValue("f", 4),
        "Lamp temperature [deg C]": EncodedValue("f", 4),
        "Cumulative lamp on-time [s]": EncodedValue("i", 4),
        "Relative Humidity [%]": EncodedValue("f", 4),
        "Main Voltage [V]": EncodedValue("f", 4),
        "Lamp Voltage [V]": EncodedValue("f", 4),
        "Internal Voltage [V]": EncodedValue("f", 4),
        "Main Current [mA]": EncodedValue("f", 4),
        "Fit Aux 1": EncodedValue("f", 4),
        "Fit Aux 2": EncodedValue("f", 4),
        "Fit Base 1": EncodedValue("f", 4),
        "Fit Base 2": EncodedValue("f", 4),
        "Fit RMSE": EncodedValue("f", 4),
        "CTD Time [seconds since 1970]": EncodedValue("I", 4),
        "CTD Salinity [PSU]": EncodedValue("f", 4),
        "CTD Temperature [deg C]": EncodedValue("f", 4),
        "CTD Pressure [dBar]": EncodedValue("f", 4),
        "checksum": EncodedValue("B", 1),
    }

    return dict(**values1, **channel_names, **values3)


def make_format_string(datastruct):
    """
    Convert `struct`, a list of `EncodedValue`s as above, into a format string that can be
    consumed by `struct` for byte unpacking
    """
    fmt = ">" + "".join([e.type for e in datastruct.values()])
    return fmt


def get_length(datastruct):
    return sum(e.length for e in datastruct.values())


def read_binary(fname) -> dict:
    import struct

    datastruct = get_datastruct()
    frame_fmt = make_format_string(datastruct)
    frame_len = get_length(datastruct)

    with open(fname, "rb") as f:
        raw_incl_hdr = f.readlines()
        raw_data = [line for line in raw_incl_hdr if not line.startswith(b"SATFHR")]
        raw = b"".join(raw_data)

    assert (raw.find(hdr_dark.encode()) >= 0) or (
        raw.find(hdr_light.encode()) >= 0
    ), f"No data frames!"

    if raw.find(hdr_light.encode()) == -1:
        print("WARNING: No light frames!")
    number_frames = raw.count(hdr_dark.encode()) + raw.count(hdr_light.encode())
    raw = raw[: number_frames * frame_len]  # make sure we only have complete frames

    raw_fmt = frame_fmt[0] + frame_fmt[1:] * number_frames

    conv = struct.unpack(raw_fmt, raw)
    data = {k: conv[i :: len(datastruct)] for i, k in enumerate(datastruct.keys())}

    # decode header byte string
    data["header"] = list(map(lambda x: x.decode(), data["header"]))
    data["sno"] = list(map(lambda x: x.decode(), data["sno"]))
    return data


def to_xarray(data):
    headers = get_datastruct().keys()
    headers_without_channels = [n for n in headers if n not in channel_names.keys()]

    import polars as pl
    import xarray as xr

    df = pl.DataFrame(data)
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

    d = df[["time"] + list(channel_names)]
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

    ds["time"].attrs.update(
        {
            "standard_name": "time",
        }
    )

    return ds


def split_light_dark(ds):
    ds_light = ds.isel(time=ds.header == hdr_light)
    ds_dark = ds.isel(time=ds.header == hdr_dark)
    return ds_light, ds_dark
