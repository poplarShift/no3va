# NO3VA (Nitrate from ultra-violet absorbance)

The present is a quick implementation to estimate seawater nitrate concentrations from UV absorption spectra. It was written entirely manually pre-Claude, so has been less vetted than you may expect in the end of 2026.

E.g., to prepare SUNA csv data for loading:

E.g.:
```bash
	cat A*.CSV |grep '^SATSLF' > lightframes.csv
	cat A*.CSV |grep '^SATSDF' > darkframes.csv
```

To activate plotting of intermediary results (by default off):
```python
import no3va
no3va.PLOT = True
```

## Example

```python
import xarray as xr
from no3va import load_calfile, merge_data, calc_absorbance, fit_spectra
from no3va.read_suna_csv import load_data_csv

light = load_data_csv("lightframes.csv")
dark = load_data_csv("darkframes.csv")
cal = load_calfile("SNA1909B.CAL")
ds = merge_data(light, dark, cal)

# Constant values for illustration; use measured data if available, e.g.
# ds["temperature"] = ctd["temperature"].interp_like(ds["time"])
ds["temperature"] = -1.8 * xr.ones_like(ds["time"], dtype=float)
ds["salinity"] = 34.0 * xr.ones_like(ds["time"], dtype=float)

calc_absorbance(ds)  # modifies ds in-place
ds = ds.sel(wavelength=slice(217, 240))  # select wavelengths for the nitrate fit
fit_spectra(ds)  # modifies ds in-place
```


## Wavelength selection

`fit_spectra` fits all wavelengths present in the dataset; it does not select a fit window itself. The user must therefore subset the dataset, typically to 217-240 nm. Do this *after* `calc_absorbance`, which needs the 240-260 nm range to fit the baseline.
