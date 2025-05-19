# NO3VA (Nitrate from ultra-violet absorbance)

The present is a quick implementation to estimate seawater nitrate concentrations from UV absorption spectra. 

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

The user must manually add temperature and salinity data to the xarray dataset. E.g., for constant values:
```python
import xarray as xr
ds["temperature"] = -1.8 * xr.ones_like(ds['time'], dtype=float)
ds["salinity"] = 34.0 * xr.ones_like(ds['time'], dtype=float)
```