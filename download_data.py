import os
import imdlib as imd
import pandas as pd

from data import BASE_DIR, DATA_FILE

START_YEAR = 2010
END_YEAR = 2024
RAW_DIR = os.path.join(BASE_DIR, "imd_raw")

CITIES = {
    "Delhi": (28.6, 77.2),
    "Jaipur": (26.9, 75.8),
    "Lucknow": (26.8, 80.9),
    "Ahmedabad": (23.0, 72.6),
    "Nagpur": (21.1, 79.1),
    "Hyderabad": (17.4, 78.5),
}


def load_grid(var):
    data = imd.get_data(var, START_YEAR, END_YEAR, fn_format="yearwise", file_dir=RAW_DIR)
    ds = data.get_xarray()
    return ds[var].where(ds[var] < 99)


def main():
    tmax = load_grid("tmax")
    tmin = load_grid("tmin")

    frames = []
    for city, (lat, lon) in CITIES.items():
        df = pd.DataFrame({
            "max_temp": tmax.sel(lat=lat, lon=lon, method="nearest").to_series(),
            "min_temp": tmin.sel(lat=lat, lon=lon, method="nearest").to_series(),
        })
        df = df.interpolate(limit=3).dropna().round(2)
        df["city"] = city
        frames.append(df)
        print(f"{city}: {len(df)} days")

    df = pd.concat(frames).reset_index()
    df = df.rename(columns={df.columns[0]: "date"})
    df = df[["date", "city", "max_temp", "min_temp"]]
    df.to_csv(DATA_FILE, index=False)
    print(f"Saved {len(df)} rows to {DATA_FILE}")


if __name__ == "__main__":
    main()