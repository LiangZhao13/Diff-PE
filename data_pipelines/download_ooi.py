"""Download OOI Oregon Shelf (80m) & Slope Base (2900m) CTDs, ETOPO2022 bathymetry, AIS, and targeted ship-transit hydrophone windows."""

from __future__ import annotations

import math
import re
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests

# Verified OOI RCA / Endurance stations
OOI_STATIONS = {
    "shelf": {
        "name": "CE02SHBP_LJ01D_HYDBBA106",
        "lat": 44.6371,
        "lon": -124.3060,
        "depth_m": 80.0,
        "raw_url_base": "https://rawdata.oceanobservatories.org/files/CE02SHBP/LJ01D/HYDBBA106",
        "file_prefix": "OO-HYEA2--YDH",
        "ctd_ds": "ooi-ce02shsp-sp001-08-ctdpfj000",
    },
    "slope": {
        "name": "RS01SLBS_LJ01A_HYDBBA102",
        "lat": 44.509791,
        "lon": -125.405258,
        "depth_m": 2908.0,
        "raw_url_base": "https://rawdata.oceanobservatories.org/files/RS01SLBS/LJ01A/HYDBBA102",
        "file_prefix": "OO-HYVM1--YDH",
        "ctd_shallow_ds": "ooi-rs01sbps-sf01a-2a-ctdpfa102",
        "ctd_deep_ds": "ooi-rs01sbpd-dp01a-01-ctdpfl104",
    },
}

ERDDAP_BASE = "https://erddap.dataexplorer.oceanobservatories.org/erddap/tabledap"
AIS_BASE_2023 = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023"


def mackenzie_sound_speed(T: np.ndarray, S: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Mackenzie (1981) 9-term sound speed equation [m/s] from T [degC], S [PSU], depth D [m]."""
    return (
        1448.96
        + 4.591 * T
        - 5.304e-2 * (T ** 2)
        + 2.374e-4 * (T ** 3)
        + 1.340 * (S - 35.0)
        + 1.630e-2 * D
        + 1.675e-7 * (D ** 2)
        - 1.025e-2 * T * (S - 35.0)
        - 7.139e-13 * T * (D ** 3)
    )


def haversine_m(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    R = 6371000.0
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _requests_get_retry(url: str, stream: bool = False, timeout: int = 60, retries: int = 3) -> requests.Response:
    for attempt in range(retries):
        try:
            r = requests.get(url, stream=stream, timeout=timeout)
            return r
        except (requests.exceptions.RequestException, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def download_ctds(raw_dir: Path, t_start: str = "2023-09-01T00:00:00Z", t_end: str = "2023-10-25T23:59:59Z") -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    vars_q = (
        "time,z,sea_water_temperature_profiler_depth_enabled,"
        "sea_water_practical_salinity_profiler_depth_enabled,"
        "sea_water_pressure_profiler_depth_enabled"
    )
    targets = [
        ("ctd_shelf_sep_oct2023.csv", OOI_STATIONS["shelf"]["ctd_ds"], t_start, t_end),
        ("ctd_slope_shallow_sep2023.csv", OOI_STATIONS["slope"]["ctd_shallow_ds"], "2023-09-01T00:00:00Z", "2023-09-25T23:59:59Z"),
        ("ctd_slope_deep_sep2023.csv", OOI_STATIONS["slope"]["ctd_deep_ds"], "2023-09-01T00:00:00Z", "2023-09-25T23:59:59Z"),
    ]
    for fname, ds, ts, te in targets:
        out = raw_dir / fname
        if out.exists() and out.stat().st_size > 1000:
            print(f"  [skip] {fname} ({out.stat().st_size/1e6:.2f} MB)")
            continue
        url = f"{ERDDAP_BASE}/{ds}.csv?{vars_q}&time%3E={ts}&time%3C={te}"
        print(f"  [down] {fname} from ERDDAP...", flush=True)
        with _requests_get_retry(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            tmp = out.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        f.write(chunk)
            tmp.replace(out)
        print(f"  [done] {fname} ({out.stat().st_size/1e6:.2f} MB)")


def download_and_filter_ais(
    raw_dir: Path,
    dates: List[str],
    lat_bounds: Tuple[float, float] = (44.1, 45.1),
    lon_bounds: Tuple[float, float] = (-125.9, -124.0),
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    filtered_csv = raw_dir / f"ais_oregon_{'_'.join(d.replace('-', '') for d in dates)}.csv"
    if filtered_csv.exists() and filtered_csv.stat().st_size > 1000:
        print(f"  [skip] {filtered_csv.name}")
        return filtered_csv

    dfs = []
    for d_str in dates:
        zip_name = f"AIS_{d_str.replace('-', '_')}.zip"
        zip_path = raw_dir / zip_name
        if not zip_path.exists():
            url = f"{AIS_BASE_2023}/{zip_name}"
            print(f"  [down] {url}...", flush=True)
            tmp = zip_path.with_suffix(".part")
            with _requests_get_retry(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(chunk_size=2 * 1024 * 1024):
                        if ch:
                            f.write(ch)
            tmp.replace(zip_path)
            print(f"  [done] {zip_name} ({zip_path.stat().st_size/1e6:.1f} MB)")

        print(f"  [filter] {zip_name} to Oregon margin...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_members = [m for m in zf.namelist() if m.endswith(".csv")]
            with zf.open(csv_members[0]) as fh:
                for chunk in pd.read_csv(
                    fh,
                    chunksize=250_000,
                    usecols=["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "VesselName", "VesselType", "Length", "Draft"],
                    low_memory=False,
                ):
                    sub = chunk[
                        (chunk["LAT"] >= lat_bounds[0])
                        & (chunk["LAT"] <= lat_bounds[1])
                        & (chunk["LON"] >= lon_bounds[0])
                        & (chunk["LON"] <= lon_bounds[1])
                    ]
                    if len(sub) > 0:
                        dfs.append(sub)

    out_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    out_df.to_csv(filtered_csv, index=False)
    print(f"  [saved] {filtered_csv.name}: {len(out_df)} AIS rows in Oregon ROI")
    return filtered_csv


def _list_ooi_day_files(station_key: str, ymd: str, cache_dir_listing: Dict[str, Set[str]]) -> Set[str]:
    key = f"{station_key}:{ymd}"
    if key in cache_dir_listing:
        return cache_dir_listing[key]
    url = f"{OOI_STATIONS[station_key]['raw_url_base']}/{ymd}/"
    r = _requests_get_retry(url, timeout=30)
    if r.status_code != 200:
        cache_dir_listing[key] = set()
        return set()
    files = set(re.findall(r'href="(?:\./)?([^"]+\.mseed)"', r.text))
    cache_dir_listing[key] = files
    return files


def find_isolated_ship_transits(
    ais_csv: Path,
    station_key: str,
    cpa_min_m: float = 200.0,
    cpa_max_m: float = 10000.0,
    isolation_radius_m: float = 10000.0,
    min_sog: float = 5.5,
    max_transits: int = 12,
    dir_cache: Optional[Dict[str, Set[str]]] = None,
) -> pd.DataFrame:
    """Find isolated ship transits near an OOI hydrophone that ALSO have verified mseed coverage."""
    if dir_cache is None:
        dir_cache = {}
    st = OOI_STATIONS[station_key]
    df = pd.read_csv(ais_csv)
    df["dt"] = pd.to_datetime(df["BaseDateTime"], utc=True)
    df["range_m"] = haversine_m(st["lat"], st["lon"], df["LAT"].values, df["LON"].values)

    cand = df[(df["range_m"] <= cpa_max_m) & (df["SOG"] >= min_sog)].copy()
    if cand.empty:
        return pd.DataFrame()

    cand = cand.sort_values(["MMSI", "dt"])
    cand["gap_s"] = cand.groupby("MMSI")["dt"].diff().dt.total_seconds().fillna(0.0)
    cand["pass_id"] = (cand["gap_s"] > 2700.0).groupby(cand["MMSI"]).cumsum()

    records = []
    for (mmsi, pid), grp in cand.groupby(["MMSI", "pass_id"]):
        if len(grp) < 4:
            continue
        idx_cpa = grp["range_m"].idxmin()
        row_cpa = grp.loc[idx_cpa]
        cpa_m = float(row_cpa["range_m"])
        if cpa_m < cpa_min_m:
            continue
        t_cpa = row_cpa["dt"]
        dur_min = (grp["dt"].max() - grp["dt"].min()).total_seconds() / 60.0
        if dur_min < 8.0:
            continue

        win = df[
            (df["dt"] >= t_cpa - pd.Timedelta(minutes=12))
            & (df["dt"] <= t_cpa + pd.Timedelta(minutes=12))
            & (df["MMSI"] != mmsi)
            & (df["SOG"] >= 3.0)
        ]
        n_interferers = int(win[win["range_m"] < isolation_radius_m]["MMSI"].nunique())
        t_start = t_cpa - pd.Timedelta(minutes=18)
        t_end = t_cpa + pd.Timedelta(minutes=18)

        # Verify that mseed files actually exist for this CPA window!
        cur = t_start.floor("5min")
        n_avail = 0
        n_req = 0
        while cur <= t_end:
            n_req += 1
            ymd = cur.strftime("%Y/%m/%d")
            fname = f"{st['file_prefix']}-{cur.strftime('%Y-%m-%dT%H:%M:%S.000000Z')}.mseed"
            if fname in _list_ooi_day_files(station_key, ymd, dir_cache):
                n_avail += 1
            cur += pd.Timedelta(minutes=5)
        if n_avail < max(4, n_req - 2):
            continue

        vtype = row_cpa["VesselType"] if pd.notna(row_cpa["VesselType"]) else -1
        length_m = float(row_cpa["Length"]) if pd.notna(row_cpa["Length"]) else 20.0
        records.append(
            {
                "station": station_key,
                "mmsi": int(mmsi),
                "pass_id": int(pid),
                "vessel_name": str(row_cpa.get("VesselName", "")),
                "vessel_type": int(vtype) if vtype == vtype else -1,
                "length_m": length_m,
                "draft_m": float(row_cpa["Draft"]) if pd.notna(row_cpa["Draft"]) else np.nan,
                "sog_kn": float(grp["SOG"].median()),
                "t_cpa": t_cpa.isoformat(),
                "t_start": t_start.isoformat(),
                "t_end": t_end.isoformat(),
                "cpa_m": cpa_m,
                "r_max_m": float(grp["range_m"].max()),
                "n_ais_pts": len(grp),
                "n_interferers": n_interferers,
                "n_mseed_avail": n_avail,
            }
        )

    res = pd.DataFrame(records)
    if res.empty:
        return res
    res["is_large"] = (res["length_m"] >= 35.0).astype(int)
    res = res.sort_values(
        ["n_interferers", "is_large", "length_m", "cpa_m"],
        ascending=[True, False, False, True],
    )
    return res.head(max_transits).reset_index(drop=True)


def download_station_mseed_window(
    raw_dir: Path,
    station_key: str,
    t_start_iso: str,
    t_end_iso: str,
    dir_cache: Dict[str, Set[str]],
) -> List[Path]:
    st = OOI_STATIONS[station_key]
    ts = pd.to_datetime(t_start_iso, utc=True)
    te = pd.to_datetime(t_end_iso, utc=True)
    cur = ts.floor("5min")
    out_files = []
    mseed_dir = raw_dir / f"mseed_{station_key}"
    mseed_dir.mkdir(parents=True, exist_ok=True)
    base = st["raw_url_base"]

    while cur <= te:
        ymd = cur.strftime("%Y/%m/%d")
        fname = f"{st['file_prefix']}-{cur.strftime('%Y-%m-%dT%H:%M:%S.000000Z')}.mseed"
        if fname not in _list_ooi_day_files(station_key, ymd, dir_cache):
            cur += pd.Timedelta(minutes=5)
            continue
        dest = mseed_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"{base}/{ymd}/{fname}"
            r = _requests_get_retry(url, stream=True, timeout=60, retries=3)
            if r.status_code == 200:
                tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(chunk_size=1024 * 512):
                        if ch:
                            f.write(ch)
                tmp.replace(dest)
                print(f"    [{station_key}] {fname} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
            else:
                print(f"    [warn] {url} returned {r.status_code}", flush=True)
        if dest.exists() and dest.stat().st_size > 0:
            out_files.append(dest)
        cur += pd.Timedelta(minutes=5)
    return out_files


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw" / "ooi"

    # 1. Bathymetry
    bathy_csv = raw_dir / "etopo2022_oregon.csv"
    if not bathy_csv.exists():
        bathy_url = (
            "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.csv"
            "?z[(44.1):(45.1)][(-125.9):(-124.0)]"
        )
        r = _requests_get_retry(bathy_url, timeout=60)
        r.raise_for_status()
        bathy_csv.write_bytes(r.content)

    # 2. CTDs
    download_ctds(raw_dir)

    # 3. AIS for 2023-09-14..16
    dates = ["2023-09-14", "2023-09-15", "2023-09-16"]
    ais_csv = download_and_filter_ais(raw_dir, dates)

    # 4. Find isolated ships with confirmed mseed coverage
    dir_cache: Dict[str, Set[str]] = {}
    shelf_ships = find_isolated_ship_transits(
        ais_csv, "shelf", cpa_min_m=200.0, cpa_max_m=9500.0, isolation_radius_m=9000.0,
        min_sog=5.5, max_transits=12, dir_cache=dir_cache,
    )
    slope_ships = find_isolated_ship_transits(
        ais_csv, "slope", cpa_min_m=500.0, cpa_max_m=15000.0, isolation_radius_m=12000.0,
        min_sog=7.5, max_transits=8, dir_cache=dir_cache,
    )

    shelf_ships.to_csv(raw_dir / "selected_ships_shelf.csv", index=False)
    slope_ships.to_csv(raw_dir / "selected_ships_slope.csv", index=False)

    print("\n=== SELECTED OREGON SHELF (80m) TRANSITS ===")
    print(shelf_ships[["mmsi", "vessel_name", "length_m", "sog_kn", "cpa_m", "n_interferers", "n_mseed_avail", "t_cpa"]])
    print("\n=== SELECTED OREGON SLOPE (2900m) TRANSITS ===")
    print(slope_ships[["mmsi", "vessel_name", "length_m", "sog_kn", "cpa_m", "n_interferers", "n_mseed_avail", "t_cpa"]])

    print("\n=== DOWNLOADING SHELF MSEED WINDOWS (top 9 ships) ===")
    for _, row in shelf_ships.head(9).iterrows():
        download_station_mseed_window(raw_dir, "shelf", row["t_start"], row["t_end"], dir_cache)

    print("\n=== DOWNLOADING SLOPE MSEED WINDOWS (all 7 ships) ===")
    for _, row in slope_ships.iterrows():
        download_station_mseed_window(raw_dir, "slope", row["t_start"], row["t_end"], dir_cache)
