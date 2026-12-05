import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RAW, PROC, CRS_M, KREMLIN, RES, to_m, SNAP
from common import PVZ_TYPES, ORDER, INTERVALS, DAYS
import numpy as np, pandas as pd, geopandas as gpd, h3, pyogrio, pyproj
from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union
from scipy.spatial import cKDTree
import statsmodels.formula.api as smf


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt


    PVZ_TYPES = {1: "t34", 34: "t34", 8: "t8", 14: "t14"}
    
    
    def week_hours(s):
        # часы работы в неделю из строки workTime
        if not isinstance(s, str) or not s:
            return np.nan
        if "руглосуточно" in s:
            return 168.0
    
        def dur(a, b):
            h1, m1 = map(int, a.split(":"))
            h2, m2 = map(int, b.split(":"))
            d = (h2 * 60 + m2 - h1 * 60 - m1) / 60
            return d + 24 if d <= 0 else d
    
        pairs = re.findall(r"(\d{1,2}:\d{2})\s*[-–]\s*(\d{1,2}:\d{2})", s)
        if not pairs:
            return np.nan
        if s.lower().startswith("ежедневно") or "с пн по вск" in s:
            return 7 * dur(*pairs[0])
        total = 0.0
        for chunk in s.split(","):
            p = re.findall(r"(\d{1,2}:\d{2})\s*[-–]\s*(\d{1,2}:\d{2})", chunk)
            if p:
                total += -dur(*p[0]) if "перерыв" in chunk else dur(*p[0])
        return total
    
    
    def load_snapshot(ver):
        data = json.load(open(RAW / "wb" / f"all-poo-fr-{ver}.json", encoding="utf8"))
        rows = []
        for block in data:
            if block["country"] != "ru":
                continue
            for it in block["items"]:
                lat, lon = it["coordinates"]
                if not (55.5 < lat < 56.0 and 37.2 < lon < 38.0):
                    continue
                rows.append({
                    "id": it["id"], "lat": lat, "lon": lon, "type_code": it.get("typePoint"),
                    "postamat": bool(it.get("isExternalPostamat")) or it.get("dtype") == 86,
                    "fitting": it.get("fittingRooms"), "work": it.get("workTime"), "address": it.get("address"),
                })
        df = pd.DataFrame(rows)
        df["h3"] = [h3.latlng_to_cell(a, b, RES) for a, b in zip(df.lat, df.lon)]
        return df
    
    
    snaps = {}
    for s, (v, d) in SNAP.items():
        df = load_snapshot(v)
        df["in_mkad"] = df["h3"].isin(HEXSET)
        df["is_pvz"] = df["type_code"].isin(PVZ_TYPES.keys()) & ~df["postamat"]
        df["ptype"] = df["type_code"].map(PVZ_TYPES)
        df["hours_week"] = df["work"].map(week_hours)
        snaps[s] = df
        print(f"{s} ({v}, {d}): точек в окне {len(df):5d}, внутри МКАД {df.in_mkad.sum():5d}, "
              f"из них ПВЗ {(df.in_mkad & df.is_pvz).sum():5d}")

    pd.concat([df.assign(snapshot=s) for s, df in pvz.items()]).reset_index().to_parquet(PROC / "wb_pvz_all_snapshots.parquet")
    for (a, b), (cc, o) in flows.items():
        cc.reset_index().to_parquet(PROC / f"closed_{a}_{b}.parquet")
        o.reset_index().to_parquet(PROC / f"opened_{a}_{b}.parquet")
    import json as _json
    _json.dump({"snapshots": SNAP, "days": DAYS}, open(PROC / "meta.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("Saved: points, flows, meta")


if __name__ == "__main__":
    main()