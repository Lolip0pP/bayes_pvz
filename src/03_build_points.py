"""Build points dataset + flows. Usage: python src/03_build_points.py"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RAW, PROC, CRS_M, KREMLIN, RES, to_m, SNAP, xy_m, week_hours
from common import PVZ_TYPES, ORDER, INTERVALS, DAYS
import numpy as np, pandas as pd, geopandas as gpd, h3, pyogrio, pyproj
from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union
from scipy.spatial import cKDTree
import statsmodels.formula.api as smf


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PBF = RAW / 'osm' / 'Moscow.osm.pbf'
    # Load hexes for point features
    hexes = gpd.read_file(PROC / 'hexes.gpkg')
    hexes = hexes.set_index('h3')
    # Load WB snapshots
    import json as _json
    from common import PVZ_TYPES as _PVZ
    def _load_snapshot(ver):
        data = _json.load(open(RAW / 'wb' / f'all-poo-fr-{ver}.json', encoding='utf8'))
        rows = []
        for block in data:
            if block['country'] != 'ru': continue
            for it in block['items']:
                lat, lon = it['coordinates']
                if not (55.5 < lat < 56.0 and 37.2 < lon < 38.0): continue
                rows.append({'id': it['id'], 'lat': lat, 'lon': lon, 'type_code': it.get('typePoint'),
                             'postamat': bool(it.get('isExternalPostamat')) or it.get('dtype') == 86,
                             'fitting': it.get('fittingRooms'), 'work': it.get('workTime'), 'address': it.get('address')})
        df = pd.DataFrame(rows)
        df['h3'] = [h3.latlng_to_cell(a, b, RES) for a, b in zip(df.lat, df.lon)]
        return df
    snaps = {}
    for s, (v, d) in SNAP.items():
        df = _load_snapshot(v)
        df['in_mkad'] = df['h3'].isin(set(hexes.index))
        df['is_pvz'] = df['type_code'].isin(PVZ_TYPES.keys()) & ~df['postamat']
        df['ptype'] = df['type_code'].map(PVZ_TYPES)
        df['hours_week'] = df['work'].map(week_hours)
        snaps[s] = df
        print(f"{s} ({v}, {d}): {df.in_mkad.sum()} in MKAD, {(df.in_mkad & df.is_pvz).sum()} PVZ")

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

    # состав по типам внутри МКАД
    pd.DataFrame({s: df[df.in_mkad].assign(t=lambda x: np.where(x.is_pvz, x.ptype, "не ПВЗ (постаматы и пр.)"))
                 .t.value_counts() for s, df in snaps.items()}).fillna(0).astype(int)

    pvz = {s: df[df.in_mkad & df.is_pvz].set_index("id") for s, df in snaps.items()}
    ORDER = list(SNAP)
    INTERVALS = [(ORDER[i], ORDER[i + 1]) for i in range(3)]
    DAYS = {f"{a}_{b}": (pd.Timestamp(SNAP[b][1]) - pd.Timestamp(SNAP[a][1])).days for a, b in INTERVALS}
    
    
    def xy_m(df):
        g = gpd.GeoSeries(gpd.points_from_xy(df.lon, df.lat), crs=4326).to_crs(CRS_M)
        return np.c_[g.x, g.y]
    
    
    flows = {}
    for a, b in INTERVALS:
        A, B = pvz[a], pvz[b]
        closed, opened = A.loc[~A.index.isin(B.index)].copy(), B.loc[~B.index.isin(A.index)].copy()
        # перерегистрация - новая точка ближе 50 м
        d_c, j = cKDTree(xy_m(opened)).query(xy_m(closed), k=1)
        closed["relabel"] = d_c <= 50
        replaced_new = set(opened.index[j[closed["relabel"].values]])
        opened["relabel"] = opened.index.isin(replaced_new)
        flows[(a, b)] = (closed, opened)
        print(f"{a}->{b} ({DAYS[f'{a}_{b}']} дн.): было {len(A)}, закрылось {len(closed)} "
              f"(из них перерегистраций {closed.relabel.sum()}), открылось {len(opened)} "
              f"(из них перерегистраций {opened.relabel.sum()}), стало {len(B)}")

    for s in ORDER:
        hexes[f"N_{s}"] = hexes["h3"].map(pvz[s]["h3"].value_counts()).fillna(0).astype(int)
    for a, b in INTERVALS:
        closed, opened = flows[(a, b)]
        key = f"{a}_{b}"
        hexes[f"exit_{key}"] = hexes["h3"].map(closed["h3"].value_counts()).fillna(0).astype(int)
        hexes[f"entry_{key}"] = hexes["h3"].map(opened["h3"].value_counts()).fillna(0).astype(int)
        hexes[f"exitc_{key}"] = hexes["h3"].map(closed.loc[~closed.relabel, "h3"].value_counts()).fillna(0).astype(int)
        hexes[f"entryc_{key}"] = hexes["h3"].map(opened.loc[~opened.relabel, "h3"].value_counts()).fillna(0).astype(int)
        # переезды (тот же id, другой гексагон)
        common = pvz[a].index.intersection(pvz[b].index)
        mv = common[pvz[a].loc[common, "h3"].values != pvz[b].loc[common, "h3"].values]
        move_out = hexes["h3"].map(pvz[a].loc[mv, "h3"].value_counts()).fillna(0)
        move_in = hexes["h3"].map(pvz[b].loc[mv, "h3"].value_counts()).fillna(0)
        print(f"{key}: точек сменили гексагон {len(mv)}")
        # проверка баланса
        assert (hexes[f"N_{b}"] == hexes[f"N_{a}"] + hexes[f"entry_{key}"] - hexes[f"exit_{key}"] + move_in - move_out).all()
    
    # ПВЗ на 1000 жителей
    hexes["pvz_per_1000"] = np.where(hexes["pop"] > 0, hexes["N_S2"] / hexes["pop"] * 1000, np.nan)
    summary = pd.DataFrame({
        "ПВЗ на начало": [hexes[f"N_{a}"].sum() for a, b in INTERVALS],
        "открытия": [hexes[f"entry_{a}_{b}"].sum() for a, b in INTERVALS],
        "закрытия": [hexes[f"exit_{a}_{b}"].sum() for a, b in INTERVALS],
        "открытия без перерег.": [hexes[f"entryc_{a}_{b}"].sum() for a, b in INTERVALS],
        "закрытия без перерег.": [hexes[f"exitc_{a}_{b}"].sum() for a, b in INTERVALS],
        "дней": [DAYS[f"{a}_{b}"] for a, b in INTERVALS],
    }, index=[f"{a}->{b}" for a, b in INTERVALS])
    summary["закрытия, % в год"] = (summary["закрытия без перерег."] / summary["ПВЗ на начало"] * 365 / summary["дней"] * 100).round(1)
    summary["открытия, % в год"] = (summary["открытия без перерег."] / summary["ПВЗ на начало"] * 365 / summary["дней"] * 100).round(1)
    summary

    hex_pop = hexes.set_index("h3")["pop"]
    hx_tree = cKDTree(hx_xy)
    comp_xy = np.c_[comp.to_crs(CRS_M).geometry.x, comp.to_crs(CRS_M).geometry.y]
    comp_tree = cKDTree(comp_xy)
    hex_cols = ["h3", "pop_dens", "res_share", "fl_office", "fl_business", "n_office_poi", "price_m2", "new_share",
                "dist_center", "district"]
    
    
    def point_table(a, b):
        A = pvz[a].copy()
        closed, _ = flows[(a, b)]
        A["closed"] = A.index.isin(closed.index).astype(int)
        A["closed_clean"] = A.index.isin(closed.index[~closed.relabel]).astype(int)
        A["relabel"] = A.index.isin(closed.index[closed.relabel]).astype(int)
        # в каком снимке точка появилась впервые
        first = pd.Series(a, index=A.index)
        for s in reversed(ORDER[:ORDER.index(a)]):
            first[A.index.isin(pvz[s].index)] = s
        A["first_seen"] = first
        A["new_point"] = (first == a).astype(int)
        xy = xy_m(A)
        tree = cKDTree(xy)
        for r in [300, 500, 1000]:
            A[f"wb_{r}"] = np.array([len(x) - 1 for x in tree.query_ball_point(xy, r)])
            A[f"comp_{r}"] = np.array([len(x) for x in comp_tree.query_ball_point(xy, r)])
        A["dist_nn_wb"] = tree.query(xy, k=2)[0][:, 1]
        # население в радиусе 1 км
        A["pop_1km"] = [hexes["pop"].values[ix].sum() for ix in hx_tree.query_ball_point(xy, 1000)]
        A["dist_metro"] = cKDTree(st_xy[st.metro.values]).query(xy)[0] / 1000
        A["dist_station"] = cKDTree(st_xy).query(xy)[0] / 1000
        A["dist_mall"] = cKDTree(mall_xy).query(xy)[0] / 1000
        A = A.reset_index().merge(hexes[hex_cols], on="h3", how="left")
        A["x"], A["y"] = xy[:, 0], xy[:, 1]
        return A
    
    
    points = {f"{a}_{b}": point_table(a, b) for a, b in INTERVALS}
    P = points["S2_S3"]
    print(f"Точек в S2: {len(P)}, закрылись к S3: {P.closed.sum()} ({P.closed.mean():.1%}), "
          f"без перерегистраций: {P.closed_clean.sum()} ({P.closed_clean.mean():.1%})")
    P.groupby("ptype")[["closed", "closed_clean", "fitting", "hours_week", "wb_500"]].mean().round(3).assign(n=P.ptype.value_counts())

    pd.concat([df.assign(snapshot=s) for s, df in pvz.items()]).reset_index().to_parquet(PROC / "wb_pvz_all_snapshots.parquet")
    for (a, b), (cc, o) in flows.items():
        cc.reset_index().to_parquet(PROC / f"closed_{a}_{b}.parquet")
        o.reset_index().to_parquet(PROC / f"opened_{a}_{b}.parquet")
    import json as _json
    _json.dump({"snapshots": SNAP, "days": DAYS}, open(PROC / "meta.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("Saved: points, flows, meta")


if __name__ == "__main__":
    main()