"""Build hexagon panel (static covariates). Usage: python src/02_build_hexes.py"""

import sys, re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, RAW, PROC, CRS_M, KREMLIN, RES, to_m, SNAP, xy_m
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

    PBF = RAW / "osm" / "Moscow.osm.pbf"
    kontur_gpkg = RAW / "kontur" / "kontur_population_RU_20231101.gpkg"
    realty_msk = RAW / "district" / "realty_2021_moscow.parquet"

    roads = pyogrio.read_dataframe(
        PBF, layer="lines", where="highway IN ('trunk','motorway')", on_invalid="ignore"
    )
    mkad_lines = roads[roads["name"].fillna("").str.contains("МКАД", regex=False)]
    mkad_poly = max(
        polygonize(unary_union(mkad_lines.geometry.values)), key=lambda p: p.area
    )
    mkad = gpd.GeoDataFrame({"name": ["внутри МКАД"]}, geometry=[mkad_poly], crs=4326)
    print(f"Площадь внутри МКАД: {to_m(mkad).area.iloc[0] / 1e6:.1f} км²")

    # гексагоны, центр которых внутри МКАД
    cells = sorted(h3.geo_to_cells(mkad_poly.__geo_interface__, RES))
    hexes = gpd.GeoDataFrame(
        {"h3": cells},
        geometry=[
            Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells
        ],
        crs=4326,
    )
    cent = np.array([h3.cell_to_latlng(c) for c in cells])
    hexes["lat"], hexes["lon"] = cent[:, 0], cent[:, 1]
    hexes["area_km2"] = to_m(hexes).area / 1e6
    print(f"Гексагонов: {len(hexes)}, средняя площадь {hexes.area_km2.mean():.3f} км²")
    HEXSET = set(cells)

    import pyproj

    tr = pyproj.Transformer.from_crs(4326, 3857, always_xy=True)
    x0, y0 = tr.transform(37.3, 55.55)
    x1, y1 = tr.transform(37.9, 55.95)
    kontur = pyogrio.read_dataframe(
        kontur_gpkg, bbox=(x0, y0, x1, y1), read_geometry=False
    )
    hexes = hexes.merge(kontur[["h3", "population"]], on="h3", how="left")
    hexes["pop"] = hexes["population"].fillna(0)
    hexes = hexes.drop(columns="population")
    hexes["pop_dens"] = hexes["pop"] / hexes["area_km2"]
    print(
        f"Население внутри МКАД (сетка): {hexes['pop'].sum() / 1e6:.2f} млн; гексагонов без населения: {(hexes['pop'] == 0).sum()}"
    )
    hexes[["pop", "pop_dens"]].describe().round(0).T

    mp = pyogrio.read_dataframe(PBF, layer="multipolygons", on_invalid="ignore")
    mp = mp[mp.geometry.notna()].copy()
    pts = pyogrio.read_dataframe(PBF, layer="points")
    print(f"OSM: полигонов {len(mp)}, точек {len(pts)}")

    def tag(series, key):
        # значение тега из other_tags
        return series.fillna("").str.extract(r'"' + re.escape(key) + r'"=>"([^"]*)"')[0]

    mp_in = mp[mp.intersects(mkad_poly)].copy()
    pts_in = pts[pts.within(mkad_poly)].copy()

    B_CLASS = {
        "res": [
            "apartments",
            "residential",
            "house",
            "detached",
            "dormitory",
            "terrace",
            "semidetached_house",
            "bungalow",
        ],
        "office": ["office"],
        "commercial": ["commercial", "retail", "supermarket", "mall", "hotel"],
        "industrial": ["industrial", "warehouse", "manufacture"],
        "social": [
            "school",
            "kindergarten",
            "university",
            "college",
            "hospital",
            "public",
            "civic",
            "government",
            "clinic",
        ],
    }
    SKIP = [
        "garages",
        "garage",
        "service",
        "roof",
        "construction",
        "shed",
        "kiosk",
        "parking",
        "guardhouse",
        "hut",
        "greenhouse",
        "transformer_tower",
        "carport",
        "ruins",
    ]
    cls_map = {v: k for k, vs in B_CLASS.items() for v in vs}

    bld = mp_in[mp_in["building"].notna() & ~mp_in["building"].isin(SKIP)][
        ["building", "other_tags", "geometry"]
    ].copy()
    bld["cls"] = bld["building"].map(cls_map)

    landuse = mp_in[
        mp_in["landuse"].isin(["residential", "commercial", "retail", "industrial"])
    ][["landuse", "geometry"]]
    lu_cls = {
        "residential": "res",
        "commercial": "commercial",
        "retail": "commercial",
        "industrial": "industrial",
    }
    unk = bld["cls"].isna()
    cen = bld.loc[unk, ["geometry"]].copy()
    cen["geometry"] = cen.representative_point()
    j = gpd.sjoin(cen, landuse, predicate="within", how="left")
    j = j[~j.index.duplicated()]
    bld.loc[unk, "cls"] = j["landuse"].map(lu_cls)
    flats = tag(bld["other_tags"], "building:flats").notna()
    bld.loc[bld["cls"].isna() & flats, "cls"] = "res"
    bld["cls"] = bld["cls"].fillna("other")

    bld_m = to_m(bld)
    bld["footprint"] = bld_m.area
    bld["levels"] = pd.to_numeric(
        tag(bld["other_tags"], "building:levels"), errors="coerce"
    ).where(lambda x: x.between(1, 95))
    rp = bld.representative_point()
    bld["h3"] = [h3.latlng_to_cell(p.y, p.x, RES) for p in rp]
    bld = bld[bld["h3"].isin(HEXSET)]

    med_hex = bld.groupby(["h3", "cls"])["levels"].agg(["median", "count"])
    med_hex = med_hex[med_hex["count"] >= 3]["median"]
    med_city = bld.groupby("cls")["levels"].median()
    idx = pd.MultiIndex.from_arrays([bld["h3"], bld["cls"]])
    bld["levels_f"] = (
        bld["levels"]
        .fillna(pd.Series(med_hex.reindex(idx).values, index=bld.index))
        .fillna(bld["cls"].map(med_city))
    )
    bld["floor"] = bld["footprint"] * bld["levels_f"]

    print("Доля зданий с этажностью:", round(bld["levels"].notna().mean(), 3))
    (
        bld.groupby("cls")
        .agg(
            зданий=("floor", "size"),
            этажность_медиана=("levels_f", "median"),
            площадь_этажей_млн_м2=("floor", lambda x: x.sum() / 1e6),
        )
        .round(2)
    )

    floor = bld.pivot_table(
        index="h3", columns="cls", values="floor", aggfunc="sum", fill_value=0
    )
    floor.columns = [f"fl_{c}" for c in floor.columns]
    hexes = hexes.merge(floor, left_on="h3", right_index=True, how="left")
    fl_cols = [c for c in hexes.columns if c.startswith("fl_")]
    hexes[fl_cols] = hexes[fl_cols].fillna(0)
    hexes["fl_total"] = hexes[fl_cols].sum(axis=1)
    hexes["fl_business"] = hexes["fl_office"] + hexes["fl_commercial"]
    # доля жилья в площади зданий
    known = (
        hexes["fl_res"]
        + hexes["fl_office"]
        + hexes["fl_commercial"]
        + hexes["fl_industrial"]
        + hexes["fl_social"]
    )
    hexes["res_share"] = (hexes["fl_res"] / known).where(known > 0, 0)

    def to_hex_counts(lat, lon, name):
        h = pd.Series([h3.latlng_to_cell(a, b, RES) for a, b in zip(lat, lon)])
        return h[h.isin(HEXSET)].value_counts().rename(name)

    # офисы
    off_pts = pts_in[
        pts_in["other_tags"].fillna("").str.contains('"office"=>', regex=False)
    ]
    off_poly = mp_in[mp_in["office"].notna()].representative_point()
    off_lat = np.r_[off_pts.geometry.y, off_poly.y]
    off_lon = np.r_[off_pts.geometry.x, off_poly.x]

    # станции метро, МЦК, МЦД
    rw = tag(pts["other_tags"], "railway")
    st = pts[rw.isin(["station", "halt"])].copy()
    st["metro"] = tag(st["other_tags"], "station").eq("subway")
    st = st[st.within(mkad_poly.buffer(0.02))]

    # ТЦ от 5000 м2
    malls_p = mp_in[mp_in["shop"].eq("mall")]
    malls_p = malls_p[to_m(malls_p).area >= 5000].representative_point()
    mall_pts = pts_in[tag(pts_in["other_tags"], "shop").eq("mall")].geometry
    malls = gpd.GeoSeries(pd.concat([malls_p, mall_pts]), crs=4326)

    # конкуренты Ozon и Яндекс Маркет
    def competitors(df, other_col="other_tags"):
        br = tag(df[other_col], "brand").fillna("") + " " + df["name"].fillna("")
        amen = tag(df[other_col], "amenity").fillna("")
        shop = tag(df[other_col], "shop").fillna("")
        if "amenity" in df.columns:
            amen = amen.where(amen != "", df["amenity"].fillna(""))
            shop = shop.where(shop != "", df["shop"].fillna(""))
        pickup = shop.eq("outpost") | amen.eq("product_pickup")
        ozon = br.str.contains("Ozon|Озон", case=False) & ~br.str.contains(
            "банк|box", case=False
        )
        ym = br.str.contains("Яндекс.Маркет|Яндекс Маркет|Yandex Market", case=False)
        return df[pickup & (ozon | ym)].assign(
            brand_g=np.where(ozon[pickup & (ozon | ym)], "ozon", "ym")
        )

    comp = pd.concat(
        [
            competitors(pts_in).assign(geometry=lambda d: d.geometry),
            competitors(mp_in).assign(geometry=lambda d: d.representative_point()),
        ]
    )
    comp = gpd.GeoDataFrame(comp[["brand_g", "geometry"]], crs=4326)
    # WB в OSM, чтобы проверить полноту OSM
    wb_osm = pts_in[
        (
            tag(pts_in["other_tags"], "brand").fillna("") + pts_in["name"].fillna("")
        ).str.contains("Wildberries|Вайлдберриз", case=False)
    ]

    print(
        f"Офисов (POI): {len(off_lat)}, станций: {len(st)} (из них метро {st.metro.sum()}), ТЦ: {len(malls)}"
    )
    print(f"ПВЗ конкурентов в OSM: {comp.brand_g.value_counts().to_dict()}")
    print(f"WB в OSM: {len(wb_osm)} (проверка полноты — в 03_build_points.py)")

    hexes = (
        hexes.merge(
            to_hex_counts(off_lat, off_lon, "n_office_poi"),
            left_on="h3",
            right_index=True,
            how="left",
        )
        .merge(
            to_hex_counts(malls.y, malls.x, "n_malls"),
            left_on="h3",
            right_index=True,
            how="left",
        )
        .merge(
            to_hex_counts(comp.geometry.y, comp.geometry.x, "n_comp"),
            left_on="h3",
            right_index=True,
            how="left",
        )
        .merge(
            to_hex_counts(
                comp[comp.brand_g == "ozon"].geometry.y,
                comp[comp.brand_g == "ozon"].geometry.x,
                "n_ozon",
            ),
            left_on="h3",
            right_index=True,
            how="left",
        )
    )
    for c in ["n_office_poi", "n_malls", "n_comp", "n_ozon"]:
        hexes[c] = hexes[c].fillna(0).astype(int)

    # расстояния в км
    hx_xy = xy_m(hexes)
    st_xy = np.c_[to_m(st).geometry.x, to_m(st).geometry.y]
    mall_xy = np.c_[malls.to_crs(CRS_M).x, malls.to_crs(CRS_M).y]
    kr = gpd.GeoSeries(gpd.points_from_xy([KREMLIN[1]], [KREMLIN[0]]), crs=4326).to_crs(
        CRS_M
    )
    hexes["dist_center"] = np.hypot(hx_xy[:, 0] - kr.x[0], hx_xy[:, 1] - kr.y[0]) / 1000
    hexes["dist_station"] = cKDTree(st_xy).query(hx_xy)[0] / 1000
    hexes["dist_metro"] = cKDTree(st_xy[st.metro.values]).query(hx_xy)[0] / 1000
    hexes["n_station_1km"] = [
        len(x) for x in cKDTree(st_xy).query_ball_point(hx_xy, 1000)
    ]
    hexes["dist_mall"] = cKDTree(mall_xy).query(hx_xy)[0] / 1000

    re_ = pd.read_parquet(realty_msk)
    re_ = re_[re_.area.between(12, 300) & (re_.price > 0)].copy()
    re_["ppm"] = re_.price / re_.area
    re_ = re_[re_.ppm.between(50_000, 3_000_000)]
    re_["h3"] = [h3.latlng_to_cell(a, b, RES) for a, b in zip(re_.geo_lat, re_.geo_lon)]
    re_ = re_[re_.h3.isin(HEXSET)].copy()
    re_["lppm"] = np.log(re_.ppm)
    re_["ym"] = re_.date.str[:7]
    re_["floor_rel"] = (re_.level / re_.levels).clip(0, 1)
    re_["new"] = (re_.object_type == 11).astype(int)
    hed = smf.ols(
        "lppm ~ C(ym) + new + C(building_type) + np.log(area) + C(rooms.clip(-1, 5)) + floor_rel + I(level == 1)",
        data=re_,
    ).fit()
    re_["resid"] = hed.resid
    print(
        f"Объявлений внутри МКАД: {len(re_)}, R² гедонической регрессии без места: {hed.rsquared:.3f}"
    )

    g = re_.groupby("h3").agg(
        n_listings=("resid", "size"),
        price_idx=("resid", "median"),
        new_share=("new", "mean"),
    )
    hexes = hexes.merge(g, left_on="h3", right_index=True, how="left")
    hexes["n_listings"] = hexes["n_listings"].fillna(0)
    ok = hexes["n_listings"] >= 15
    tree = cKDTree(hx_xy[ok.values])
    _, nn = tree.query(hx_xy, k=6)
    for c in ["price_idx", "new_share"]:
        vals = hexes.loc[ok, c].values
        hexes[c + "_raw"] = hexes[c]
        hexes[c] = np.where(ok, hexes[c], vals[nn].mean(axis=1))
    # цена м2 в рублях
    base = np.exp(np.median(re_.lppm))
    hexes["price_m2"] = base * np.exp(hexes["price_idx"])
    print(f"Гексагонов с >= 15 объявлениями: {ok.sum()} из {len(hexes)}")
    hexes[["price_m2", "new_share", "n_listings"]].describe().round(2).T

    dist = mp[(mp["boundary"] == "administrative") & (mp["admin_level"] == "8")][
        ["name", "geometry"]
    ].copy()
    dist["district"] = (
        dist["name"]
        .str.replace(r"^район |^Район ", "", regex=True)
        .str.replace(" район", "", regex=False)
    )
    hc = gpd.GeoDataFrame(
        hexes[["h3"]], geometry=gpd.points_from_xy(hexes.lon, hexes.lat), crs=4326
    )
    jd = gpd.sjoin(hc, dist[["district", "geometry"]], predicate="within", how="left")
    jd = jd[~jd.index.duplicated()]
    hexes["district"] = jd["district"].values
    west = (
        hexes["district"].isna() & hexes.lon.lt(37.47) & hexes.lat.between(55.70, 55.77)
    )
    hexes.loc[west, "district"] = "Кунцево"
    miss = hexes["district"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(
            to_m(hc[miss.values]), to_m(dist[["district", "geometry"]]), how="left"
        )
        hexes.loc[miss, "district"] = near[~near.index.duplicated()]["district"].values
    print(
        f"Районов: {hexes.district.nunique()}; гексагонов, отнесённых к Кунцеву: {west.sum()}, к ближайшему: {miss.sum()}"
    )

    hexes = gpd.GeoDataFrame(hexes, geometry="geometry", crs=4326)
    hexes.to_file(PROC / "hexes.gpkg", driver="GPKG")
    hexes.drop(columns="geometry").to_parquet(PROC / "hexes.parquet")
    mkad.to_file(PROC / "mkad.gpkg", driver="GPKG")
    dist.to_file(PROC / "districts.gpkg", driver="GPKG")
    st_cols = [c for c in ["name", "metro"] if c in st.columns]
    gpd.GeoDataFrame(st[st_cols], geometry=st.geometry, crs=4326).to_file(
        PROC / "stations.gpkg", driver="GPKG"
    )
    comp.to_file(PROC / "competitors_osm.gpkg", driver="GPKG")
    gpd.GeoDataFrame(geometry=malls.reset_index(drop=True), crs=4326).to_file(
        PROC / "malls.gpkg", driver="GPKG"
    )
    print(f"Saved: hexes ({len(hexes)}x{len(hexes.columns)})")


if __name__ == "__main__":
    main()
