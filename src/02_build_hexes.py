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


    roads = pyogrio.read_dataframe(PBF, layer="lines", where="highway IN ('trunk','motorway')", on_invalid="ignore")
    mkad_lines = roads[roads["name"].fillna("").str.contains("МКАД", regex=False)]
    mkad_poly = max(polygonize(unary_union(mkad_lines.geometry.values)), key=lambda p: p.area)
    mkad = gpd.GeoDataFrame({"name": ["внутри МКАД"]}, geometry=[mkad_poly], crs=4326)
    print(f"Площадь внутри МКАД: {to_m(mkad).area.iloc[0] / 1e6:.1f} км²")
    
    # гексагоны, центр которых внутри МКАД
    cells = sorted(h3.geo_to_cells(mkad_poly.__geo_interface__, RES))
    hexes = gpd.GeoDataFrame(
        {"h3": cells},
        geometry=[Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells],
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
    kontur = pyogrio.read_dataframe(kontur_gpkg, bbox=(x0, y0, x1, y1), read_geometry=False)
    hexes = hexes.merge(kontur[["h3", "population"]], on="h3", how="left")
    hexes["pop"] = hexes["population"].fillna(0)
    hexes = hexes.drop(columns="population")
    hexes["pop_dens"] = hexes["pop"] / hexes["area_km2"]
    print(f"Население внутри МКАД (сетка): {hexes['pop'].sum() / 1e6:.2f} млн; гексагонов без населения: {(hexes['pop'] == 0).sum()}")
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
        "res": ["apartments", "residential", "house", "detached", "dormitory", "terrace", "semidetached_house", "bungalow"],
        "office": ["office"],
        "commercial": ["commercial", "retail", "supermarket", "mall", "hotel"],
        "industrial": ["industrial", "warehouse", "manufacture"],
        "social": ["school", "kindergarten", "university", "college", "hospital", "public", "civic", "government", "clinic"],
    }
    SKIP = ["garages", "garage", "service", "roof", "construction", "shed", "kiosk", "parking", "guardhouse", "hut",
            "greenhouse", "transformer_tower", "carport", "ruins"]
    cls_map = {v: k for k, vs in B_CLASS.items() for v in vs}
    
    bld = mp_in[mp_in["building"].notna() & ~mp_in["building"].isin(SKIP)][["building", "other_tags", "geometry"]].copy()
    bld["cls"] = bld["building"].map(cls_map)
    
    landuse = mp_in[mp_in["landuse"].isin(["residential", "commercial", "retail", "industrial"])][["landuse", "geometry"]]
    lu_cls = {"residential": "res", "commercial": "commercial", "retail": "commercial", "industrial": "industrial"}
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
    bld["levels"] = pd.to_numeric(tag(bld["other_tags"], "building:levels"), errors="coerce").where(lambda x: x.between(1, 95))
    rp = bld.representative_point()
    bld["h3"] = [h3.latlng_to_cell(p.y, p.x, RES) for p in rp]
    bld = bld[bld["h3"].isin(HEXSET)]
    
    med_hex = bld.groupby(["h3", "cls"])["levels"].agg(["median", "count"])
    med_hex = med_hex[med_hex["count"] >= 3]["median"]
    med_city = bld.groupby("cls")["levels"].median()
    idx = pd.MultiIndex.from_arrays([bld["h3"], bld["cls"]])
    bld["levels_f"] = bld["levels"].fillna(pd.Series(med_hex.reindex(idx).values, index=bld.index)).fillna(bld["cls"].map(med_city))
    bld["floor"] = bld["footprint"] * bld["levels_f"]
    
    print("Доля зданий с этажностью:", round(bld["levels"].notna().mean(), 3))
    (bld.groupby("cls").agg(зданий=("floor", "size"), этажность_медиана=("levels_f", "median"),
                            площадь_этажей_млн_м2=("floor", lambda x: x.sum() / 1e6)).round(2))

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
    hed = smf.ols("lppm ~ C(ym) + new + C(building_type) + np.log(area) + C(rooms.clip(-1, 5)) + floor_rel + I(level == 1)",
                  data=re_).fit()
    re_["resid"] = hed.resid
    print(f"Объявлений внутри МКАД: {len(re_)}, R² гедонической регрессии без места: {hed.rsquared:.3f}")
    
    g = re_.groupby("h3").agg(n_listings=("resid", "size"), price_idx=("resid", "median"), new_share=("new", "mean"))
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

    dist = mp[(mp["boundary"] == "administrative") & (mp["admin_level"] == "8")][["name", "geometry"]].copy()
    dist["district"] = dist["name"].str.replace(r"^район |^Район ", "", regex=True).str.replace(" район", "", regex=False)
    hc = gpd.GeoDataFrame(hexes[["h3"]], geometry=gpd.points_from_xy(hexes.lon, hexes.lat), crs=4326)
    jd = gpd.sjoin(hc, dist[["district", "geometry"]], predicate="within", how="left")
    jd = jd[~jd.index.duplicated()]
    hexes["district"] = jd["district"].values
    west = hexes["district"].isna() & hexes.lon.lt(37.47) & hexes.lat.between(55.70, 55.77)
    hexes.loc[west, "district"] = "Кунцево"
    miss = hexes["district"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(to_m(hc[miss.values]), to_m(dist[["district", "geometry"]]), how="left")
        hexes.loc[miss, "district"] = near[~near.index.duplicated()]["district"].values
    print(f"Районов: {hexes.district.nunique()}; гексагонов, отнесённых к Кунцеву: {west.sum()}, к ближайшему: {miss.sum()}")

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

    hexes = gpd.GeoDataFrame(hexes, geometry="geometry", crs=4326)
    hexes.to_file(PROC / "hexes.gpkg", driver="GPKG")
    hexes.drop(columns="geometry").to_parquet(PROC / "hexes.parquet")
    mkad.to_file(PROC / "mkad.gpkg", driver="GPKG")
    dist.to_file(PROC / "districts.gpkg", driver="GPKG")
    st_cols = [c for c in ["name", "metro"] if c in st.columns]
    gpd.GeoDataFrame(st[st_cols], geometry=st.geometry, crs=4326).to_file(PROC / "stations.gpkg", driver="GPKG")
    comp_gdf = gpd.GeoDataFrame(comp, geometry=gpd.points_from_xy(comp["lon"], comp["lat"]), crs=4326)
    comp_gdf.to_file(PROC / "competitors_osm.gpkg", driver="GPKG")
    gpd.GeoDataFrame(geometry=malls.reset_index(drop=True), crs=4326).to_file(PROC / "malls.gpkg", driver="GPKG")
    print(f"Saved: hexes ({len(hexes)}x{len(hexes.columns)})")


if __name__ == "__main__":
    main()