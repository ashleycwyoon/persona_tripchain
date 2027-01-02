#!/usr/bin/env python3
"""Add the homes demolished since the survey to the POI catalog.

The catalog is made from the OpenStreetMap of July 2026, the survey is of 2021. In
Banpobon-dong, where a large estate was pulled down for reconstruction, no home is left, so
nobody living there can have a feasible day. This adds the residential buildings of the
OpenStreetMap of January 2022 (Geofabrik's yearly file) whose site is empty today.

A home of 2022 is left out when it is still on the current map, or when a building covers more
than --max-covered of its site now: a home that was drawn again or rebuilt is in the catalog
already, and where a shop or an unknown building stands the catalog keeps what is there.

Needs geopandas and pyogrio. Writes a new catalog next to the old one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402
import pyogrio  # noqa: E402

from tripchain.paths import DATA_ROOT, SHARED_DATA_ROOT  # noqa: E402

SEOUL = (126.76, 37.42, 127.19, 37.71)
# building values of `home` in configs/poi_category_map.yaml.
HOME = ("apartments", "residential", "house", "detached", "dormitory")
METERS = 5186


def buildings(path: Path) -> gpd.GeoDataFrame:
    frame = pyogrio.read_dataframe(
        path, layer="multipolygons", bbox=SEOUL, columns=["osm_id", "osm_way_id", "name", "building"]
    )
    frame = frame[frame.building.notna()].reset_index(drop=True)
    frame["key"] = frame.osm_way_id.fillna("relation/" + frame.osm_id.astype(str))
    frame["geometry"] = frame.geometry.make_valid()
    return frame.to_crs(METERS)


def demolished_homes(before: gpd.GeoDataFrame, now: gpd.GeoDataFrame, max_covered: float) -> gpd.GeoDataFrame:
    gone = before[before.building.isin(HOME) & ~before.key.isin(set(now.key))].reset_index(drop=True)
    pairs = gpd.sjoin(gone[["geometry"]], now[["geometry"]], predicate="intersects")
    common = pairs.geometry.intersection(gpd.GeoSeries(now.geometry.loc[pairs.index_right].values, index=pairs.index))
    covered = common.area.groupby(level=0).sum().reindex(gone.index, fill_value=0.0) / gone.area
    print(f"homes of 2022 no longer on the map: {len(gone)}, on an empty site: {int((covered <= max_covered).sum())}")
    return gone[covered <= max_covered]


def main() -> None:
    maps = DATA_ROOT / "external/osm"
    testing = SHARED_DATA_ROOT / "tripchain_1015/processed/testing"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", type=Path, default=maps / "south-korea-220101.osm.pbf")
    parser.add_argument("--now", type=Path, default=maps / "south-korea-260714.osm.pbf")
    parser.add_argument("--dongs", type=Path, default=maps / "HangJeongDong_ver_20211001.geojson")
    parser.add_argument("--catalog", type=Path, default=testing / "seoul_poi_catalog_by_admin_dong.parquet")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "external/seoul_poi_catalog.parquet")
    parser.add_argument("--max-covered", type=float, default=0.1)
    args = parser.parse_args()

    homes = demolished_homes(buildings(args.before), buildings(args.now), args.max_covered)
    dongs = gpd.read_file(args.dongs)[["adm_cd2", "geometry"]].to_crs(METERS)
    points = homes.set_geometry(homes.representative_point())
    points = gpd.sjoin(points, dongs, predicate="within").to_crs(4326)
    catalog = pd.read_parquet(args.catalog)
    codes = catalog.administrative_dong_code.astype(str)
    points = points[points.adm_cd2.astype(str).isin(set(codes))]
    added = pd.DataFrame(
        {
            "poi_id": "osm2022:way:" + points.key.astype(str),
            "name": points.name,
            "building": points.building,
            "longitude": points.geometry.x,
            "latitude": points.geometry.y,
            "source_kind": "osm_2022",
            "administrative_dong_code": points.adm_cd2.astype(str),
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([catalog, added], ignore_index=True).to_parquet(args.out)
    print(f"{len(added)} homes in {added.administrative_dong_code.nunique()} Seoul dongs added -> {args.out}")
    print(added.administrative_dong_code.value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
