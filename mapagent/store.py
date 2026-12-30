"""Data access behind one small interface, so the agent never sees SQL.

MemoryStore runs on the synthetic fixture with no database; tests and evals use it.
PostgisStore runs the same three queries against PostGIS.
"""
import difflib
import hashlib
from functools import partial
import json
import math
import re
from pathlib import Path
from typing import Protocol

from shapely.geometry import Point, shape
from shapely import transform
from pyproj import Transformer

from .models import SearchSites, SiteFilters, SitesNear

FIXTURE = Path(__file__).resolve().parents[1] / "data/fixture.json"
SORTS = {"acres": ("acres", True), "smallest": ("acres", False), "power": ("power_miles", False), "highway": ("highway_miles", False)}
METERS_PER_MILE = 1609.344
PROJECT = partial(Transformer.from_crs(4326,32613,always_xy=True).transform,errcheck=True)
DISTANCE_METHOD = "Point to parcel polygon, WGS 84 / UTM zone 13N (EPSG:32613), metres converted to miles. Colorado coverage only."


class SiteRows(list):
    def __init__(self, rows, total_matches):
        super().__init__(rows)
        self.total_matches = total_matches

ABBREVIATIONS = {"ft": "fort", "mt": "mount", "st": "saint"}
RANGES = (("acres", "min_acres", "max_acres"), ("power_miles", "min_power_miles", "max_power_miles"),
          ("highway_miles", "min_highway_miles", "max_highway_miles"))


class Store(Protocol):
    def search(self, criteria: SearchSites) -> list[dict]: ...
    def near(self, request: SitesNear) -> list[dict]: ...
    def geocode(self, name: str) -> list[dict]: ...


def miles_between(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 3958.7613 * math.asin(math.sqrt(a))


def normalize_place(name):
    """Lower-case, drop punctuation and expand common abbreviations: 'Ft. Morgan, CO' -> 'fort morgan'.

    Qualifiers are checked separately by match_places before matching this name.
    """
    words = re.sub(r"[^\w\s]", " ", name.split(",")[0].lower()).split()
    return " ".join(ABBREVIATIONS.get(w, w) for w in words)


def place_keys(name):
    """Every normalised name a place answers to. 'Raymer (New Raymer)' -> raymer new raymer, raymer, new raymer."""
    keys = {normalize_place(name)}
    alternate = re.match(r"^(.*?)\s*\((.*)\)\s*$", name)
    if alternate:
        keys |= {normalize_place(alternate[1]), normalize_place(alternate[2])}
    return keys - {""}


def match_places(places, name):
    """Exact matches (up to 5), else close matches (up to 3). Both stores use this, so they agree.

    Several places can share a name, such as two Twin Lakes in different counties; all are returned.
    """
    parts = [p.strip() for p in name.split(',')]
    # Dataset coverage is Colorado. Never silently discard an explicit qualifier.
    for qualifier in parts[1:]:
        q = qualifier.casefold()
        if q in ('co','colorado','usa','us','united states'):
            continue
        if q.endswith(' county'):
            places = [p for p in places if p.get('county','').casefold() == q[:-7].strip()]
        else:
            return []
    wanted = normalize_place(parts[0])
    places = sorted(places, key=lambda p: (p["name"], p.get("county", "")))
    exact = [p for p in places if wanted in place_keys(p["name"])]
    if exact:
        return [{**p, "match": "exact"} for p in exact[:5]]
    keys = sorted({key for p in places for key in place_keys(p["name"])})
    found = []
    for key in difflib.get_close_matches(wanted, keys, n=3, cutoff=0.8):
        found += [p for p in places if key in place_keys(p["name"]) and p not in found]
    return [{**p, "match": "close"} for p in found[:3]]


def matches(site, filters: SiteFilters):
    for column, low, high in RANGES:
        minimum, maximum = getattr(filters, low), getattr(filters, high)
        if minimum is not None and (site.get(column) is None or (site[column] <= minimum if low in filters.strict_limits else site[column] < minimum)):
            return False
        if maximum is not None and (site.get(column) is None or (site[column] >= maximum if high in filters.strict_limits else site[column] > maximum)):
            return False
    county = site["county"].lower()
    if filters.counties and county not in {c.lower() for c in filters.counties}:
        return False
    return county not in {c.lower() for c in filters.exclude_counties}


class MemoryStore:
    """Fixture-backed store. Distances use the same projected parcel polygons as PostGIS."""

    def __init__(self, path=FIXTURE):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        self.sites, self.places = data["sites"], data["places"]
        self.polygons = {s["site_id"]: transform(shape(s["geometry"]),PROJECT,interleaved=False) for s in self.sites}
        self.dataset_id = hashlib.sha256(raw).hexdigest()
        self.coverage = {
            "counties": sorted({s["county"] for s in self.sites}),
            "minimum_acres": data.get("min_acres"),
            "built": data.get("built"),
            "synthetic": data.get("synthetic"),
            "sources": data.get("sources", {}),
            "site_count": len(self.sites),
        }

    def search(self, criteria):
        rows = [s for s in self.sites if matches(s, criteria)]
        key, descending = SORTS[criteria.sort_by]
        rows.sort(key=lambda s: (s.get(key) is None, 0 if s.get(key) is None else -s[key] if descending else s[key], s["site_id"]))
        return SiteRows(rows[:criteria.limit],len(rows))

    def near(self, request):
        rows = []
        points = [(request.latitude, request.longitude), *((p.latitude, p.longitude) for p in request.more_points)]
        projected=[Point(*PROJECT(lon,lat)) for lat,lon in points]
        for s in self.sites:
            if not matches(s, request):continue
            d = min(self.polygons[s["site_id"]].distance(point)/METERS_PER_MILE for point in projected)
            if d <= request.radius_miles:
                rows.append({**s, "distance_miles": d})
        rows.sort(key=lambda s: (s["distance_miles"], s["site_id"]))
        return SiteRows(rows[:request.limit],len(rows))

    def geocode(self, name):
        return match_places(self.places, name)


class PostgisStore:
    """PostGIS-backed store for the schema in sql/001_schema.sql.

    Distances use the same EPSG:32613 point-to-polygon method as MemoryStore.
    """
    COLUMNS = ("site_id, county, acres, power_miles, highway_miles, "
               "ST_Y(ST_PointOnSurface(geom)) AS latitude, ST_X(ST_PointOnSurface(geom)) AS longitude, "
               "ST_AsGeoJSON(geom, 6)::jsonb AS geometry")
    ORDER = {"acres": "acres DESC NULLS LAST", "smallest": "acres ASC NULLS LAST", "power": "power_miles ASC NULLS LAST", "highway": "highway_miles ASC NULLS LAST"}

    def __init__(self, database_url):
        import psycopg
        from psycopg.rows import dict_row
        self.connection = psycopg.connect(database_url, autocommit=True, row_factory=dict_row)
        self.connection.execute("SET default_transaction_read_only = on")

    @staticmethod
    def _where(filters):
        """SQL conditions and parameters for the shared filters. Column names come from RANGES, never from input."""
        where, params = [], []
        for column, low, high in RANGES:
            for operator, value in ((">" if low in filters.strict_limits else ">=", getattr(filters, low)), ("<" if high in filters.strict_limits else "<=", getattr(filters, high))):
                if value is not None:
                    where.append(f"{column} {operator} %s")
                    params.append(value)
        if filters.counties:
            where.append("lower(county) = ANY(%s)")
            params.append([c.lower() for c in filters.counties])
        if filters.exclude_counties:
            where.append("NOT lower(county) = ANY(%s)")
            params.append([c.lower() for c in filters.exclude_counties])
        return where, params

    def search(self, criteria):
        where, params = self._where(criteria)
        query = (f"SELECT {self.COLUMNS}, count(*) OVER() AS total_matches FROM map_agent.sites WHERE {' AND '.join(where) or 'true'} "
                 f"ORDER BY {self.ORDER[criteria.sort_by]}, site_id LIMIT %s")
        rows = self.connection.execute(query, [*params, criteria.limit]).fetchall()
        return SiteRows(rows, rows[0]["total_matches"] if rows else 0)

    def near(self, request):
        point = "ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326),32613)"
        lonlats = [(request.longitude, request.latitude), *((p.longitude, p.latitude) for p in request.more_points)]
        distances = ", ".join(f"ST_Distance(ST_Transform(geom,32613), {point})" for _ in lonlats)
        distance = f"LEAST({distances})" if len(lonlats) > 1 else distances
        within = " OR ".join(f"ST_DWithin(ST_Transform(geom,32613), {point}, %s)" for _ in lonlats)
        radius = request.radius_miles * METERS_PER_MILE
        where, params = self._where(request)
        query = (f"SELECT {self.COLUMNS}, count(*) OVER() AS total_matches, ({distance} / {METERS_PER_MILE}) AS distance_miles "
                 f"FROM map_agent.sites WHERE {' AND '.join([f'({within})', *where])} "
                 "ORDER BY distance_miles, site_id LIMIT %s")
        distance_params = [value for lonlat in lonlats for value in lonlat]
        within_params = [value for lonlat in lonlats for value in (*lonlat, radius)]
        rows = self.connection.execute(query, [*distance_params, *within_params, *params, request.limit]).fetchall()
        return SiteRows(rows, rows[0]["total_matches"] if rows else 0)

    def health(self):
        self.connection.execute("SELECT 1").fetchone()

    def geocode(self, name):
        """Match in Python, like MemoryStore. There are few places, and one matcher keeps the stores identical."""
        rows = self.connection.execute(
            "SELECT name, kind, county, ST_Y(geom) AS latitude, ST_X(geom) AS longitude FROM map_agent.places").fetchall()
        places = [{k: v for k, v in row.items() if k != "county" or v} for row in rows]  # fixture places have no county
        return match_places(places, name)
