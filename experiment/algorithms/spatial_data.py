"""Server-owned PostGIS queries for the spatial data protocol."""
import re

from fastapi import HTTPException
from pydantic import BaseModel, Field

from api_support import Point
from dataset_resources import POSTGIS_TABLES


class SpatialCandidates(BaseModel):
    anchor: Point | None = None
    categories: list[str] = Field(max_length=100)
    radius: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reference_name: str = Field(default="", max_length=500)
    fn: str = ""
    direction: str | None = None


def categories_for(db, capability):
    table = POSTGIS_TABLES.get(capability)
    if table is None:
        raise HTTPException(422, "Unknown spatial capability.")
    rows = db.execute_query(f"""
        SELECT DISTINCT lower(trim(value)) AS category
        FROM {table}
        CROSS JOIN LATERAL unnest(category_values) AS source_values(category)
        CROSS JOIN LATERAL regexp_split_to_table(category, ';') AS tags(value)
        """, ())
    return sorted({row["category"] for row in rows if row["category"]})


def indexed_candidates(db, *, anchor, categories, radius, reference_name, fn, direction):
    conditions = ["cardinality(t.category_values) > 0"]
    params: list = []
    if categories:
        conditions.append("t.category_values && %s::text[]")
        params.append(categories)
    if anchor and reference_name:
        # A reference POI can share the requested target category (e.g. bars
        # near a bar). It is a query anchor, never one of its own answers.
        # Require both normalized name equality and near-identical geometry so
        # a same-named business elsewhere is not removed.
        reference_key = re.sub(r"[^a-z0-9]+", "", reference_name.casefold())
        conditions.append("NOT (regexp_replace(lower(trim(sd.title)), '[^a-z0-9]+', '', 'g') = %s "
                          "AND ST_DWithin(sd.geom::geography, ST_SetSRID(ST_Point(%s,%s),4326)::geography, 10.0))")
        params.extend([reference_key, anchor["lon"], anchor["lat"]])
    if anchor and radius is not None:
        conditions.append("ST_DWithin(sd.geom::geography, ST_SetSRID(ST_Point(%s,%s),4326)::geography,%s)")
        params.extend([anchor["lon"], anchor["lat"], float(radius)])
    if anchor and fn == "adjacent":
        conditions.append("ST_Distance(sd.geom::geography, ST_SetSRID(ST_Point(%s,%s),4326)::geography) > 0")
        params.extend([anchor["lon"], anchor["lat"]])
    if anchor and direction and direction != "null":
        dy = 1 if "north" in direction else (-1 if "south" in direction else 0)
        dx = 1 if "east" in direction else (-1 if "west" in direction else 0)
        if dy > 0:
            conditions.append("ST_Y(sd.geom) > %s"); params.append(anchor["lat"])
        if dy < 0:
            conditions.append("ST_Y(sd.geom) < %s"); params.append(anchor["lat"])
        if dx > 0:
            conditions.append("ST_X(sd.geom) > %s"); params.append(anchor["lon"])
        if dx < 0:
            conditions.append("ST_X(sd.geom) < %s"); params.append(anchor["lon"])
    distance = "ST_Distance(sd.geom::geography, ST_SetSRID(ST_Point(%s,%s),4326)::geography)" if anchor else "NULL::double precision"
    select_params = [anchor["lon"], anchor["lat"]] if anchor else []
    sql = f'''SELECT (sd.metadata->>'source_row')::integer AS source_row, sd.title,
                     ST_X(sd.geom) AS lon, ST_Y(sd.geom) AS lat,
                     {distance} AS distance_m, t.category_values, t.tags
              FROM spatial_docs sd JOIN mapqa_osm_entity_tags_20261124 t
                ON t.source_row=(sd.metadata->>'source_row')::integer
              WHERE {' AND '.join(conditions)}
              ORDER BY distance_m ASC NULLS LAST, sd.title
              LIMIT 2500'''
    return db.execute_query(sql, tuple(select_params + params))


class OsmCandidates(BaseModel):
    anchor: tuple[float, float]
    category_filter: list[str] = Field(max_length=100)
    relation: str
    radius_m: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    direction: list[str] = Field(default_factory=list, max_length=4)
    reference_name: str = Field(default="", max_length=500)
    pool_k: int = Field(ge=1, le=2500)


def osm_candidates(db, *, anchor, category_filter, relation, radius_m, direction,
                   reference_name, pool_k, source_row=None):
    TABLE = POSTGIS_TABLES["mapqa_osm"]
    TAG_TABLE = POSTGIS_TABLES["mapqa_spatial"]
    Point(lon=anchor[0], lat=anchor[1])
    if relation == "radius" and radius_m is None:
        raise HTTPException(422, "A radius query requires radius_m.")
    where, params = [], []
    if category_filter:
        where.append("category_values && %s::text[]")
        params.append(category_filter)
    else:
        # Generic amenity: return actual named/tagged OSM features, not guessed classes.
        where.append("cardinality(category_values)>0")
    if relation == "radius":
        where.append("ST_DWithin(geom::geography,ST_SetSRID(ST_Point(%s,%s),4326)::geography,%s)")
        params.extend([anchor[0], anchor[1], radius_m])
    elif relation == "at_location":
        where.append("ST_DWithin(geom::geography,ST_SetSRID(ST_Point(%s,%s),4326)::geography,50)")
        params.extend([anchor[0], anchor[1]])
    if direction:
        if "north" in direction: where.append("ST_Y(geom)>%s"); params.append(anchor[1])
        if "south" in direction: where.append("ST_Y(geom)<%s"); params.append(anchor[1])
        if "east" in direction: where.append("ST_X(geom)>%s"); params.append(anchor[0])
        if "west" in direction: where.append("ST_X(geom)<%s"); params.append(anchor[0])

    # For radius questions, omit the OSM object that represents the query origin.
    # Resolve it using coordinates and the independent MapQA-entity-to-OSM match index.
    origin_identity = None
    if relation == "radius":
        if source_row is None:
            origin = db.execute_query(f"""
                SELECT osm_type,osm_id FROM {TABLE}
                WHERE lower(name) = lower(%s)
                  AND ST_DWithin(geom::geography,ST_SetSRID(ST_Point(%s,%s),4326)::geography,5)
                ORDER BY ST_Distance(geom::geography,ST_SetSRID(ST_Point(%s,%s),4326)::geography),
                         osm_type, osm_id LIMIT 1
            """, (reference_name, *anchor, *anchor))
        else:
            origin = db.execute_query(f"SELECT osm_type,osm_id FROM {TAG_TABLE} WHERE source_row=%s AND osm_id IS NOT NULL",
                                      (source_row,))
        if origin:
            origin_identity = (origin[0]["osm_type"], origin[0]["osm_id"])
            where.append("NOT (osm_type=%s AND osm_id=%s)")
            params.extend(origin_identity)

    distance_expr = "ST_Distance(geom::geography,ST_SetSRID(ST_Point(%s,%s),4326)::geography)"
    # Deduplicate by answer title before LIMIT. Limiting raw OSM objects first
    # can spend several of the 50 slots on same-name branches and hide a
    # distinct valid answer just beyond the feature-level cutoff.
    sql = f"""
        WITH candidates AS (
            SELECT name,tags,osm_type,osm_id,{distance_expr} AS distance,
                   regexp_replace(lower(name),'[^a-z0-9]','','g') AS normalized_name
            FROM {TABLE}
            WHERE {' AND '.join(where)}
        ), deduplicated AS (
            SELECT DISTINCT ON (normalized_name) name,tags,osm_type,osm_id,distance,normalized_name
            FROM candidates
            ORDER BY normalized_name,distance,name,osm_type,osm_id
        )
        SELECT name,tags,osm_type,osm_id,distance FROM deduplicated
        ORDER BY distance,name,osm_type,osm_id
        LIMIT %s
    """
    return db.execute_query(sql, tuple([anchor[0], anchor[1], *params, pool_k])), origin_identity
