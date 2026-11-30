"""PostGIS mirror of the local OSM point index."""
import argparse
from pathlib import Path
import sqlite3


def import_snapshot(source, dsn):
    import psycopg

    path = Path(source).resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as source_db:
        with psycopg.connect(dsn) as target:
            target.execute("CREATE EXTENSION IF NOT EXISTS postgis")
            target.execute("CREATE SCHEMA IF NOT EXISTS qtroute_osm")
            target.execute("""
                CREATE TABLE IF NOT EXISTS qtroute_osm.features (
                    osm_type text NOT NULL, osm_id bigint NOT NULL, name text,
                    lat double precision NOT NULL, lon double precision NOT NULL,
                    version integer, timestamp text, tags jsonb NOT NULL,
                    location geography(Point, 4326) GENERATED ALWAYS AS
                        (ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography) STORED,
                    PRIMARY KEY (osm_type, osm_id)
                )
            """)
            target.execute("TRUNCATE qtroute_osm.features")
            with target.cursor().copy("""
                COPY qtroute_osm.features
                    (osm_type, osm_id, name, lat, lon, version, timestamp, tags) FROM STDIN
            """) as copy:
                for row in source_db.execute("""
                    SELECT osm_type, osm_id, name, lat, lon, version, timestamp, tags_json
                    FROM features
                """):
                    copy.write_row(row)
            target.execute("""
                CREATE INDEX IF NOT EXISTS features_location_gist
                ON qtroute_osm.features USING gist (location)
            """)
            target.execute("ANALYZE qtroute_osm.features")


def nearby_features(dsn, anchors, radius_m, wanted_tags, wanted_names, source_timestamp, normalize_name):
    import psycopg

    # Match the existing spherical measurement. The margin also covers small
    # differences between the PostGIS and application spherical radii.
    sql = """
        WITH anchors AS (
            SELECT ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography AS location
            FROM unnest(%s::double precision[], %s::double precision[]) AS a(lon, lat)
        )
        SELECT DISTINCT f.osm_type, f.osm_id, f.name, f.lat, f.lon, f.version, f.timestamp, f.tags
        FROM anchors a JOIN qtroute_osm.features f
          ON ST_DWithin(f.location, a.location, %s, false)
        WHERE %s
           OR EXISTS (SELECT 1 FROM jsonb_each_text(f.tags) AS tag
                      WHERE tag.key || '=' || tag.value = ANY(%s))
           OR (%s AND (f.tags ? 'amenity' OR f.tags ? 'disused:amenity'))
    """
    if not anchors:
        return []
    lats, lons = zip(*anchors)
    elements = []
    with psycopg.connect(dsn, connect_timeout=5,
                         options="-c statement_timeout=30000 -c default_transaction_read_only=on") as db:
        for kind, osm_id, name, lat, lon, version, timestamp, tags in db.execute(
            sql, (list(lons), list(lats), radius_m * 1.002, bool(wanted_names),
                  sorted(wanted_tags), not wanted_tags)
        ):
            category_match = (any(f"{key}={value}" in wanted_tags for key, value in tags.items())
                              if wanted_tags else bool(tags.get("amenity") or tags.get("disused:amenity")))
            if not category_match and normalize_name(name or "") not in wanted_names:
                continue
            elements.append({
                "type": kind, "id": osm_id, "name": name, "lat": lat, "lon": lon,
                "version": version, "timestamp": timestamp, "tags": tags,
                "_local_snapshot_timestamp": source_timestamp,
                "_evidence_source": "local Illinois OSM PBF snapshot (PostGIS)",
            })
    return elements


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser(description="Import the QTroute regional OSM point snapshot into PostGIS.")
    parser.add_argument("snapshot", help="Path to amenities.sqlite")
    args = parser.parse_args()
    import_snapshot(args.snapshot, os.environ["CITY_OSM_POSTGIS_DSN"])
