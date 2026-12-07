"""Read-only database connection used by the spatial algorithm APIs."""
from contextlib import contextmanager

from api_support import setting


class PostGIS:
    @contextmanager
    def get_connection(self):
        import psycopg

        with psycopg.connect(setting("ALGORITHM_POSTGIS_DSN"), connect_timeout=5,
                             options="-c default_transaction_read_only=on -c statement_timeout=60000") as connection:
            yield connection

    def execute_query(self, sql, params):
        from psycopg.rows import dict_row

        with self.get_connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql, params)
            return cursor.fetchall()


db = PostGIS()



class SpatialDataClient:
    def __init__(self, dataset, capability):
        self.dataset = dataset
        self.capability = capability

    def _records(self, operation, parameters=None):
        import os

        from fastapi import HTTPException
        from api_support import post
        from spatial_data import categories_for, indexed_candidates, osm_candidates

        base = os.getenv("ALGORITHM_DATA_URL")
        if not base:
            if operation == "categories":
                return [{"category": value} for value in categories_for(db, self.capability)]
            query = {"indexed_candidates": indexed_candidates, "osm_candidates": osm_candidates}[operation]
            return query(db, **parameters)
        reply = post(base, "/run", {"question": f"Spatial data: {operation}", "dataset": self.dataset,
                                    "other": {"capability": self.capability, "operation": operation,
                                              "parameters": parameters or {}}},
                     contract_errors=True)
        result = reply.get("result") or {}
        ref = result.get("source_ref") or {}
        if (reply.get("status") != "ok" or ref.get("dataset") != self.dataset
                or ref.get("capability") != self.capability or not isinstance(result.get("records"), list)):
            raise HTTPException(502, "Spatial data service returned an invalid response.")
        if operation == "osm_candidates":
            origin = (reply.get("other") or {}).get("excluded_origin")
            return result["records"], tuple(origin) if origin is not None else None
        return result["records"]

    def categories(self):
        return {row["category"] for row in self._records("categories")}

    def indexed_candidates(self, **parameters):
        return self._records("indexed_candidates", parameters)

    def osm_candidates(self, **parameters):
        return self._records("osm_candidates", parameters)
