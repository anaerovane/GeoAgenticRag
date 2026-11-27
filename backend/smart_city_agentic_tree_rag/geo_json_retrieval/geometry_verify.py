"""Exact geometry verification with independently validated reference provenance."""
import json
import math
from pathlib import Path
from .schema_catalog import lookup, MISSING
from .sidecar_builder import checksum

class GeometryUnavailable(ValueError):
    pass

def prepare_geometry(predicate, crs=None):
    if predicate is None: return None
    try:
        from shapely.geometry import shape
        from shapely.ops import transform
        from pyproj import CRS, Transformer
    except ImportError as exc:
        raise GeometryUnavailable('geometry_unavailable: install geo_json_retrieval/requirements.txt') from exc
    source = predicate['source']
    path = Path(source['path'])
    try:
        import gzip
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf-8') as stream: original = lookup(json.load(stream), source['json_pointer'])
        if isinstance(original, dict) and original.get('type') == 'Feature': original = original.get('geometry')
        if original is MISSING or original != predicate['geometry']:
            raise GeometryUnavailable('geometry_unavailable: reference geometry does not match source')
        digest = checksum(path)
        if source.get('sha256') and source['sha256'] != digest: raise GeometryUnavailable('geometry_unavailable: stale reference')
        reference = shape(original)
        if reference.is_empty or not reference.is_valid: raise GeometryUnavailable('geometry_unavailable: invalid reference')
        source_crs = crs or 'EPSG:4326'
        if isinstance(source_crs, dict): source_crs = source_crs.get('properties', {}).get('name')
        ref_crs = predicate.get('reference_crs', source_crs)
        parsed = CRS.from_user_input(source_crs)
        if CRS.from_user_input(ref_crs) != parsed:
            reference = transform(Transformer.from_crs(ref_crs, parsed, always_xy=True).transform, reference)
        return {'reference': reference, 'crs': parsed, 'source': {**source, 'sha256': digest}}
    except GeometryUnavailable: raise
    except Exception as exc: raise GeometryUnavailable(f'geometry_unavailable: {exc}') from exc

def verify_geometry(obj, predicate, prepared):
    if predicate is None: return True, None
    from shapely.geometry import shape
    from shapely.ops import transform
    from pyproj import Transformer, CRS, Geod
    try:
        candidate = shape(obj.get('geometry'))
        if candidate.is_empty or not candidate.is_valid: raise GeometryUnavailable('geometry_unavailable: invalid candidate geometry')
        reference = prepared['reference']; op = predicate['op']
        trace = {'operation': op, 'reference_source': prepared['source'], 'crs': prepared['crs'].to_string()}
        if op != 'distance':
            # Dateline-spanning coordinates need explicit projected data, never naive lon/lat predicates.
            if prepared['crs'].is_geographic and (candidate.bounds[2]-candidate.bounds[0] >= 180 or reference.bounds[2]-reference.bounds[0] >= 180):
                raise GeometryUnavailable('geometry_unavailable: dateline geometry needs explicit projected CRS')
            return bool(getattr(candidate, op)(reference)), trace
        crs = prepared['crs']
        if crs.is_geographic:
            if candidate.geom_type == reference.geom_type == 'Point':
                _, _, distance = Geod(ellps='WGS84').inv(candidate.x, candidate.y, reference.x, reference.y)
                # WGS84 point geodesics require WGS84 input, transform other geographic CRS.
                if crs != CRS.from_epsg(4326):
                    transformer = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
                    a = transform(transformer.transform, candidate); b = transform(transformer.transform, reference)
                    _, _, distance = Geod(ellps='WGS84').inv(a.x,a.y,b.x,b.y)
                trace['method'] = 'WGS84_geodesic'
            else:
                metric = predicate.get('metric_crs')
                if not metric: raise GeometryUnavailable('geometry_unavailable: non-point meter distance needs explicit local metric_crs')
                projected = CRS.from_user_input(metric)
                if not projected.is_projected or not projected.axis_info or any(abs(a.unit_conversion_factor-1)>1e-9 for a in projected.axis_info[:2]):
                    raise GeometryUnavailable('geometry_unavailable: metric_crs must use projected meters')
                transformer = Transformer.from_crs(crs, projected, always_xy=True)
                distance = transform(transformer.transform, candidate).distance(transform(transformer.transform, reference))
                trace.update({'method':'projected_distance','metric_crs':metric})
        else:
            if not crs.axis_info or any(abs(a.unit_conversion_factor-1)>1e-9 for a in crs.axis_info[:2]):
                raise GeometryUnavailable('geometry_unavailable: projected CRS must use meters')
            distance = candidate.distance(reference); trace['method'] = 'projected_distance'
        if not math.isfinite(distance): raise GeometryUnavailable('geometry_unavailable: non-finite distance')
        trace['distance_meters'] = float(distance)
        return distance <= predicate['max_meters'], trace
    except GeometryUnavailable: raise
    except Exception as exc: raise GeometryUnavailable(f'geometry_unavailable: {exc}') from exc

