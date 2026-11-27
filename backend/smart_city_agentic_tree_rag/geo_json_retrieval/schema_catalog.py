"""Object-bound JSON paths and conservative summaries; arrays stay atomic."""
import math

MISSING = object()

def escape(key):
    return str(key).replace('~', '~0').replace('/', '~1')

def flatten(value, prefix=''):
    result = {prefix: value} if prefix else {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(flatten(item, prefix + '/' + escape(key)))
    # Do not flatten arrays: different elements are different binding scopes.
    return result

def lookup(value, path):
    if path == '':
        return value
    if not isinstance(path, str) or not path.startswith('/'):
        return MISSING
    for part in path[1:].split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        if isinstance(value, dict):
            value = value.get(part, MISSING)
        elif isinstance(value, list) and part.isdigit():
            index = int(part)
            value = value[index] if index < len(value) else MISSING
        else:
            return MISSING
    return value

def value_type(value):
    if value is None: return 'null'
    if isinstance(value, bool): return 'boolean'
    if isinstance(value, (float, int)): return 'number'
    if isinstance(value, str): return 'string'
    if isinstance(value, list): return 'array'
    return 'object'

def geometry_bbox(geometry):
    if not isinstance(geometry, dict): return None
    if geometry.get('type') == 'GeometryCollection':
        boxes = [geometry_bbox(g) for g in geometry.get('geometries', [])]
        if not boxes or any(b is None for b in boxes): return None
        return [min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes)]
    points = []
    def walk(coords):
        if not isinstance(coords, (list, tuple)): return
        if len(coords) >= 2 and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in coords[:2]):
            if all(math.isfinite(c) for c in coords[:2]): points.append(coords[:2])
        else:
            for c in coords: walk(c)
    walk(geometry.get('coordinates'))
    if not points: return None
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]

def summarize(objects, dictionary_limit=64):
    fields, types, bbox, bbox_complete = {}, set(), None, True
    for obj in objects:
        for path, value in flatten(obj).items():
            info = fields.setdefault(path, {'types': [], 'values': [], 'dictionary_complete': True})
            kind = value_type(value)
            if kind not in info['types']: info['types'].append(kind)
            if kind == 'number' and math.isfinite(value):
                info['numeric_min'] = min(info.get('numeric_min', value), value)
                info['numeric_max'] = max(info.get('numeric_max', value), value)
            if kind in {'string', 'number', 'boolean', 'null'}:
                if not any(value_type(v) == kind and v == value for v in info['values']):
                    if len(info['values']) < dictionary_limit: info['values'].append(value)
                    else: info['dictionary_complete'] = False
            else: info['dictionary_complete'] = False
        geom = obj.get('geometry') if isinstance(obj, dict) else None
        if isinstance(geom, dict): types.add(geom.get('type', 'Unknown'))
        b = geometry_bbox(geom)
        if b is None: bbox_complete = False
        elif bbox is None: bbox = b
        else: bbox = [min(bbox[0], b[0]), min(bbox[1], b[1]), max(bbox[2], b[2]), max(bbox[3], b[3])]
    return {'fields': fields, 'geometry_types': sorted(types), 'bbox': bbox, 'bbox_complete': bbox_complete}

