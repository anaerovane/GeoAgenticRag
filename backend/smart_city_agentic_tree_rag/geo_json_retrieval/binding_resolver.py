"""Bindings are explicit or unresolved, never a guessed column deletion rule."""
import operator
from .schema_catalog import lookup, MISSING, value_type

COMPARATORS = {'gt': operator.gt, 'ge': operator.ge, 'lt': operator.lt, 'le': operator.le}

def resolve_bindings(spec, catalog):
    unresolved = []
    array_elements = {}
    for p in spec.predicates:
        if not p.get('path') and not p.get('candidate_paths'): unresolved.append(p.get('concept', 'unknown'))
        path = p.get('path', '')
        for prefix, types in catalog.items():
            if 'array' in types and path.startswith(prefix + '/'):
                index = path[len(prefix)+1:].split('/', 1)[0]
                if not index.isdigit(): raise ValueError('ambiguous_scope: array predicates need an explicit element index')
                array_elements.setdefault(prefix, set()).add(index)
        # Absent explicit fields remain valid: exact verification determines no match.
        # An unknown concept is not silently bound by lexical similarity.
    if any(len(indices) > 1 for indices in array_elements.values()):
        raise ValueError('ambiguous_scope: predicates bind different array elements')
    return unresolved

def matches_predicate(obj, predicate):
    value = lookup(obj, predicate['path'])
    op, expected = predicate['op'], predicate.get('value')
    if value is MISSING: return False
    if predicate.get('expected_type') and value_type(value) != predicate['expected_type']: return False
    if op == 'exists': return True
    if op == 'eq': return value_type(value) == value_type(expected) and value == expected
    if op == 'ieq':
        return isinstance(value, str) and isinstance(expected, str) and value.casefold() == expected.casefold()
    if op == 'ne': return not (value_type(value) == value_type(expected) and value == expected)
    if op in {'in', 'type_in'}: return any(value_type(value) == value_type(x) and value == x for x in expected)
    if op in COMPARATORS:
        return value_type(value) == 'number' and COMPARATORS[op](value, expected)
    if op == 'contains':
        if isinstance(value, str) and isinstance(expected, str): return expected in value
        if isinstance(value, list): return any(value_type(x) == value_type(expected) and x == expected for x in value)
        return False
    return False

def block_possible(block, spec):
    """Only return FALSE when an exact summary proves impossibility."""
    unknown = False
    for p in spec.predicates:
        path = p.get('path')
        if path is None: unknown = True; continue
        info = block['fields'].get(path)
        if info is None:
            # Summary deliberately does not recurse into arrays; indexed element paths must be read.
            if any(path.startswith(k + '/') and 'array' in v['types'] for k,v in block['fields'].items()):
                unknown = True; continue
            return 'FALSE'
        if p.get('expected_type') and p['expected_type'] not in info['types']: return 'FALSE'
        if p['op'] in COMPARATORS and 'numeric_min' in info:
            lower, upper, value = info['numeric_min'], info['numeric_max'], p['value']
            if ((p['op']=='gt' and upper<=value) or (p['op']=='ge' and upper<value)
                    or (p['op']=='lt' and lower>=value) or (p['op']=='le' and lower>value)):
                return 'FALSE'
        if p['op'] != 'exists' and info['dictionary_complete']:
            if not any(matches_predicate({'v':v}, {**p, 'path':'/v'}) for v in info['values']): return 'FALSE'
        elif p['op'] != 'exists': unknown = True
    geometry = spec.geometry_predicate
    if geometry and geometry['op'] in {'intersects', 'within', 'contains'} and block.get('bbox_complete'):
        from .schema_catalog import geometry_bbox
        ref = geometry_bbox(geometry['geometry']); b = block.get('bbox')
        # Longitude seams cannot be safely excluded with a naive bbox.
        if ref and b and ref[2]-ref[0] < 180 and b[2]-b[0] < 180:
            if b[2] < ref[0] or b[0] > ref[2] or b[3] < ref[1] or b[1] > ref[3]: return 'FALSE'
    return 'UNKNOWN' if unknown else 'POSSIBLE'

def verify_object(obj, spec):
    return all(matches_predicate(obj, p) for p in spec.predicates)

