"""Preserve whole-object evidence and exact pointer provenance."""
def feature_evidence(obj, entry, manifest, node_id, bindings, geometry_trace):
    return {'source_node_id': node_id, 'source_file': manifest['source_path'],
            'source_sha256': manifest['source_sha256'], 'feature_index': entry['feature_index'],
            'feature_id': obj.get('id'), 'json_pointer': entry['json_pointer'],
            'properties': obj.get('properties'), 'geometry': obj.get('geometry'),
            'object': obj, 'bindings': [{'path':p['path'], 'op':p['op'], 'value':p.get('value')} for p in bindings],
            'binding_scope': manifest['scope'], 'verified': True, 'geometry_verification': geometry_trace}

