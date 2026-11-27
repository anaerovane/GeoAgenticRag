"""Budgeted conservative block search, with explicit incomplete/error outcomes."""
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from .config import Budget, sidecar_root
from .sidecar_builder import read_catalog
from .predicate_ast import SearchSpec, compile_query
from .binding_resolver import resolve_bindings, block_possible, verify_object
from .geometry_verify import prepare_geometry, verify_geometry
from .evidence_adapter import feature_evidence
from .field_candidates import bind_candidates, candidates_possible, verify_candidate_bindings, validate_candidate_scopes

def search_json_structure(source, query='', source_node_id='', spec=None, budget=None,
                          root=None, llm=None, scope_pointer=None, embedding_service=None,
                          use_summaries=True, frontier_order='cost', operation_cache=None):
    started = time.monotonic(); budget = budget or Budget()
    result = {'source_node_id': source_node_id, 'evidence': [], 'complete': False, 'stop_reason': None,
              'blocks_read': 0, 'blocks_pruned': 0, 'blocks_examined': 0, 'features_read': 0, 'bytes_read': 0,
              'unresolved_bindings': [], 'errors': [], 'status': 'incomplete', 'budget': asdict(budget)}
    def finish(reason=None, complete=False):
        if complete and timed_out():reason='timeout_ms';complete=False
        if complete:result['evidence'].sort(key=lambda e:e['feature_index'])
        result['stop_reason'] = reason; result['complete'] = complete
        result['failure_kind']='budget_exhausted' if reason in {'limit','max_blocks','max_features','max_bytes','timeout_ms'} else reason
        result['status'] = 'completed' if complete else ('error' if result['errors'] else 'incomplete')
        result['elapsed_ms'] = round((time.monotonic()-started)*1000, 3)
        return result
    def timed_out(): return (time.monotonic()-started)*1000 >= budget.timeout_ms
    try:
        directory, manifest, catalog = read_catalog(source, root or sidecar_root(), scope_pointer)
        # Report integrity I/O separately: hashes read full source and sidecar, never claim sublinear end-to-end I/O.
        result['integrity_bytes_read'] = Path(source).stat().st_size + sum((directory/n).stat().st_size for n in manifest['artifacts'])
        result['source_sha256'] = manifest['source_sha256']
        source_scope = 'same_feature' if manifest.get('scope') == 'same_feature' else 'same_object'
        compile_started = time.monotonic()
        if spec is not None:
            parsed = spec if isinstance(spec, SearchSpec) else SearchSpec.parse(spec)
        elif operation_cache is not None:
            parsed, hit = operation_cache.compute(
                ('compile', query, source_scope, json.dumps(catalog, sort_keys=True), id(llm)),
                lambda: compile_query(query, catalog, llm, source_scope))
            result['compile_cache_hit'] = hit
        else:
            parsed = compile_query(query, catalog, llm, source_scope)
        result['compile_ms'] = round((time.monotonic() - compile_started) * 1000, 3)
        result['compiled_spec'] = asdict(parsed)
        if not parsed.requires_internal_evidence:
            overview = {'source_sha256': manifest['source_sha256'], 'object_count': manifest['feature_count'],
                        'scope': manifest['scope'], 'field_types': catalog,
                        'declared_crs': manifest.get('crs'), 'geometry_types': [],
                        'basis': 'Source-hash-verified catalog built from the complete source; sample is not a filtered result.'}
            geometry_types = set()
            first_entry = None
            with (directory/'blocks.jsonl').open() as blocks:
                for line in blocks:
                    if timed_out():return finish('timeout_ms')
                    block = json.loads(line)
                    geometry_types.update(block.get('geometry_types', []))
                    if first_entry is None and block.get('entries'): first_entry = block['entries'][0]
            overview['geometry_types'] = sorted(geometry_types)
            if first_entry and first_entry['length'] <= budget.max_bytes:
                with (directory/'data.blocks').open('rb') as data:
                    data.seek(first_entry['offset']); payload = data.read(first_entry['length'])
                if len(payload) != first_entry['length']:raise ValueError('sidecar_corrupt')
                overview['sample'] = {'json_pointer': first_entry['json_pointer'], 'object': json.loads(payload)}
                result.update(bytes_read=len(payload), features_read=1, blocks_read=1)
            result['file_overview'] = overview
            return finish('file_level_only', complete=True)
        # Validate explicit array scopes before resolving semantic alternatives.
        resolve_bindings(parsed, catalog)
        binding_started = time.monotonic()
        if operation_cache is not None:
            (parsed, candidates, unresolved), hit = operation_cache.compute(
                ('binding', query, json.dumps(asdict(parsed), sort_keys=True),
                 json.dumps(catalog, sort_keys=True), id(llm), id(embedding_service)),
                lambda: bind_candidates(parsed, catalog, query, llm, embedding_service))
            result['binding_cache_hit'] = hit
        else:
            parsed,candidates,unresolved=bind_candidates(parsed,catalog,query,llm,embedding_service)
        result['binding_ms'] = round((time.monotonic() - binding_started) * 1000, 3)
        result['binding_candidates']=candidates
        result['compiled_spec']=asdict(parsed)
        result['unresolved_bindings'] = unresolved
        if unresolved: return finish('unresolved_binding')
        validate_candidate_scopes(parsed,catalog)
        prepared = prepare_geometry(parsed.geometry_predicate, manifest.get('crs'))
        pruning_spec = parsed
        if prepared:
            # Catalog bounds and reference must use the SAME CRS before pruning.
            pruning_spec = replace(parsed, geometry_predicate={**parsed.geometry_predicate,
                                   'geometry': dict(prepared['reference'].__geo_interface__)})
        frontier=[]
        with (directory/'blocks.jsonl').open() as blocks:
            for line in blocks:
                if timed_out():return finish('timeout_ms')
                block=json.loads(line);result['blocks_examined']+=1
                feasibility=candidates_possible(block,pruning_spec) if use_summaries else 'UNKNOWN'
                if feasibility=='FALSE':result['blocks_pruned']+=1;continue
                frontier.append((block,feasibility))
        if frontier_order=='cost':
            frontier.sort(key=lambda item:(item[1]=='UNKNOWN',item[0].get('bytes',0),item[0]['block_id']))
        elif frontier_order!='physical':raise ValueError('Unknown frontier_order')
        result['blocks_remaining']=len(frontier)
        result['frontier_order']=frontier_order
        result['visit_trace']=[]
        with (directory/'data.blocks').open('rb') as data:
            for block,feasibility in frontier:
                if timed_out():return finish('timeout_ms')
                if result['blocks_read'] >= budget.max_blocks: return finish('max_blocks')
                result['blocks_read'] += 1
                result['visit_trace'].append({'block_id':block['block_id'],'feasibility':feasibility})
                for entry in block['entries']:
                    if timed_out(): return finish('timeout_ms')
                    if result['features_read'] >= budget.max_features: return finish('max_features')
                    if result['bytes_read'] + entry['length'] > budget.max_bytes: return finish('max_bytes')
                    if len(result['evidence']) >= budget.limit: return finish('limit')
                    data.seek(entry['offset']); payload = data.read(entry['length'])
                    result['bytes_read'] += len(payload); result['features_read'] += 1
                    if len(payload) != entry['length']: raise ValueError('sidecar_corrupt')
                    obj = json.loads(payload)
                    bindings=verify_candidate_bindings(obj,parsed,catalog)
                    if bindings is None:continue
                    ok, geometry_trace = verify_geometry(obj, parsed.geometry_predicate, prepared)
                    if ok:
                        result['evidence'].append(feature_evidence(obj,entry,manifest,source_node_id,bindings,geometry_trace))
                result['blocks_remaining']-=1
        if result['errors']: return finish('geometry_unavailable')
        return finish(None if result['evidence'] else 'verified_empty', complete=True)
    except Exception as exc:
        result['errors'].append({'error':str(exc)})
        reason = str(exc).split(':',1)[0]
        if reason not in {'sidecar_missing','sidecar_stale','sidecar_corrupt','ambiguous_scope','geometry_unavailable','unresolved_binding'}:
            reason = 'error'
        return finish(reason)

