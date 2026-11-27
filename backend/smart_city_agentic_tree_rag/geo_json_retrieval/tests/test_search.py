"""Correctness and integration regression checks, independent of model weights."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from smart_city_agentic_tree_rag.geo_json_retrieval import Budget, build_sidecar, search_json_structure
from smart_city_agentic_tree_rag.geo_json_retrieval.sidecar_builder import JSONStream, read_catalog
from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
from smart_city_agentic_tree_rag.tools.registry import ToolRegistry
from smart_city_agentic_tree_rag.agent.main_agent import MainAgent
from smart_city_agentic_tree_rag.evidence.evidence_tree import EvidenceTree


def feature(props, geom=None):
    return {'type':'Feature', 'properties':props, 'geometry':geom}

class SearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name); self.root = self.base/'sidecar'; self.source = self.base/'source.geojson'
        self.objects = [feature({'area':'A','count':2}, {'type':'Point','coordinates':[103.8,1.3]}),
                        feature({'route':'R','count':9}, {'type':'Point','coordinates':[103.801,1.3]}),
                        feature({'area':'A','route':'R','count':5}, {'type':'Point','coordinates':[103.81,1.3]}),
                        feature({'area':'B','route':'S','count':0}, None)]
        self.write(); build_sidecar(self.source,self.root,block_size=1)

    def write(self): self.source.write_text(json.dumps({'type':'FeatureCollection','features':self.objects}))
    def search(self, predicates=None, **kwargs):
        spec = kwargs.pop('spec', {'predicates': predicates or []})
        return search_json_structure(self.source,source_node_id='real-node',root=self.root,spec=spec,**kwargs)

    def test_scope_preservation_and_pruning(self):
        r=self.search([{'path':'/properties/area','op':'eq','value':'A'}, {'path':'/properties/route','op':'exists'}])
        self.assertTrue(r['complete']); self.assertEqual([e['json_pointer'] for e in r['evidence']], ['/features/2'])
        self.assertEqual(r['features_read'],1); self.assertEqual(r['blocks_pruned'],3)

    def test_pointer_roundtrip_all_objects(self):
        r=self.search(); self.assertTrue(r['complete'])
        for e in r['evidence']: self.assertEqual(e['object'],self.objects[e['feature_index']])

    def test_numeric_filter_oracle(self):
        r=self.search([{'path':'/properties/count','op':'gt','value':3}])
        self.assertEqual([e['feature_index'] for e in r['evidence']],[1,2])

    def test_limit_marks_incomplete(self):
        r=self.search(budget=Budget(limit=1)); self.assertFalse(r['complete']); self.assertEqual(r['stop_reason'],'limit')

    def test_exact_last_result_complete(self):
        r=self.search(budget=Budget(limit=4)); self.assertTrue(r['complete'])

    def test_feature_budget(self):
        r=self.search(budget=Budget(max_features=1)); self.assertEqual(r['stop_reason'],'max_features'); self.assertFalse(r['complete'])

    def test_block_budget(self):
        r=self.search(budget=Budget(max_blocks=1)); self.assertEqual(r['stop_reason'],'max_blocks')

    def test_byte_budget(self):
        r=self.search(budget=Budget(max_bytes=1)); self.assertEqual(r['stop_reason'],'max_bytes'); self.assertEqual(r['features_read'],0)

    def test_verified_empty_only_complete(self):
        r=self.search([{'path':'/properties/area','op':'eq','value':'not present'}]); self.assertTrue(r['complete']); self.assertEqual(r['stop_reason'],'verified_empty')

    def test_unresolved_concept(self):
        r=self.search([{'concept':'unbound field','op':'exists'}]); self.assertFalse(r['complete']); self.assertEqual(r['stop_reason'],'unresolved_binding')

    def test_missing_sidecar(self):
        r=search_json_structure(self.source,root=self.base/'absent',spec={'predicates':[]}); self.assertEqual(r['stop_reason'],'sidecar_missing')

    def test_stale_source(self):
        self.objects.append(feature({'new':1})); self.write()
        self.assertEqual(self.search()['stop_reason'],'sidecar_stale')

    def test_corrupt_sidecar(self):
        directory,_,_=read_catalog(self.source,self.root)
        with (directory/'data.blocks').open('ab') as stream: stream.write(b'x')
        self.assertEqual(self.search()['stop_reason'],'sidecar_corrupt')

    def test_gzip_random_access(self):
        source=self.base/'source.geojson.gz'
        with gzip.open(source,'wt') as stream: stream.write(self.source.read_text())
        build_sidecar(source,self.root)
        r=search_json_structure(source,root=self.root,spec={'predicates':[]}); self.assertTrue(r['complete']); self.assertEqual(len(r['evidence']),4)

    def test_unknown_dictionary_not_pruned(self):
        self.objects=[feature({'tag':str(i)}) for i in range(100)]; self.write()
        build_sidecar(self.source,self.root,block_size=100)
        r=self.search([{'path':'/properties/tag','op':'eq','value':'99'}]); self.assertTrue(r['complete']); self.assertEqual(r['evidence'][0]['feature_index'],99)

    def test_boolean_numeric_dictionary(self):
        self.objects=[feature({'tag':True}),feature({'tag':1})]; self.write()
        build_sidecar(self.source,self.root,block_size=100)
        r=self.search([{'path':'/properties/tag','op':'eq','value':1}]); self.assertEqual([e['feature_index'] for e in r['evidence']],[1])

    def test_array_indices_not_pruned(self):
        self.objects=[feature({'values':[{'a':1},{'b':2}]}),feature({'values':[{'a':1,'b':2}]})]; self.write()
        build_sidecar(self.source,self.root)
        r=self.search([{'path':'/properties/values/0/a','op':'exists'}, {'path':'/properties/values/0/b','op':'exists'}])
        self.assertEqual([e['feature_index'] for e in r['evidence']],[1])

    def test_json_scope_is_explicit(self):
        source=self.base/'nested.json'; source.write_text(json.dumps({'items':[{'a':1},{'b':2},{'a':1,'b':2}]}))
        with self.assertRaisesRegex(ValueError,'ambiguous_scope'): build_sidecar(source,self.root)
        build_sidecar(source,self.root,scope_pointer='/items')
        r=search_json_structure(source,root=self.root,scope_pointer='/items',spec={'scope':'same_object','predicates':[{'path':'/a','op':'exists'},{'path':'/b','op':'exists'}]})
        self.assertEqual([e['json_pointer'] for e in r['evidence']],['/items/2'])

    def test_cross_array_element_binding_is_rejected(self):
        self.objects=[feature({'values':[{'a':1},{'b':2}]})]; self.write()
        build_sidecar(self.source,self.root)
        r=self.search([{'path':'/properties/values/0/a','op':'exists'}, {'path':'/properties/values/1/b','op':'exists'}])
        self.assertEqual(r['stop_reason'],'ambiguous_scope'); self.assertFalse(r['complete'])

    def test_shared_catalog_preserves_uploaded_path(self):
        source=self.base/'identical.geojson'; source.write_bytes(self.source.read_bytes())
        build_sidecar(source,self.root)
        r=search_json_structure(source,root=self.root,spec={'predicates':[]})
        self.assertEqual(r['evidence'][0]['source_file'],str(source))

    def test_malformed_source_never_published(self):
        source=self.base/'broken.geojson'; source.write_text('{"type":"FeatureCollection","features":[{"type":"Feature"},]}')
        from smart_city_agentic_tree_rag.geo_json_retrieval.sidecar_builder import checksum
        with self.assertRaises(ValueError): build_sidecar(source,self.root)
        self.assertFalse((self.root/'files'/checksum(source)).exists())

    def test_geometry_intersection(self):
        region={'type':'Polygon','coordinates':[[[103.799,1.299],[103.802,1.299],[103.802,1.301],[103.799,1.301],[103.799,1.299]]]}
        ref=self.base/'region.json'; ref.write_text(json.dumps(region))
        r=self.search(spec={'predicates':[{'path':'/geometry','op':'exists','expected_type':'object'}],
                            'geometry_predicate':{'op':'within','geometry':region,'source':{'path':str(ref),'json_pointer':''}}})
        self.assertTrue(r['complete']); self.assertEqual([e['feature_index'] for e in r['evidence']],[0,1])

    def test_meter_distance(self):
        point=self.objects[0]['geometry']; ref=self.base/'point.json'; ref.write_text(json.dumps(point))
        r=self.search(spec={'predicates':[{'path':'/geometry','op':'exists','expected_type':'object'}],
                            'geometry_predicate':{'op':'distance','geometry':point,'max_meters':200,'source':{'path':str(ref),'json_pointer':''}}})
        self.assertTrue(r['complete']); self.assertEqual([e['feature_index'] for e in r['evidence']],[0,1])
        self.assertGreater(r['evidence'][1]['geometry_verification']['distance_meters'],100)

    def test_reference_provenance_required(self):
        point=self.objects[0]['geometry']; ref=self.base/'wrong.json'; ref.write_text('{}')
        r=self.search(spec={'predicates':[], 'geometry_predicate':{'op':'intersects','geometry':point,'source':{'path':str(ref),'json_pointer':''}}})
        self.assertEqual(r['stop_reason'],'geometry_unavailable'); self.assertFalse(r['complete'])

    def test_disabled_tool_equivalent(self):
        # Valid sample keeps the old baseline path under test.
        source=self.base/'valid.geojson'; source.write_text(json.dumps({'type':'FeatureCollection','features':self.objects[:3]}))
        ptr={'path':str(source),'type':'geojson'}
        tool=GeoTool(lazy_enabled=False)
        with self.assertRaisesRegex(ValueError,'could not identify a configured spatial operation'):
            tool.execute('geometry types','', [ptr])

    def test_main_agent_and_evidence_adapter(self):
        ast={'predicates':[{'path':'/properties/route','op':'eq','value':'R'}]}
        class Compiler:
            def invoke(self,prompt): return SimpleNamespace(content=json.dumps(ast))
        registry=ToolRegistry(); registry.register(GeoTool(lazy_enabled=True,sidecar_root=self.root))
        result=MainAgent(registry,Compiler()).execute_tool('Find route R',{'query':'Find route R','expected_tool':'geo'},
                {'retrieved_sources':[{'node_id':'description-123','pointers':[{'path':str(self.source),'type':'geojson'}]}]})
        self.assertTrue(result['complete']); self.assertEqual(len(result['tool_result']['feature_evidence']),2)
        self.assertEqual(result['tool_result']['feature_evidence'][0]['source_node_id'],'description-123')
        evidence=EvidenceTree(); eid=evidence.add_tool_evidence('query-1','geo',result['tool_result'],['description-123'])
        self.assertTrue(evidence.nodes[eid].metadata['complete'])
        self.assertIn('/features/1',result['summary'])
        self.assertIn('103.801',result['summary'])

    def test_invalid_geometry_is_not_verified_empty(self):
        ref=self.base/'reference.json'; ref.write_text(json.dumps(self.objects[0]['geometry']))
        r=self.search(spec={'geometry_predicate':{'op':'intersects','geometry':self.objects[0]['geometry'],'source':{'path':str(ref),'json_pointer':''}}})
        self.assertFalse(r['complete']); self.assertEqual(r['stop_reason'],'geometry_unavailable')

    def test_timeout(self):
        import time
        class SlowCompiler:
            def invoke(self,prompt): time.sleep(.01); return SimpleNamespace(content='{"predicates":[]}')
        r=search_json_structure(self.source,root=self.root,llm=SlowCompiler(),query='objects',budget=Budget(timeout_ms=1))
        self.assertFalse(r['complete']); self.assertEqual(r['stop_reason'],'timeout_ms')

    def test_stream_handles_chunk_boundaries(self):
        from io import StringIO
        class TinyStream(StringIO):
            def read(self,size=-1): return super().read(7)
        p=JSONStream(TinyStream('[123456789, {"中文":"escaped \\\" quote"}, -123.123e4]'))
        self.assertEqual(list(p.array()),[123456789, {'中文':'escaped " quote'}, -1231230.0])

if __name__ == '__main__': unittest.main()

