import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from smart_city_agentic_tree_rag.geo_json_retrieval import Budget,build_sidecar,search_json_structure
from smart_city_agentic_tree_rag.geo_json_retrieval.verify_sidecar import verify_sidecar
from smart_city_agentic_tree_rag.geo_json_retrieval.sidecar_builder import JSONStream

class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);self.source=self.base/'data.geojson';self.root=self.base/'sidecar'

    def make(self,props):
        features=[{'type':'Feature','properties':p,'geometry':None} for p in props]
        self.source.write_text(json.dumps({'type':'FeatureCollection','features':features}))
        build_sidecar(self.source,self.root,block_size=1);return features

    def run_search(self,spec,**kw):
        return search_json_structure(self.source,root=self.root,spec=spec,**kw)

    def test_all_aliases_preserved_across_schemas(self):
        self.make([{'area':'A'},{'zone':'A'},{'area':'B'}])
        r=self.run_search({'predicates':[{'concept':'service area','candidate_paths':['/properties/area','/properties/zone'],'op':'eq','value':'A'}]})
        self.assertTrue(r['complete']);self.assertEqual([e['feature_index'] for e in r['evidence']],[0,1])
        self.assertEqual(r['evidence'][1]['bindings'][0]['path'],'/properties/zone')

    def test_candidate_bindings_never_join_features(self):
        self.make([{'area':'A'},{'route':'R'}])
        r=self.run_search({'predicates':[{'candidate_paths':['/properties/area','/properties/zone'],'op':'eq','value':'A'},
                                      {'path':'/properties/route','op':'exists'}]})
        self.assertTrue(r['complete']);self.assertEqual(r['evidence'],[])

    def test_low_embedding_rank_does_not_remove_true_path(self):
        self.make([{'area':'A','route':'R'}])
        class Encoder:
            def encode(self,texts):return [[0.,1.] if t.startswith('/properties/area ') else [1.,0.] for t in texts]
        class LLM:
            def invoke(self,prompt):return SimpleNamespace(content='{"bindings":[{"predicate_index":0,"confirmed":true,"paths":["/properties/area"]}]}')
        r=self.run_search({'predicates':[{'concept':'service area','op':'eq','value':'A'}]},llm=LLM(),embedding_service=Encoder())
        self.assertTrue(r['complete']);self.assertEqual(len(r['evidence']),1)
        self.assertEqual(r['binding_candidates'][0]['ordered_candidates'][-1]['path'],'/properties/area')

    def test_invented_path_rejected(self):
        self.make([{'area':'A'}])
        class LLM:
            def invoke(self,prompt):return SimpleNamespace(content='{"bindings":[{"predicate_index":0,"confirmed":true,"paths":["/fake"]}]}')
        r=self.run_search({'predicates':[{'concept':'area','op':'eq','value':'A'}]},llm=LLM())
        self.assertFalse(r['complete']);self.assertEqual(r['stop_reason'],'error')

    def test_array_alternatives_choose_same_element(self):
        self.make([{'items':[{'a':1},{'b':2}]},{'items':[{'a':1,'b':2}]}])
        r=self.run_search({'predicates':[{'path':'/properties/items/0/a','op':'exists'},
              {'candidate_paths':['/properties/items/1/b','/properties/items/0/b'],'op':'exists'}]})
        self.assertTrue(r['complete']);self.assertEqual([e['feature_index'] for e in r['evidence']],[1])

    def test_array_candidates_with_no_valid_scope_rejected(self):
        self.make([{'items':[{'a':1},{'b':2}]}])
        r=self.run_search({'predicates':[{'path':'/properties/items/0/a','op':'exists'},
              {'candidate_paths':['/properties/items/1/b'],'op':'exists'}]})
        self.assertEqual(r['stop_reason'],'ambiguous_scope')

    def test_streaming_nested_array_scope(self):
        source=self.base/'nested.json';source.write_text(json.dumps({'ignored':list(range(10000)), 'outer':{'records':[{'a':1},{'a':2}]}}))
        build_sidecar(source,self.root,scope_pointer='/outer/records')
        r=search_json_structure(source,root=self.root,scope_pointer='/outer/records',spec={'scope':'same_object','predicates':[]})
        self.assertTrue(r['complete']);self.assertEqual([e['json_pointer'] for e in r['evidence']],['/outer/records/0','/outer/records/1'])
        self.assertEqual(verify_sidecar(source,self.root,'/outer/records')['objects_verified'],2)

    def test_explicit_object_scope(self):
        source=self.base/'object.json';source.write_text('{"container":{"a":1,"b":2},"elsewhere":{"b":3}}')
        build_sidecar(source,self.root,scope_pointer='/container')
        r=search_json_structure(source,root=self.root,scope_pointer='/container',spec={'scope':'same_object','predicates':[]})
        self.assertEqual(r['evidence'][0]['json_pointer'],'/container')
        self.assertEqual(r['evidence'][0]['object'],{'a':1,'b':2})

    def test_escaped_scope_pointer(self):
        source=self.base/'escaped.json';source.write_text('{"a/b":{"~data":[{"x":1}]}}')
        build_sidecar(source,self.root,scope_pointer='/a~1b/~0data')
        r=search_json_structure(source,root=self.root,scope_pointer='/a~1b/~0data',spec={'predicates':[]})
        self.assertEqual(r['evidence'][0]['json_pointer'],'/a~1b/~0data/0')

    def test_exponent_at_chunk_boundary(self):
        from io import StringIO
        class Chunks(StringIO):
            def read(self,n=-1):return super().read(2)
        p=JSONStream(Chunks('[1e-10, 2.3e+12]'))
        self.assertEqual(list(p.array()),[1e-10,2.3e12])

    def test_single_feature_preserves_foreign_scope(self):
        original={'type':'Feature','scope':'original-data','geometry':None,'properties':{'x':1}}
        self.source.write_text(json.dumps(original));build_sidecar(self.source,self.root)
        r=self.run_search({'predicates':[]})
        self.assertEqual(r['evidence'][0]['object'],original)

    def test_cost_frontier_complete_equals_full_scan(self):
        self.make([{'x':1,'large':'x'*500},{'x':1}])
        spec={'predicates':[{'path':'/properties/x','op':'eq','value':1}]}
        a=self.run_search(spec);b=self.run_search(spec,use_summaries=False,frontier_order='physical')
        self.assertEqual(a['evidence'],b['evidence']);self.assertTrue(a['complete'])
        self.assertEqual(a['visit_trace'][0]['block_id'],1)

    def test_remaining_frontier_on_budget_stop(self):
        self.make([{'x':1},{'x':2}])
        r=self.run_search({'predicates':[]},budget=Budget(max_features=1))
        self.assertFalse(r['complete']);self.assertGreater(r['blocks_remaining'],0)
        self.assertEqual(r['failure_kind'],'budget_exhausted')

    def test_unique_root_scope_discovered_by_tool(self):
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        source=self.base/'root.json';source.write_text('{"label":"ABC","count":3}')
        build_sidecar(source,self.root,scope_pointer='')
        tool=GeoTool(lazy_enabled=True,sidecar_root=self.root)
        response=tool.execute('Find ABC','root',[{'path':str(source)}],
            structure_spec={'scope':'same_object','predicates':[{'path':'/label','op':'eq','value':'ABC'}]})
        self.assertTrue(response['complete'])
        self.assertEqual(response['feature_evidence'][0]['json_pointer'],'')
        self.assertIn('ABC',response['summary'])
        self.assertIn('bound_values',response['summary'])

    def test_case_insensitive_entity_lookup_and_verified_empty_status(self):
        self.make([{'Name': 'EUNOS'}])
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        tool=GeoTool(lazy_enabled=True,sidecar_root=self.root)
        pointer={'path':str(self.source)}
        found=tool.execute('Find Eunos','node',[pointer],structure_spec={
            'scope':'same_feature',
            'predicates':[{'path':'/properties/Name','op':'ieq','value':'Eunos'}],
        })
        self.assertEqual(found['status'],'completed')
        self.assertEqual(len(found['feature_evidence']),1)

        missing=tool.execute('Find an absent entity','node',[pointer],structure_spec={
            'scope':'same_feature',
            'predicates':[{'path':'/properties/Name','op':'ieq','value':'Absent'}],
        })
        self.assertTrue(missing['complete'])
        self.assertEqual(missing['status'],'no_match')

    def test_geo_entity_lookup_uses_user_request_not_branch_metadata(self):
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        features=[{'properties':{'Name':'EUNOS'},'geometry':{'type':'Point','coordinates':[103.9,1.32]}}]
        original='Which planning area polygon contains Eunos MRT station? Determine it by retrieving the station point and checking it against the Singapore planning area boundaries.'
        branch='Retrieve the geographic coordinates of Eunos MRT station from the Singapore 2019 master plan rail station name layer GeoJSON.'
        matches=GeoTool._feature_lookup(features,branch,entity_query=original)
        self.assertEqual(len(matches),1)
        self.assertTrue(GeoTool._requests_geometry_layer(
            'Retrieve the Singapore Master Plan 2019 Planning Area Boundary (No Sea) GeoJSON polygons.'
        ))
        trace=[]
        pointers=[
            {'path':'/data/MasterPlan2019PlanningAreaBoundaryNoSea.geojson'},
            {'path':'/data/MasterPlan2019SubzoneBoundaryNoSea.geojson'},
            {'path':'/data/MasterPlan2019BuildingLayer.geojson'},
        ]
        selected=GeoTool._select_geometry_layer_pointers(
            'Retrieve the Singapore Master Plan 2019 Planning Area Boundary (No Sea) GeoJSON polygons.',
            pointers,trace,
        )
        self.assertEqual([item['path'] for item in selected],[pointers[0]['path']])

    def test_kml_description_attributes_keep_the_first_field_name(self):
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        feature={'properties':{'Name':'kml_53','Description':(
            '<center><table><tr><th colspan="2"><em>Attributes</em></th></tr>'
            '<tr><th>PLN_AREA_N</th><td>GEYLANG</td></tr></table></center>'
        )}}
        properties=GeoTool._expanded_properties(feature)
        self.assertEqual(properties['PLN_AREA_N'],'GEYLANG')
        summary=GeoTool._summarize_results([{'file':'planning.geojson','result':{
            'operation':'point_in_polygon','point':{'longitude':1,'latitude':2},
            'matches':[{'properties':properties}],
        }}],'')
        self.assertIn('GEYLANG',summary)

    def test_spatial_lookup_prefers_stable_feature_identity_over_label_point(self):
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        from shapely.geometry import Polygon, mapping
        features=[
            {'type':'Feature','properties':{'Name':'EUNOS','FEATUREID':-1},
             'geometry':{'type':'Point','coordinates':[103.9030,1.3196]}},
            {'type':'Feature','properties':{'name':'EUNOS MRT STATION','stop_id':'EW7'},
             'geometry':{'type':'Point','coordinates':[103.90325,1.31978]}},
            {'type':'Feature','properties':{'Name':'TEST'},
             'geometry':mapping(Polygon([(103.90,1.31),(103.91,1.31),(103.91,1.33),(103.90,1.33)]))},
        ]
        context={'original_request':'Which planning area polygon contains Eunos MRT station?'}
        result=GeoTool._point_in_polygon(features,'point in polygon',context,[])
        self.assertEqual(result['point']['longitude'],103.90325)
        self.assertEqual(result['point']['properties']['stop_id'],'EW7')

    def test_spatial_operation_uses_direct_parent_polygon_layer_only(self):
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        from shapely.geometry import Polygon, mapping
        correct=mapping(Polygon([(103.89,1.30),(103.92,1.30),(103.92,1.34),(103.89,1.34)]))
        unrelated=mapping(Polygon([(103.89,1.30),(103.92,1.30),(103.92,1.34),(103.89,1.34)]))
        context={
            'original_request':'Which planning area polygon contains Eunos MRT station?',
            'parent_result':{'data':[{'result':{'feature_matches':[{
                'properties':{'PLN_AREA_N':'GEYLANG'},'geometry':correct,
            }]}}]},
            'ancestor_results':[{'result':{'data':[{'result':{'feature_matches':[{
                'properties':{'Name':'WRONG_STATION_FOOTPRINT'},'geometry':unrelated,
            }]}}]}}],
        }
        point={'type':'Feature','properties':{'name':'EUNOS MRT STATION','stop_id':'EW7'},
               'geometry':{'type':'Point','coordinates':[103.90325,1.31978]}}
        result=GeoTool._point_in_polygon([point], 'point in polygon', context, [])
        self.assertEqual(result['matches'][0]['properties']['PLN_AREA_N'],'GEYLANG')

    def test_multiple_scopes_require_explicit_pointer(self):
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        source=self.base/'scopes.json';source.write_text('{"a":[{"x":1}],"b":[{"x":2}]}')
        for scope in ['/a','/b']:build_sidecar(source,self.root,scope_pointer=scope)
        tool=GeoTool(lazy_enabled=True,sidecar_root=self.root)
        with self.assertRaisesRegex(RuntimeError,'ambiguous_scope'):
            tool.search_json_structure('', 'node',{'path':str(source)},spec={'predicates':[]})
        explicit=tool.search_json_structure('', 'node',{'path':str(source),'scope_pointer':'/b'},spec={'predicates':[]})
        self.assertTrue(explicit['complete']);self.assertEqual(explicit['evidence'][0]['object'],{'x':2})

    def test_json_tool_selection_requires_configured_llm(self):
        from smart_city_agentic_tree_rag.agent.main_agent import MainAgent
        from smart_city_agentic_tree_rag.tools.registry import ToolRegistry
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        class LLM:
            def invoke(self,prompt,**kwargs):return SimpleNamespace(content='{"tool":"geo"}')
        registry=ToolRegistry();tool=GeoTool(lazy_enabled=False,sidecar_root=self.root);registry.register(tool)
        agent=MainAgent(registry,LLM())
        sources=[{'pointers':[{'type':'json','path':'example.json'}]}]
        self.assertEqual(agent._select_tool('read fields',{},sources),'geo')
        tool.lazy_enabled=True
        self.assertEqual(agent._select_tool('read fields',{},sources),'geo')

    def test_tool_prompt_exposes_structure_operation_only_when_enabled(self):
        from smart_city_agentic_tree_rag.agent.main_agent import MainAgent
        from smart_city_agentic_tree_rag.tools.registry import ToolRegistry
        from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
        class LLM:
            def invoke(self,prompt,**kwargs):self.prompt=prompt;return SimpleNamespace(content='{"tool":"geo"}')
        registry=ToolRegistry();tool=GeoTool(lazy_enabled=False,sidecar_root=self.root);registry.register(tool)
        llm=LLM();agent=MainAgent(registry,llm);sources=[{'pointers':[{'type':'geojson','path':'example.geojson'}]}]
        agent._select_tool('read fields',{},sources);self.assertNotIn('geo also reads exact fields',llm.prompt)
        tool.lazy_enabled=True;agent._select_tool('read fields',{},sources)
        self.assertIn('geo also reads exact fields',llm.prompt)

if __name__=='__main__':unittest.main()

