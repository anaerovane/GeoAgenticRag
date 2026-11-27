"""Read-only primary-database sample evaluation, with independent full-scan gold."""
import json
import sqlite3
import time
from pathlib import Path
from dataclasses import asdict
from . import Budget, build_sidecar, search_json_structure
from .config import sidecar_root
from .sidecar_builder import checksum

DATA_ROOT = Path(__file__).resolve().parents[2] / 'UrbanDataNode'

def run(output, root=None):
    root = Path(root or sidecar_root()); output = Path(output); output.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(f'file:{DATA_ROOT / "description_tree.db"}?mode=ro',uri=True) as c:
        integrity = c.execute('PRAGMA integrity_check').fetchone()[0]
        counts = {t:c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['description_nodes','tree_edges']}
        rows = c.execute("SELECT node_id,source_file,pointers FROM description_nodes WHERE modality='geo'").fetchall()
    selected=[]
    for suffix in ['mrt_stations.geojson','bus_stop_volumes.geojson','SupermarketsGEOJSON.geojson','MasterPlan2019PlanningAreaBoundaryNoSea.geojson']:
        selected.append(next(row for row in rows if row[1].endswith(suffix)))
    budget=Budget(limit=100000,max_blocks=100000,max_features=100000,max_bytes=256*1024*1024,timeout_ms=60000)
    builds, reports = [], []
    for node_id,source,pointers in selected:
        before=checksum(source); started=time.monotonic(); directory=build_sidecar(source,root,block_size=32)
        builds.append({'source_node_id':node_id,'source':source,'source_sha256':before,'build_or_reuse_ms':round((time.monotonic()-started)*1000,3),
                       'sidecar':str(directory),'bytes':sum(p.stat().st_size for p in directory.iterdir())})
        features=json.loads(Path(source).read_text())['features']
        cases=[('all_scope_roundtrip',{'predicates':[]},list(range(len(features))))]
        first=features[0]['properties']
        key='name' if 'name' in first else 'BUS_STOP_N' if 'BUS_STOP_N' in first else 'Name'
        value=first[key]
        cases.append(('exact_actual_field',{'predicates':[{'path':'/properties/'+key,'op':'eq','value':value}]},
                      [i for i,f in enumerate(features) if f.get('properties',{}).get(key)==value]))
        if 'TAPIN_WD' in first:
            cases.append(('numeric_gt',{'predicates':[{'path':'/properties/TAPIN_WD','op':'gt','value':10000}]},
                          [i for i,f in enumerate(features) if isinstance(f.get('properties',{}).get('TAPIN_WD'),(int,float)) and f['properties']['TAPIN_WD']>10000]))
        if 'Description' in first:
            token='BEDOK' if 'PlanningArea' in source else 'PUNGGOL'
            cases.append(('raw_html_contains',{'predicates':[{'path':'/properties/Description','op':'contains','value':token}]},
                          [i for i,f in enumerate(features) if token in f.get('properties',{}).get('Description','')]))
        for name,spec,gold in cases:
            result=search_json_structure(source,source_node_id=node_id,root=root,spec=spec,budget=budget)
            ids=[e['feature_index'] for e in result['evidence']]
            correct=result['complete'] and ids==gold and all(e['object']==features[e['feature_index']] for e in result['evidence'])
            report={k:v for k,v in result.items() if k!='evidence'}
            report.update({'case':name,'source':source,'gold_indices':gold,'actual_indices':ids,'passed':correct,
                           'gold_count':len(gold),'actual_count':len(ids)})
            reports.append(report)
            if name=='exact_actual_field':
                (output/(Path(source).stem+'_example.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
            if not correct: raise AssertionError(f'{source}: {name} disagrees with full-scan oracle')
        if 'name' in first:
            from pyproj import Geod
            reference=features[0]['geometry']; ref={'path':source,'json_pointer':'/features/0/geometry','sha256':before}
            spec={'predicates':[], 'geometry_predicate':{'op':'distance','geometry':reference,'max_meters':1000,'source':ref}}
            geod=Geod(ellps='WGS84'); a=reference['coordinates']
            gold=[i for i,f in enumerate(features) if geod.inv(a[0],a[1],*f['geometry']['coordinates'][:2])[2]<=1000]
            result=search_json_structure(source,source_node_id=node_id,root=root,spec=spec,budget=budget)
            actual=[e['feature_index'] for e in result['evidence']]
            passed=result['complete'] and actual==gold
            reports.append({**{k:v for k,v in result.items() if k!='evidence'},'case':'geodesic_1000m','source':source,
                            'gold_indices':gold,'actual_indices':actual,'gold_count':len(gold),'actual_count':len(actual),'passed':passed})
            (output/'geometry_example.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
            if not passed: raise AssertionError('geodesic oracle mismatch')
        if checksum(source)!=before: raise AssertionError('Source changed')
    # Validate protected original tree and both original index sets against pre-change manifest.
    backup=sorted((DATA_ROOT/'backups').glob('pre_json_lazy_*'))[-1]
    frozen=json.loads((backup/'manifest.json').read_text())
    frozen=frozen.get('protected_data',frozen)
    protected={p:checksum(DATA_ROOT/p)==(v if isinstance(v,str) else v['sha256']) for p,v in frozen.items()}
    if not all(protected.values()): raise AssertionError('Protected original tree/index hash differs from backup')
    result={'database_integrity':integrity,'database_counts':counts,'builds':builds,'queries':reports,
            'passed':sum(r['passed'] for r in reports),'total':len(reports),'protected_original_hashes':protected,
            'all_protected_unchanged':all(protected.values()),'backup':str(backup),
            'boundary':'Explicit ASTs test structure/geometry execution. No live LLM, initial vector recall, or whole-service latency is asserted.'}
    (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:result[k] for k in ['database_integrity','database_counts','passed','total','all_protected_unchanged']},indent=2))
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--root')
    args=p.parse_args();run(args.output,args.root)

