"""Check all pointer/offset roundtrips without writing to the original source."""
import json
from .sidecar_builder import read_catalog,iter_objects

def verify_sidecar(source,root,scope_pointer=None):
    directory,manifest,_=read_catalog(source,root,scope_pointer)
    count=0;metadata={}
    original=iter(iter_objects(source,metadata,scope_pointer))
    with (directory/'data.blocks').open('rb') as data,(directory/'blocks.jsonl').open() as blocks:
        for line in blocks:
            block=json.loads(line)
            for entry in block['entries']:
                pointer,obj=next(original)
                data.seek(entry['offset']);decoded=json.loads(data.read(entry['length']))
                if pointer!=entry['json_pointer'] or obj!=decoded:raise ValueError(f'Pointer roundtrip mismatch at {pointer}')
                count+=1
    try:next(original)
    except StopIteration:pass
    else:raise ValueError('Missing sidecar objects')
    if count!=manifest['feature_count']:raise ValueError('Feature count mismatch')
    return {'source_file':str(source),'source_sha256':manifest['source_sha256'],
            'objects_verified':count,'all_pointers_roundtrip':True}

if __name__=='__main__':
    import argparse
    from .config import sidecar_root
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--root',default=str(sidecar_root()));p.add_argument('--scope-pointer')
    args=p.parse_args();print(json.dumps(verify_sidecar(args.source,args.root,args.scope_pointer),ensure_ascii=False,indent=2))

