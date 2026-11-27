"""Streaming GeoJSON to an immutable random-access sidecar. Sources are read-only."""
from pathlib import Path
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
import shutil
import tempfile
from .schema_catalog import summarize, lookup, MISSING

VERSION = 1

def checksum(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

class JSONStream:
    """Incremental strict JSON decoder, holding at most one decoded Feature."""
    def __init__(self, stream):
        self.stream, self.buffer, self.position, self.eof = stream, '', 0, False
        self.decoder = json.JSONDecoder()

    def fill(self):
        self.buffer = self.buffer[self.position:]
        self.position = 0
        chunk = self.stream.read(65536)
        self.buffer += chunk
        self.eof = not chunk

    def peek(self):
        while True:
            while self.position < len(self.buffer) and self.buffer[self.position].isspace(): self.position += 1
            if self.position < len(self.buffer): return self.buffer[self.position]
            if self.eof: return ''
            self.fill()

    def take(self, char):
        if self.peek() != char: raise ValueError(f'Expected {char!r} in JSON')
        self.position += 1

    def value(self):
        self.peek()
        while True:
            try:
                result, end = self.decoder.raw_decode(self.buffer, self.position)
                # A scalar number at a chunk boundary may not be complete yet.
                if end == len(self.buffer) and not self.eof:
                    self.fill(); continue
                if (isinstance(result,(int,float)) and not isinstance(result,bool)
                        and end<len(self.buffer) and self.buffer[end] in '.eE+-0123456789' and not self.eof):
                    self.fill();continue
                self.position = end
                return result
            except json.JSONDecodeError:
                if self.eof: raise
                self.fill()

    def array(self):
        self.take('[')
        if self.peek() == ']': self.take(']'); return
        while True:
            yield self.value()
            if self.peek() == ']': self.take(']'); return
            self.take(',')

    def skip(self):
        """Consume non-selected containers without materializing their arrays."""
        token=self.peek()
        if token=='[':
            self.take('[')
            if self.peek()!=']':
                while True:
                    self.skip()
                    if self.peek()==']':break
                    self.take(',')
            self.take(']')
        elif token=='{':
            self.take('{');seen=set()
            if self.peek()!='}':
                while True:
                    key=self.value()
                    if not isinstance(key,str) or key in seen:raise ValueError('Invalid or duplicate JSON key')
                    seen.add(key);self.take(':');self.skip()
                    if self.peek()=='}':break
                    self.take(',')
            self.take('}')
        else:self.value()

    def selected_scope(self,parts,prefix=''):
        from .schema_catalog import escape
        if not parts:
            if self.peek()=='[':
                for i,obj in enumerate(self.array()):yield f'{prefix}/{i}',obj
            elif self.peek()=='{':yield prefix,self.value()
            else:raise ValueError('ambiguous_scope: selected scope must be an object or array of objects')
            return
        found=False
        if self.peek()=='{':
            self.take('{');seen=set()
            if self.peek()!='}':
                while True:
                    key=self.value()
                    if not isinstance(key,str) or key in seen:raise ValueError('Invalid or duplicate JSON key')
                    seen.add(key);self.take(':')
                    if key==parts[0]:
                        found=True;yield from self.selected_scope(parts[1:],prefix+'/'+escape(key))
                    else:self.skip()
                    if self.peek()=='}':break
                    self.take(',')
            self.take('}')
        elif self.peek()=='[' and parts[0].isdigit():
            self.take('[');index=0
            if self.peek()!=']':
                while True:
                    if index==int(parts[0]):
                        found=True;yield from self.selected_scope(parts[1:],prefix+'/'+str(index))
                    else:self.skip()
                    index+=1
                    if self.peek()==']':break
                    self.take(',')
            self.take(']')
        else:self.skip()
        if not found:raise ValueError('ambiguous_scope: scope pointer was not found')

def iter_objects(path, metadata, scope_pointer=None):
    opener = gzip.open if str(path).lower().endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        if str(path).lower().removesuffix('.gz').endswith(('.jsonl', '.ndjson')):
            metadata['scope'] = 'jsonl_object'
            for i, line in enumerate(stream):
                if line.strip(): yield f'/lines/{i}', json.loads(line)
            return
        parser = JSONStream(stream)
        if scope_pointer is not None:
            if not isinstance(scope_pointer,str) or (scope_pointer and not scope_pointer.startswith('/')):
                raise ValueError('ambiguous_scope: scope_pointer must be a JSON Pointer')
            parts=[p.replace('~1','/').replace('~0','~') for p in scope_pointer[1:].split('/')] if scope_pointer else []
            metadata['scope']=scope_pointer or 'root_object'
            yield from parser.selected_scope(parts)
            if parser.peek(): raise ValueError('Trailing JSON content')
            return
        if parser.peek() == '[':
            metadata['scope'] = 'root_array'
            for i, obj in enumerate(parser.array()): yield f'/{i}', obj
            if parser.peek(): raise ValueError('Trailing JSON content')
            return
        parser.take('{')
        seen, had_features = set(), False
        if parser.peek() != '}':
            while True:
                key = parser.value()
                if not isinstance(key, str) or key in seen: raise ValueError('Invalid or duplicate root key')
                seen.add(key); parser.take(':')
                if key == 'features':
                    had_features = True; metadata['scope'] = 'same_feature'
                    for i, obj in enumerate(parser.array()):
                        if not isinstance(obj, dict) or obj.get('type') != 'Feature': raise ValueError('Invalid GeoJSON Feature')
                        yield f'/features/{i}', obj
                else:
                    metadata[key] = parser.value()
                if parser.peek() == '}': break
                parser.take(',')
        parser.take('}')
        if parser.peek(): raise ValueError('Trailing JSON content')
        if had_features:
            if metadata.get('type') != 'FeatureCollection': raise ValueError('Expected FeatureCollection')
            metadata['scope']='same_feature'
        elif metadata.get('type') == 'Feature':
            original=dict(metadata)
            metadata['scope'] = 'same_feature'
            yield '', original
        else:
            raise ValueError('ambiguous_scope: ordinary JSON requires an explicit array scope_pointer')

def build_sidecar(source, root, block_size=128, scope_pointer=None):
    source, root = Path(source).resolve(), Path(root).resolve()
    if not isinstance(block_size, int) or block_size < 1: raise ValueError('block_size must be positive')
    root.mkdir(parents=True, exist_ok=True)
    try:
        with (root/'manifest.json').open('x') as stream:
            json.dump({'format_version':VERSION,'addressing':'source_sha256 plus optional array scope hash',
                       'layout':'files/<key>/{manifest.json,schema_catalog.json,blocks.jsonl,data.blocks}',
                       'feature_offsets':'offset and length in blocks.jsonl'}, stream, indent=2)
    except FileExistsError:
        if json.loads((root/'manifest.json').read_text()).get('format_version') != VERSION:
            raise ValueError('Incompatible sidecar root version')
    digest = checksum(source)
    # Distinct explicit ordinary-JSON scopes need distinct catalogs.
    key = digest if scope_pointer is None else digest + '-' + hashlib.sha256(scope_pointer.encode()).hexdigest()[:16]
    destination = root / 'files' / key
    if destination.exists():
        read_catalog(source, root, scope_pointer)
        return destination
    (root / 'files').mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.building-', dir=root / 'files'))
    metadata, catalog, pending, entries = {}, {}, [], []
    count, block_id = 0, 0
    try:
        with (temporary/'data.blocks').open('wb') as data, (temporary/'blocks.jsonl').open('w') as blocks:
            def flush():
                nonlocal block_id
                summary = summarize(pending)
                summary.update({'block_id': block_id, 'entries': list(entries), 'bytes': sum(e['length'] for e in entries)})
                blocks.write(json.dumps(summary, ensure_ascii=False, allow_nan=False) + '\n')
                for field, info in summary['fields'].items():
                    types = catalog.setdefault(field, set()); types.update(info['types'])
                pending.clear(); entries.clear(); block_id += 1
            for pointer, obj in iter_objects(source, metadata, scope_pointer):
                if not isinstance(obj, dict): raise ValueError('ambiguous_scope: each scope must be an object')
                payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n'
                entries.append({'feature_index': count, 'json_pointer': pointer, 'offset': data.tell(), 'length': len(payload)})
                data.write(payload); pending.append(obj); count += 1
                if len(pending) >= block_size: flush()
            if pending: flush()
        if checksum(source) != digest: raise ValueError('source_changed_during_build')
        (temporary/'schema_catalog.json').write_text(json.dumps({k: sorted(v) for k,v in catalog.items()}, ensure_ascii=False))
        manifest = {'version': VERSION, 'source_sha256': digest, 'source_path': str(source), 'feature_count': count,
                    'block_count': block_id, 'block_size': block_size, 'scope': metadata.get('scope'),
                    'scope_pointer': scope_pointer, 'crs': metadata.get('crs'), 'built_at': datetime.now(timezone.utc).isoformat(),
                    'validation': 'all objects strictly decoded; source hash checked before/after',
                    'artifacts': {name: checksum(temporary/name) for name in ['data.blocks', 'blocks.jsonl', 'schema_catalog.json']}}
        (temporary/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        # Atomic directory publication; no overwrite of an existing catalog.
        try: os.rename(temporary, destination)
        except OSError:
            if not destination.exists(): raise
            shutil.rmtree(temporary)
        return destination
    except BaseException:
        if temporary.exists(): shutil.rmtree(temporary)
        raise

def read_catalog(source, root, scope_pointer=None, verify_data=True):
    digest = checksum(source)
    key = digest if scope_pointer is None else digest + '-' + hashlib.sha256(scope_pointer.encode()).hexdigest()[:16]
    directory = Path(root) / 'files' / key
    if not directory.exists():
        # Hash-based addressing prevents using stale copies. Identify stale provenance explicitly.
        for path in (Path(root)/'files').glob('*/manifest.json'):
            manifest = json.loads(path.read_text())
            if manifest.get('source_path') == str(Path(source).resolve()) and manifest.get('scope_pointer') == scope_pointer:
                raise ValueError('sidecar_stale')
        raise FileNotFoundError('sidecar_missing')
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('source_sha256') != digest or manifest.get('version') != VERSION: raise ValueError('sidecar_stale')
    for name, expected in manifest['artifacts'].items():
        if name == 'data.blocks' and not verify_data: continue
        if checksum(directory/name) != expected: raise ValueError('sidecar_corrupt')
    # Byte-identical uploads share the catalog, but evidence cites this request's actual source.
    return directory, {**manifest, 'source_path': str(Path(source).resolve())}, json.loads((directory/'schema_catalog.json').read_text())

def discover_scope(source,root):
    """Resolve only one available source-version scope; never guess among siblings."""
    digest=checksum(source)
    if (Path(root)/'files'/digest/'manifest.json').exists():return None
    scopes=[]
    for path in (Path(root)/'files').glob(digest+'-*/manifest.json'):
        manifest=json.loads(path.read_text())
        if manifest.get('source_sha256')==digest:scopes.append(manifest.get('scope_pointer'))
    if len(scopes)==1:return scopes[0]
    if len(scopes)>1:raise ValueError('ambiguous_scope: multiple scopes require an explicit Pointer scope')
    return None

if __name__ == '__main__':
    import argparse
    from .config import sidecar_root
    p = argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--root', default=str(sidecar_root()))
    p.add_argument('--block-size', type=int, default=128); p.add_argument('--scope-pointer')
    args = p.parse_args()
    print(build_sidecar(args.source, args.root, args.block_size, args.scope_pointer))

