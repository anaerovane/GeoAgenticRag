"""Validated contract for the existing GeoTool operation (no extra query route)."""
from pydantic import BaseModel,Field,ConfigDict
from .config import Budget

class JSONStructureSearchRequest(BaseModel):
    query:str
    source_node_id:str
    pointer:dict
    limit:int=Field(default=20,strict=True,gt=0)
    max_blocks:int=Field(default=128,strict=True,gt=0)
    max_features:int=Field(default=10000,strict=True,gt=0)
    max_bytes:int=Field(default=64*1024*1024,strict=True,gt=0)
    timeout_ms:int=Field(default=15000,strict=True,gt=0)

    def budget(self):
        return Budget(**{name:getattr(self,name) for name in Budget.__dataclass_fields__})

class JSONStructureSearchResponse(BaseModel):
    model_config=ConfigDict(extra='allow')
    source_node_id:str
    evidence:list[dict]
    complete:bool
    stop_reason:str|None
    blocks_read:int
    features_read:int
    bytes_read:int
    unresolved_bindings:list[str]

