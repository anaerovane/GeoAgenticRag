# Adapter implementation scope

The HTTP adapters provide a common request and response envelope while retaining each method's real implementation and resource requirements. A shared route does not imply that all methods implement the same retrieval or answer-generation behavior.

| Adapter | Implemented behavior in this package | External resources needed for execution |
| --- | --- | --- |
| BM25 | Lexical ranking over configured records. | Structured-record source. |
| DPR | Dual-encoder scoring over configured records. | Encoder/tokenizer files supplied by the deployment. |
| GeoAgenticRAG | The included local demand-parsing and reranking adaptation. | Structured records, JEV endpoint, reranker endpoint. |
| GeoGraphRAG | Workflow generation using an S-GMKG graph and schema index. | Graph/index files and JEV endpoint. |
| GeoQA2 | Relation detection and optional SPARQL/answer modes. | Java classpath; Qanary/YAGO services for the modes that use them. |
| MapQA-OSM | Category and spatial candidate retrieval against OSM data. | Configured PostGIS/OSM tables or an equivalent data capability. |
| QTroute | Forwards a request to the QTroute query-tree backend. | Running QTroute backend with the requested dataset loaded. |
| Random | Seeded random ranking over the provided candidate set. | Structured-record source. |
| SpatialRAG | Structured spatial/semantic retrieval and optional model-assisted query/answer flow. | PostGIS data, embedding weights, and model service where required. |

The GeoAgenticRAG adapter is a local adaptation; this package does not claim that it reproduces the paper's full multi-agent GIS system. Method assets, datasets, model weights, and benchmark outputs are excluded from this repository and must be provisioned separately.
