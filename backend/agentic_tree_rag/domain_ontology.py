"""Domain class/property proposals, explicitly linked to description-tree paths."""
from __future__ import annotations

import json
from jsonschema import validate

STANDARD = {
    "geo:Feature": "http://www.opengis.net/ont/geosparql#Feature",
    "geo:Geometry": "http://www.opengis.net/ont/geosparql#Geometry",
    "skos:Concept": "http://www.w3.org/2004/02/skos/core#Concept",
    "xsd:string": "http://www.w3.org/2001/XMLSchema#string",
    "xsd:double": "http://www.w3.org/2001/XMLSchema#double",
    "rdfs:Literal": "http://www.w3.org/2000/01/rdf-schema#Literal",
}
STANDARD.update({value: value for value in list(STANDARD.values())})
PROPERTIES = {
    "geo:hasGeometry": "http://www.opengis.net/ont/geosparql#hasGeometry",
    "geo:sfWithin": "http://www.opengis.net/ont/geosparql#sfWithin",
    "geo:sfContains": "http://www.opengis.net/ont/geosparql#sfContains",
    "geo:sfIntersects": "http://www.opengis.net/ont/geosparql#sfIntersects",
    "rdfs:label": "http://www.w3.org/2000/01/rdf-schema#label",
    "rdf:type": "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    "wgs84:lat": "http://www.w3.org/2003/01/geo/wgs84_pos#lat",
    "wgs84:long": "http://www.w3.org/2003/01/geo/wgs84_pos#long",
    "none": None,
}


def domain_schema() -> dict:
    text = {"type": "string", "minLength": 1, "maxLength": 1000}
    strings = {"type": "array", "items": text, "uniqueItems": True}
    evidence_properties = {
        "basis": text, "columns": strings,
        "values": {"type": "array", "items": {"type": "object", "additionalProperties": False,
            "properties": {"column": text, "value": {"type": "string"}}, "required": ["column", "value"]}},
    }
    def obj(properties):
        return {"type": "object", "additionalProperties": False,
                "properties": properties, "required": list(properties)}
    evidence = obj(evidence_properties)
    concept_id = {"type": "string", "pattern": "^c[1-9][0-9]*$"}
    relation_id = {"type": "string", "pattern": "^r[1-9][0-9]*$"}
    standard_classes = [key for key, iri in STANDARD.items() if iri in {
        STANDARD["geo:Feature"], STANDARD["geo:Geometry"], STANDARD["skos:Concept"]}]
    class_ref = {"type": "string", "anyOf": [
        {"enum": standard_classes}, {"pattern": "^c[1-9][0-9]*$"}]}
    concept = obj({"id": {"type": "string", "pattern": "^c[1-9][0-9]*$"},
        "label": text, "definition": text,
        "kind": {"enum": ["source_record", "domain_category", "geometry", "coverage"]},
        "alignment": {"enum": ["none", "geo:Feature", "geo:Geometry", "skos:Concept"]},
        "status": {"enum": ["proposed", "observed_label"]}, "evidence": evidence})
    concept["allOf"] = [{"if": {"properties": {"kind": {"enum": ["source_record", "geometry", "coverage"]}}},
                         "then": {"properties": {"status": {"const": "proposed"}}}}]
    hierarchy = obj({"child": concept_id, "parent": class_ref, "status": {"const": "proposed"}, "evidence": evidence})
    relation = obj({"id": {"type": "string", "pattern": "^r[1-9][0-9]*$"},
        "label": text, "definition": text, "domain": class_ref,
        "range": {"type": "string", "anyOf": [{"enum": list(STANDARD)}, {"pattern": "^c[1-9][0-9]*$"}]},
        "property_kind": {"enum": ["object", "datatype"]},
        "standard_term": {"enum": list(PROPERTIES)}, "status": {"const": "proposed"},
        "requires": {"type": "array", "uniqueItems": True, "items": {"enum": [
            "crs_confirmation", "geometry_materialization", "spatial_evaluation", "category_evidence",
            "category_value_to_class_mapping", "identity_verification"]}},
        "evidence": evidence})
    literal_ranges = [key for key, iri in STANDARD.items() if iri in {
        STANDARD["xsd:string"], STANDARD["xsd:double"], STANDARD["rdfs:Literal"]}]
    relation["allOf"] = [
        {"if": {"properties": {"standard_term": {"enum": ["rdfs:label", "wgs84:lat", "wgs84:long"]}}},
         "then": {"properties": {"property_kind": {"const": "datatype"}, "range": {"enum": literal_ranges}}}},
        {"if": {"properties": {"property_kind": {"const": "datatype"}}},
         "then": {"properties": {"range": {"enum": literal_ranges}}}},
    ]
    binding = obj({"tree_path": {"type": "string", "pattern": r"^root(?:\.[0-9]+)*$"},
                   "concept_ids": {"type": "array", "uniqueItems": True, "items": concept_id},
                   "relation_ids": {"type": "array", "uniqueItems": True, "items": relation_id}, "columns": strings})
    link = obj({"column": text, "concept_id": concept_id, "relation_id": relation_id})
    return obj({
        "coverage": {"const": "partial_proposed_domain_model"},
        "concepts": {"type": "array", "items": concept, "minItems": 1, "maxItems": 32},
        "hierarchy": {"type": "array", "items": hierarchy, "maxItems": 48},
        "relations": {"type": "array", "items": relation, "minItems": 1, "maxItems": 24},
        "field_links": {"type": "array", "items": link},
        "description_bindings": {"type": "array", "items": binding, "minItems": 1},
    })


def domain_rules() -> list[str]:
    return [
        "In ontology.domain_ontology generate actual DOMAIN CLASSES, subclass hierarchy, object/datatype property definitions with domain/range, field_links, and description_bindings IN THE SAME RESPONSE as the tree. A list of Name/Lat/Long alignments alone is insufficient.",
        "Use local concept IDs c1,c2,... and relation IDs r1,r2,...; every reference must resolve locally or to an allowed standard class. Abstract class definitions are proposals, not classifications of source rows. Never generate row individuals, owl:sameAs, inferred entity membership, or executable cross-file joins.",
        "Anchor domain-category leaf classes to exact observed category/vocabulary values in the profile; additional abstract parents may group those anchored classes. For example an observed dentist vocabulary value can support an observed_label concept DentalClinic, with a PROPOSED parent MedicalFacility. Do not produce this example's categories when absent from the profile. A business name is an instance label, not a domain class.",
        "All subclass/property axioms have status=proposed. A concept may use observed_label only when evidence.values cites exact observed category labels; observed_label validates the label's presence, NOT a class hierarchy or membership of an entity. Include actual column names and concrete basis in every evidence object. Values must exactly match profile column values/examples/sample_data. A substring, sentence, or excerpt from a longer text cell is NOT an exact value; cite the entire cell verbatim or leave evidence.values empty. Do not split semicolon labels into unobserved values.",
        "Generic source-record, geometry and coverage concepts MUST have status=proposed. Only domain_category concepts may use observed_label. rdfs:label is a DATATYPE property with literal range xsd:string/rdfs:Literal, never an object property with skos:Concept range. Use declared concept IDs in edges, never their display labels.",
        "For spatial records propose geographic object/geometry relations where relevant. geo:hasGeometry requires crs_confirmation and geometry_materialization; spatial topological relations additionally require spatial_evaluation. These property definitions do not prove that geometries or relations already exist. If a concept vocabulary has no geometry, do not invent geometry evidence.",
        "field_links explicitly connect observed fields to generated concepts/properties. description_bindings connects ontology IDs to paths in YOUR generated tree: root, root.0, root.0.0, etc., using zero-based child positions. Include root and meaningful concept/field branches; never reference nonexistent paths. For a root-only description, bind root only.",
        "Preserve coverage=partial_proposed_domain_model. When observed category labels exist, include at least one category class grounded in a value AND a distinct local abstract parent category class connected by a proposed subclass edge; a field-only model or alignment to skos:Concept alone is insufficient. Do not claim exhaustive coverage. Proposals will be stored in an isolated RDF graph, never automatically asserted as instance facts.",
    ]


def validate_domain(domain: dict, profile: dict, mapping: dict, tree: dict | None = None) -> None:
    validate(domain, domain_schema())
    columns = {col if isinstance(col, str) else col["name"] for col in profile["columns"]}
    observed = {col: set() for col in columns}
    for col in profile["columns"]:
        if isinstance(col, dict):
            for key in ("values", "examples"):
                observed[col["name"]].update(str(value) for value in col.get(key, []) if value is not None)
    for row in profile.get("sample_data", []):
        for col, value in row.items():
            if col in observed and value is not None:
                observed[col].add(str(value))
    concepts = {item["id"]: item for item in domain["concepts"]}
    relations = {item["id"]: item for item in domain["relations"]}
    if len(concepts) != len(domain["concepts"]) or len(relations) != len(domain["relations"]):
        raise ValueError("Domain ontology IDs must be unique.")

    def evidence(item):
        if not set(item["columns"]) <= columns:
            raise ValueError("Domain ontology evidence references an invented column.")
        for value in item["values"]:
            if value["column"] not in columns or value["value"] not in observed[value["column"]]:
                sample_match = next((sample.get(value["column"]) for sample in profile.get("sample_data", [])
                                     if isinstance(sample.get(value["column"]), str)
                                     and value["value"] in sample[value["column"]]), None)
                detail = ("The cited text is only a substring of a sample cell; cite the entire exact cell or omit "
                          "the evidence value." if sample_match is not None else
                          "Use only an exact value/example/sample_data cell from the profile, or omit the value.")
                raise ValueError(
                    "Domain ontology evidence value was not observed in this profile: "
                    f"column={value['column']!r}, value={value['value']!r}. {detail}"
                )

    category_columns = ({mapping["category_column"]} if mapping["category_binding"] == "observed_column"
                        else {field["column"] for field in mapping["field_mappings"] if field["role"] == "label"}
                        if mapping["category_binding"] == "vocabulary_only" else set())
    parents = {edge["parent"] for edge in domain["hierarchy"]}
    for concept in concepts.values():
        evidence(concept["evidence"])
        supported_category = any(value["column"] in category_columns for value in concept["evidence"]["values"])
        if concept["status"] == "observed_label" and (concept["kind"] != "domain_category" or not supported_category):
            raise ValueError("Observed domain class labels require actual category/vocabulary evidence, not entity names.")
        if concept["kind"] == "domain_category" and not supported_category and concept["id"] not in parents:
            raise ValueError("Domain-category leaves must be grounded in observed vocabulary values.")
    adjacency = {key: [] for key in concepts}
    standard_classes = {key for key, iri in STANDARD.items() if iri in {
        STANDARD["geo:Feature"], STANDARD["geo:Geometry"], STANDARD["skos:Concept"]}}
    for edge in domain["hierarchy"]:
        evidence(edge["evidence"])
        if edge["child"] not in concepts or edge["parent"] not in set(concepts) | standard_classes:
            raise ValueError("Domain hierarchy contains an unknown class reference.")
        if edge["parent"] in concepts:
            adjacency[edge["child"]].append(edge["parent"])
    if any(observed[column] for column in category_columns):
        if not any(edge["parent"] in concepts and edge["child"] != edge["parent"]
                   and concepts[edge["child"]]["kind"] == "domain_category"
                   and concepts[edge["parent"]]["kind"] == "domain_category"
                   for edge in domain["hierarchy"]):
            raise ValueError("Observed category vocabularies require a proposed local domain class hierarchy, not field mappings alone.")
    visiting, visited = set(), set()
    def visit(key):
        if key in visiting:
            raise ValueError("Domain subclass hierarchy contains a cycle.")
        if key in visited:
            return
        visiting.add(key)
        for parent in adjacency[key]:
            visit(parent)
        visiting.remove(key)
        visited.add(key)
    for key in concepts:
        visit(key)
    for relation in relations.values():
        evidence(relation["evidence"])
        if relation["domain"] not in set(concepts) | standard_classes:
            raise ValueError("Domain property has an unknown domain class.")
        datatypes = {key for key, iri in STANDARD.items() if iri in {
            STANDARD["xsd:string"], STANDARD["xsd:double"], STANDARD["rdfs:Literal"]}}
        allowed_range = set(concepts) | (datatypes if relation["property_kind"] == "datatype"
                                         else standard_classes)
        if relation["range"] not in allowed_range or (relation["property_kind"] == "datatype" and relation["range"] not in datatypes):
            raise ValueError("Domain property range disagrees with its property kind.")
        if relation["standard_term"].startswith("wgs84:") and "crs_confirmation" not in relation["requires"]:
            raise ValueError("WGS84 domain properties require CRS confirmation.")
        if relation["standard_term"].startswith("geo:"):
            gates = {"crs_confirmation", "geometry_materialization"}
            if relation["standard_term"] != "geo:hasGeometry":
                gates.add("spatial_evaluation")
            if not gates <= set(relation["requires"]):
                raise ValueError("Domain spatial relations need explicit geometry/CRS/evaluation prerequisites.")
    for link in domain["field_links"]:
        if link["column"] not in columns or link["concept_id"] not in concepts or link["relation_id"] not in relations:
            raise ValueError("Domain field link references an unknown field, class or property.")
    bindings = domain["description_bindings"]
    if len({item["tree_path"] for item in bindings}) != len(bindings) or not any(item["tree_path"] == "root" for item in bindings):
        raise ValueError("Domain description bindings need unique paths including root.")
    paths = {"root"}
    if tree is not None:
        def collect(node, path):
            paths.add(path)
            for index, child in enumerate(node["children"]):
                collect(child, f"{path}.{index}")
        collect(tree, "root")
    for item in bindings:
        if not set(item["concept_ids"]) <= set(concepts) or not set(item["relation_ids"]) <= set(relations) or not set(item["columns"]) <= columns:
            raise ValueError("Domain description binding references unknown semantic IDs or fields.")
        if tree is not None and item["tree_path"] not in paths:
            raise ValueError(
                "Domain ontology references a nonexistent description-tree path: "
                f"{item['tree_path']!r}; valid paths include {sorted(paths)[:24]!r}."
            )


def serialize_domain(mapping: dict, source_hash: str) -> str:
    """Export proposed OWL axioms and evidence into distinct named RDF graphs."""
    from rdflib import Dataset, Namespace, URIRef, Literal, BNode
    from rdflib.namespace import RDF, RDFS, OWL
    namespace = Namespace(f"urn:ioc:ontology:{source_hash}:")
    dataset = Dataset()
    proposals = dataset.graph(namespace["proposed"])
    evidence_graph = dataset.graph(namespace["evidence"])
    domain = mapping["domain_ontology"]
    proposals.add((namespace["model"], RDF.type, OWL.Ontology))
    evidence_graph.add((namespace["model"], namespace["coverage"], Literal(domain["coverage"])))
    evidence_graph.add((namespace["model"], namespace["source"], URIRef("urn:sha256:" + source_hash)))
    classes = {item["id"]: namespace["class/" + item["id"]] for item in domain["concepts"]}
    properties = {item["id"]: namespace["property/" + item["id"]] for item in domain["relations"]}
    def resolve(key):
        return classes[key] if key in classes else URIRef(STANDARD[key])
    def annotate(subject, item):
        evidence_graph.add((subject, namespace["status"], Literal(item["status"])))
        evidence_graph.add((subject, namespace["evidence"], Literal(json.dumps(item["evidence"], ensure_ascii=False))))
        evidence_graph.add((subject, namespace["source"], URIRef("urn:sha256:" + source_hash)))
    for item in domain["concepts"]:
        subject = classes[item["id"]]
        proposals.add((subject, RDF.type, OWL.Class))
        proposals.add((subject, RDFS.label, Literal(item["label"])))
        proposals.add((subject, RDFS.comment, Literal(item["definition"])))
        if item["alignment"] != "none":
            evidence_graph.add((subject, namespace["proposedAlignment"], resolve(item["alignment"])))
        annotate(subject, item)
    for index, item in enumerate(domain["hierarchy"]):
        child, parent = resolve(item["child"]), resolve(item["parent"])
        proposals.add((child, RDFS.subClassOf, parent))
        axiom = BNode(f"hierarchy{index}")
        for predicate, value in ((RDF.type, RDF.Statement), (RDF.subject, child), (RDF.predicate, RDFS.subClassOf), (RDF.object, parent)):
            evidence_graph.add((axiom, predicate, value))
        annotate(axiom, item)
    for item in domain["relations"]:
        subject = properties[item["id"]]
        proposals.add((subject, RDF.type, OWL.ObjectProperty if item["property_kind"] == "object" else OWL.DatatypeProperty))
        proposals.add((subject, RDFS.label, Literal(item["label"])))
        proposals.add((subject, RDFS.comment, Literal(item["definition"])))
        proposals.add((subject, RDFS.domain, resolve(item["domain"])))
        proposals.add((subject, RDFS.range, resolve(item["range"])))
        if item["standard_term"] != "none":
            evidence_graph.add((subject, namespace["proposedAlignment"], URIRef(PROPERTIES[item["standard_term"]])))
        evidence_graph.add((subject, namespace["requires"], Literal(json.dumps(item["requires"]))))
        annotate(subject, item)
    for item in domain["description_bindings"]:
        node = namespace["description/" + item["tree_path"]]
        for key in item["concept_ids"]:
            evidence_graph.add((node, namespace["describesConcept"], classes[key]))
        for key in item["relation_ids"]:
            evidence_graph.add((node, namespace["describesRelation"], properties[key]))
    for index, item in enumerate(domain["field_links"]):
        node = namespace[f"fieldLink/{index}"]
        evidence_graph.add((node, namespace["sourceColumn"], Literal(item["column"])))
        evidence_graph.add((node, namespace["concept"], classes[item["concept_id"]]))
        evidence_graph.add((node, namespace["property"], properties[item["relation_id"]]))
    for index, item in enumerate(mapping["field_mappings"]):
        node = namespace[f"fieldMapping/{index}"]
        for predicate, value in (("sourceColumn", item["column"]), ("role", item["role"]),
                                 ("candidateTerm", item["term"]), ("basis", item["basis"]),
                                 ("requires", json.dumps(item["requires"]))):
            evidence_graph.add((node, namespace[predicate], Literal(value)))
    return dataset.serialize(format="trig")
