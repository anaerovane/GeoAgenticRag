"""Grounded domain ontologies and field alignments generated with descriptions.

These are proposed class/property models, never assertions that source rows have inferred types,
verified CRS, cross-file identities, or a working GeoSPARQL endpoint.
"""
from __future__ import annotations

import json

from jsonschema import validate


ROLE_TERMS = {
    "label": ["rdfs:label", "skos:prefLabel"],
    "latitude": ["wgs84:lat"],
    "longitude": ["wgs84:long"],
    "category": ["rdf:type"],
    "identifier": ["dcterms:identifier"],
    "other": ["none"],
}
PREFIXES = {
    "geo": "http://www.opengis.net/ont/geosparql#",
    "wgs84": "http://www.w3.org/2003/01/geo/wgs84_pos#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "dcterms": "http://purl.org/dc/terms/",
}


def ontology_schema() -> dict:
    from .domain_ontology import domain_schema
    text = {"type": "string", "minLength": 1, "maxLength": 1000}
    fields = {
        "record_kind": {"enum": ["spatial_feature", "concept_vocabulary", "records", "unknown"]},
        "class_alignment": {"enum": ["geo:Feature", "skos:Concept", "none"]},
        "field_mappings": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "column": text, "role": {"enum": list(ROLE_TERMS)},
                "term": {"enum": [term for terms in ROLE_TERMS.values() for term in terms]},
                "basis": text,
                "requires": {"type": "array", "items": {"enum": [
                    "crs_confirmation", "category_value_to_class_mapping", "identity_verification"]},
                    "uniqueItems": True},
            },
            "required": ["column", "role", "term", "basis", "requires"],
        }},
        "category_binding": {"enum": ["observed_column", "vocabulary_only", "unavailable"]},
        "category_column": {"type": "string"},
        "limitations": {"type": "array", "minItems": 1, "items": text},
        "domain_ontology": domain_schema(),
    }
    return {"type": "object", "additionalProperties": False,
            "properties": fields, "required": list(fields), "allOf": [
                {"if": {"properties": {"category_binding": {"const": "unavailable"}}},
                 "then": {"properties": {"domain_ontology": {"properties": {"concepts": {"items": {
                     "properties": {"status": {"const": "proposed"},
                                    "kind": {"enum": ["source_record", "geometry", "coverage"]}}}}}}}}},
                {"if": {"properties": {"category_binding": {"const": "vocabulary_only"}}},
                 "then": {"properties": {"category_column": {"const": ""}, "field_mappings": {"items": {
                     "properties": {"role": {"enum": ["label", "identifier", "other"]},
                                    "term": {"enum": ["rdfs:label", "skos:prefLabel", "dcterms:identifier", "none"]}}}}}}},
            ]}


def ontology_rules() -> list[str]:
    from .domain_ontology import domain_rules
    return [
        "Generate ontology in the same response as the description tree, using the supplied ontology JSON Schema.",
        "This is a PROPOSED schema alignment, not observed instance facts. Map EVERY observed column exactly once; use other/none when uncertain. Explain each mapping basis from the profile.",
        "Use allowed standard vocabulary alignments and explicitly proposed local domain classes/properties. Do not invent columns, endpoint capabilities, row type assertions, owl:sameAs links, CRS or measurement units.",
        "geo:Feature is a proposed alignment for spatial_feature records; skos:Concept is for concept_vocabulary records; otherwise class_alignment must be none.",
        "A file of category labels is a vocabulary, not proof that a named entity in a different file has that category. Use category_binding=vocabulary_only and category_column empty for a vocabulary. Entity names must never be category evidence.",
        'VOCABULARY EXAMPLE: a single amenity vocabulary column maps as {"column":"amenity","role":"label","term":"skos:prefLabel","requires":[]}, NEVER role=category or term=rdf:type. Vocabulary labels name concepts; they are not entity classifications.',
        "When category_binding=unavailable (for example a file with only Name, Lat, Long), ALL domain concepts must have status=proposed and kind source_record/geometry/coverage. Do not emit any domain_category or observed_label concept, even if Name, City, Address, or free-text Description contains category-like words. Create structural concepts such as NamedFeature or Geometry; never RetailStore/Park/Farm classes from business/place names.",
        "Use category_binding=observed_column only with an actual category-role column; that field uses rdf:type with requires=[category_value_to_class_mapping]. Without an entity category column, use unavailable and category_column empty.",
        "Latitude and longitude roles are unique and must occur together. wgs84:lat/long are only candidate alignments; ALWAYS include crs_confirmation in both requires until explicit CRS validation is performed. Coordinate bounds and field names do not establish CRS.",
        "An identifier alignment requires identity_verification; uniqueness or similar names alone do not establish cross-source identity. Record missing categories, CRS, identity, geometry serialization and temporal provenance as applicable in limitations.",
    ] + domain_rules()


def joint_description_schema(target: str) -> dict:
    """Keep the executable output contract separate from explanatory examples."""
    fields = {"query": {"type": "string", "minLength": 1},
              "target": {"type": "string", "const": target},
              "modality": {"type": "string", "enum": ["text", "geo"]},
              "children": {"type": "array", "items": {"$ref": "#/$defs/description_child"}}}
    root = {"type": "object", "additionalProperties": False, "properties": fields, "required": list(fields)}
    child_fields = {**fields, "if": {"type": "string", "minLength": 1}}
    child = {"type": "object", "additionalProperties": False,
             "properties": child_fields, "required": list(child_fields)}
    return {"type": "object", "additionalProperties": False,
            "$defs": {"description_child": child},
            "properties": {"description": {"type": "string", "minLength": 1},
                           "root": root, "ontology": ontology_schema()},
            "required": ["description", "root", "ontology"]}


def validate_ontology(mapping: dict, profile: dict, tree: dict | None = None) -> dict:
    validate(mapping, ontology_schema())
    columns = [col if isinstance(col, str) else col["name"] for col in profile["columns"]]
    fields = mapping["field_mappings"]
    mapped = [field["column"] for field in fields]
    if len(mapped) != len(set(mapped)) or set(mapped) != set(columns):
        raise ValueError("Ontology must map every observed source column exactly once; no invented columns.")
    for field in fields:
        if field["term"] not in ROLE_TERMS[field["role"]]:
            raise ValueError("Ontology role and vocabulary term disagree.")
        required = {"latitude": "crs_confirmation", "longitude": "crs_confirmation",
                    "category": "category_value_to_class_mapping", "identifier": "identity_verification"}
        gate = required.get(field["role"])
        if gate and gate not in field["requires"]:
            raise ValueError(f"Ontology {field['role']} mapping requires {gate}.")
    roles = [field["role"] for field in fields]
    if roles.count("latitude") != roles.count("longitude") or roles.count("latitude") > 1:
        raise ValueError("Ontology needs one paired latitude/longitude mapping or neither.")
    expected_class = {"spatial_feature": "geo:Feature", "concept_vocabulary": "skos:Concept"}
    if mapping["class_alignment"] != expected_class.get(mapping["record_kind"], "none"):
        raise ValueError("Ontology record kind and proposed class disagree.")
    category_fields = [field["column"] for field in fields if field["role"] == "category"]
    if mapping["category_binding"] == "observed_column":
        if category_fields != [mapping["category_column"]] or mapping["record_kind"] == "concept_vocabulary":
            raise ValueError("Ontology category binding needs exactly one observed category column on records.")
        if mapping["category_column"].casefold() in {"name", "business_name", "candidate_name", "place_name", "label"}:
            raise ValueError("Entity-name columns cannot establish instance category membership.")
    elif mapping["category_column"] or category_fields:
        raise ValueError("A vocabulary or missing category cannot classify entity records.")
    if (mapping["category_binding"] == "vocabulary_only") != (mapping["record_kind"] == "concept_vocabulary"):
        raise ValueError("Vocabulary-only category bindings must describe concept vocabularies.")
    from .domain_ontology import validate_domain
    validate_domain(mapping["domain_ontology"], profile, mapping, tree)
    return mapping


async def generate_ontology(profile: dict, model) -> dict:
    """Explicit enrichment of existing trees, using the same declared model."""
    raw = await model.decide(json.dumps({
        "task": "Explicitly enrich an existing source with a proposed domain ontology and field mappings. Bind root only; no descendant tree was supplied.",
        "profile": profile, "output_json_schema": ontology_schema(), "rules": ontology_rules()[1:],
    }, ensure_ascii=False))
    return validate_ontology(json.loads(raw), profile, {"children": []})
