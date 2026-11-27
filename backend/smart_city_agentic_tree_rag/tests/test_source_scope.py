from types import SimpleNamespace

from smart_city_agentic_tree_rag.query_tree.source_scope import (
    matching_target_nodes,
    nodes_in_region,
)


def test_explicit_region_excludes_same_named_files_in_other_regions():
    california = SimpleNamespace(
        source_file=r"D:\data\llm\california_full\entities.csv",
        pointers=[{"path": r"D:\data\llm\california_full\entities.csv"}],
    )
    illinois = SimpleNamespace(
        source_file=r"D:\data\llm\illinois_test\entities.csv",
        pointers=[{"path": r"D:\data\llm\illinois_test\entities.csv"}],
    )

    scoped = nodes_in_region([california, illinois], "Illinois, USA")

    assert scoped == [illinois]
    assert matching_target_nodes(scoped, "Illinois entities.csv") == [illinois]


def test_region_scope_is_unapplied_when_paths_do_not_encode_region():
    source = SimpleNamespace(source_file=r"D:\data\entities.csv", pointers=[])

    assert nodes_in_region([source], "Illinois, USA") == []
