import unittest
from types import SimpleNamespace
from unittest.mock import patch

from smart_city_agentic_tree_rag.query_tree.planner import Planner
from smart_city_agentic_tree_rag.query_tree.query_tree import QueryTree, NodeStatus
from smart_city_agentic_tree_rag.query_tree.tree_manager import QueryTreeManager
from smart_city_agentic_tree_rag.agent.main_agent import MainAgent


def chain(levels=3, conditional=True, success_path=True):
    tree = QueryTree("Find a nearby dentist")
    parent = tree.root_id
    keys = []
    for level in range(1, levels + 1):
        key = ".".join(["n1"] + ["1"] * (level - 1))
        is_conditional = conditional and level > 1
        node_id = tree.add_node(
            f"Evidence stage {level}", parent_id=parent,
            metadata={"planner_key": key, "inputs": keys[-1:],
                      "task_kind": "retrieve", "execution_policy": "conditional" if is_conditional else "always",
                      "activation_condition": "If the parent produced coordinates" if is_conditional else "",
                      "activation_route_ids": ["r1"] if is_conditional else []},
            initially_ready=level == 1,
        )
        if parent != tree.root_id:
            tree.get_node(parent).metadata["outcome_routes"] = [
                {"route_id": "r1", "outcome": "Coordinates available",
                 "tool_statuses": ["completed"] if success_path else ["no_match"],
                 "child_ids": [node_id]},
                {"route_id": "r2", "outcome": "No coordinates", "tool_statuses": ["no_match"], "child_ids": []},
            ]
        parent = node_id
        keys.append(key)
    return tree


class RequiredTreeDepthTests(unittest.TestCase):
    def test_category_name_substrings_are_not_category_evidence(self):
        planner = Planner()
        malformed = [{"node_key": "n1", "evidence_goal": "Find dentists",
                      "query": "SELECT Name FROM source_1 WHERE Name LIKE '%Dent%'", "target": "entities.csv",
                      "children": []}]
        with self.assertRaisesRegex(ValueError, "name substring as a category predicate"):
            planner._validate_layer_evidence_goals(malformed)

    def test_name_lookup_for_anchor_entities_remains_allowed(self):
        planner = Planner()
        valid = [{"node_key": "n1", "evidence_goal": "Find Catfish anchor rows",
                  "query": "SELECT Name FROM source_1 WHERE Name = 'Catfish'", "target": "entities.csv",
                  "children": []}]
        planner._validate_layer_evidence_goals(valid)

    def test_shallow_tree_cannot_pass_in_either_mode(self):
        for mode in [True, False]:
            with self.assertRaisesRegex(ValueError, "fewer than 3 query levels"):
                Planner._validate_minimum_structure(chain(2), fast_mode=mode)

    def test_depth_without_any_if_branch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "conditional"):
            Planner._validate_minimum_structure(chain(conditional=False))

    def test_only_unresolved_branch_cannot_supply_required_depth(self):
        with self.assertRaisesRegex(ValueError, "completed-result path"):
            Planner._validate_minimum_structure(chain(success_path=False))

    def test_real_completed_conditional_chain_is_accepted(self):
        Planner._validate_minimum_structure(chain(), fast_mode=True)

    def test_selected_if_and_pruned_subtree_remain_visible(self):
        tree = chain()
        manager = QueryTreeManager(SimpleNamespace())
        manager._tree = tree
        first = tree.get_node(tree.get_node(tree.root_id).children_ids[0])
        first.status = NodeStatus.DONE
        manager.apply_decision(first.node_id, {"action": "COMPLETE", "selected_route_id": "r2"})
        structure = manager.structure()
        stage = structure["children"][0]
        self.assertEqual(stage["selected_route_id"], "r2")
        self.assertEqual(stage["children"][0]["status"], "pruned")
        self.assertEqual(stage["children"][0]["activation_route_ids"], ["r1"])
        self.assertEqual(stage["children"][0]["children"][0]["depth"], 3)

    def test_completed_leaf_is_reviewed_for_new_evidence_without_forcing_extension(self):
        agent = MainAgent(SimpleNamespace(), llm_client=object())
        with patch("smart_city_agentic_tree_rag.agent.main_agent.invoke_llm",
                   return_value=SimpleNamespace(content='{"follow_up_queries":[]}')) as invoke:
            result = agent.propose_follow_up_candidates(
                "Find a dentist", {"query": "Measured nearby candidates", "children": []},
                {"tool_status": "completed", "complete": True})
        invoke.assert_called_once()
        self.assertEqual(result["follow_up_candidates"], [])

    def test_completed_parent_activates_only_the_declared_success_child(self):
        tree = chain()
        manager = QueryTreeManager(SimpleNamespace())
        manager._tree = tree
        first = tree.get_node(tree.get_node(tree.root_id).children_ids[0])
        manager.record_result(first.node_id, {"tool_status": "completed", "data": {"lat": 1, "lon": 2}})
        applied = manager.apply_decision(first.node_id, {"action": "COMPLETE", "selected_route_id": "r1"})
        self.assertEqual(applied["activated_children"], first.children_ids)
        self.assertEqual([node["node_id"] for node in manager.dispatchable_leaves()], first.children_ids)

    def test_jev_can_extend_a_leaf_and_export_its_origin(self):
        tree = chain()
        manager = QueryTreeManager(SimpleNamespace())
        manager._tree = tree
        leaf = max(tree.nodes.values(), key=lambda node: node.depth)
        leaf.metadata["outcome_routes"] = [
            {"route_id": "r1", "outcome": "Candidate measured", "tool_statuses": ["completed"], "child_ids": []}]
        manager.record_result(leaf.node_id, {"tool_status": "completed"})
        applied = manager.apply_decision(leaf.node_id, {
            "action": "ADD_CHILD", "selected_route_id": "r1",
            "children": [{"query": "Inspect the newly observed candidate category evidence",
                          "target": "entities.csv", "modality": "text", "expected_tool": "table"}],
        })
        self.assertEqual(len(applied["added"]), 1)
        added = tree.get_node(applied["added"][0]["node_id"])
        self.assertEqual(added.depth, 4)
        exported = tree._build_subtree(added.node_id)
        self.assertEqual(exported["origin"], "jev_add_child")


    def test_parallel_duplicate_follow_up_is_skipped_without_failing_the_tree(self):
        tree = chain()
        manager = QueryTreeManager(SimpleNamespace())
        manager._tree = tree
        leaf = max(tree.nodes.values(), key=lambda node: node.depth)
        leaf.metadata["outcome_routes"] = [
            {"route_id": "r1", "outcome": "Candidate measured",
             "tool_statuses": ["completed"], "child_ids": []}]
        duplicate_id = tree.add_node(
            "Find the two nearest bus stops by straight-line distance and list their stop numbers",
            parent_id=tree.root_id, initially_ready=False,
        )
        manager.record_result(leaf.node_id, {"tool_status": "completed"})

        applied = manager.apply_decision(leaf.node_id, {
            "action": "ADD_CHILD", "selected_route_id": "r1",
            "children": [{
                "query": "Find the two nearest bus stops by straight-line distance and list their stop numbers",
                "target": "stops.geojson", "modality": "geo", "expected_tool": "geo",
            }],
        })

        self.assertEqual(applied["action"], "COMPLETE")
        self.assertEqual(applied["added"], [])
        self.assertEqual(applied["deduplicated_candidates"][0]["existing_node_id"], duplicate_id)
        self.assertEqual(tree.get_node(leaf.node_id).status, NodeStatus.COMPLETE)


if __name__ == "__main__":
    unittest.main()
