"""Unit tests for GroundWiki v1.0.0 specification, schemas, compiler, and runtime engine."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))

from gwiki import GroundWikiEngine, compile_wiki, main as cli_main  # noqa: E402


class TestGroundWikiSpec(unittest.TestCase):
    def setUp(self):
        self.wiki_path = ROOT / "examples" / "fantasy_world.wiki.json"
        self.gwiki_path = ROOT / "examples" / "fantasy_world.gwiki.json"
        self.source = json.loads(self.wiki_path.read_text(encoding="utf-8"))
        self.compiled = json.loads(self.gwiki_path.read_text(encoding="utf-8"))

    def test_schemas_are_valid_json(self):
        s1 = json.loads((ROOT / "schemas" / "v1" / "wiki.schema.json").read_text(encoding="utf-8"))
        s2 = json.loads((ROOT / "schemas" / "v1" / "compiled.schema.json").read_text(encoding="utf-8"))
        self.assertIn("meta_5w1h", s1["properties"])
        self.assertIn("synaptic_matrix_f16", s2["properties"])

    def test_closed_form_compilation_determinism(self):
        recompiled = compile_wiki(self.source, alpha=0.50)
        self.assertEqual(recompiled["entity_index"], self.compiled["entity_index"])
        self.assertEqual(recompiled["synaptic_matrix_f16"], self.compiled["synaptic_matrix_f16"])

        mat = recompiled["synaptic_matrix_f16"]
        for i in range(len(mat)):
            self.assertAlmostEqual(mat[i][i], 1.0, places=3)

        # Multi-hop diffusion: master_orion (1) -> kaelen (0) -> blind_seer (2) > 0
        self.assertGreater(mat[1][2], 0.05)
        # Weak stranger tie preserved: emperor_solaris (4) -> master_orion (1) stays < 0.05
        self.assertLess(mat[4][1], 0.05)

    def test_runtime_engine_spotlight_and_relations(self):
        engine = GroundWikiEngine(self.compiled, decay=0.70)
        detected = engine.detect_entities("Lady Valeria confronted Kaelen in Azure Valley.")
        self.assertIn(0, detected)  # kaelen
        self.assertIn(3, detected)  # lady_valeria

        top_chars = engine.step(detected, top_k=3)
        self.assertTrue(len(top_chars) >= 2)

        # Excluding male speaker kaelen (0), dominant active 3rd-person gender is female (lady_valeria = 3)
        self.assertEqual(engine.dominant_gender(exclude_indices=[0, 1, 2]), "female")

        # Relational formality resolution (disciple -> mentor = 'siz', mentor -> disciple = 'sen')
        self.assertEqual(engine.resolve_relation("kaelen", "master_orion").get("tr_pronoun"), "siz")
        self.assertEqual(engine.resolve_relation("master_orion", "kaelen").get("tr_pronoun"), "sen")

    def test_cli_inspect_exit_code(self):
        rc = cli_main(["inspect", str(self.gwiki_path)])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
