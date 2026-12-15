"""Ensure templates/custom_pack_template.json stays runnable and verified."""

from pathlib import Path
import unittest

from pyai import Command, PackRegistry, load_json_pack


class CustomPackTemplateTests(unittest.TestCase):
    def test_template_pack_loads_and_passes_checks(self) -> None:
        template_path = Path(__file__).resolve().parent.parent / "templates" / "custom_pack_template.json"
        self.assertTrue(template_path.exists())
        pack = load_json_pack(template_path, provenance="user_local")
        reg = PackRegistry()
        ver = reg.register(pack, verify=True)
        assert ver is not None
        self.assertTrue(ver.verified, msg=str(ver.to_dict()))
        obs = reg.invoke(Command(name="search_example_domain", args={"query": "template"}))
        self.assertEqual(obs.status, "ok")
        self.assertEqual(obs.data["count"], 1)


if __name__ == "__main__":
    unittest.main()
