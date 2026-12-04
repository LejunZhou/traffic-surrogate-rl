"""Pure sharding/protocol checks; never import Torch or run a controller."""
import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import run_sharded_test_comparison as cloud


class ShardedProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = json.loads((cloud.ROOT / "m14/runs/study/mpc_projected_adam_test_20261009/manifest.json").read_text())
        # Execute only the original pure helpers, without importing the numerical
        # stack or triggering Torch initialization while local evaluation runs.
        tree = ast.parse(Path(__file__).with_name("run_test_comparison.py").read_text())
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("fingerprint", "make_jobs", "settings")]
        namespace = dict(hashlib=hashlib, json=json)
        exec(compile(tree, "frozen_pure_helpers", "exec"), namespace)
        cls.base = SimpleNamespace(**{k: namespace[k] for k in ("fingerprint", "make_jobs", "settings")},
                                   sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())

    def test_twelve_disjoint_balanced_shards(self):
        shards = cloud.partition_jobs(self.source["jobs"], 12)
        self.assertEqual(len(shards), 12)
        self.assertTrue(all(len(s["job_ids"]) == 63 for s in shards))
        assigned = [name for shard in shards for name in shard["job_ids"]]
        self.assertEqual(Counter(assigned), Counter(j["id"] for j in self.source["jobs"]))
        self.assertEqual(shards, cloud.partition_jobs(self.source["jobs"], 12))
        for shard in shards:
            ids = set(shard["job_ids"])
            ordered = [j for j in self.source["jobs"] if j["id"] in ids]
            self.assertEqual(shard["job_ids"], [j["id"] for j in ordered])
            self.assertTrue(all(j["ensemble_seed"] == shard["ensemble_seed"] for j in ordered))
            self.assertEqual(Counter(j["split"] for j in ordered), {"test": 45, "ood": 18})
            self.assertEqual(sorted(Counter(j["variant"] for j in ordered).values()), [31, 32])

    def test_invalid_partition_is_rejected(self):
        for count in (0, 1, 4, -3, 1000, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                cloud.partition_jobs(self.source["jobs"], count)
        with self.assertRaises(ValueError):
            cloud.partition_jobs(self.source["jobs"] + self.source["jobs"][:1], 12)

    def test_original_manifest_and_files_validate(self):
        cloud.validate_source_manifest(self.source, self.base)

    def test_modified_manifest_rejected(self):
        broken = deepcopy(self.source)
        broken["jobs"][0]["sumo_seed"] = 999
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            cloud.validate_source_manifest(broken, self.base)
        broken["fingerprint"] = self.base.fingerprint(broken)
        with self.assertRaisesRegex(ValueError, "756 ordered jobs"):
            cloud.validate_source_manifest(broken, self.base)

    def test_modified_controller_settings_rejected(self):
        broken = deepcopy(self.source)
        broken["settings"]["terminal_weight"] = 0.5
        broken["fingerprint"] = self.base.fingerprint(broken)
        with self.assertRaisesRegex(ValueError, "controller settings"):
            cloud.validate_source_manifest(broken, self.base)

    def test_portable_configuration_preserves_all_nonportable_fields(self):
        original = self.source["configurations"]["0"]
        moved = cloud.portable_configuration(original)
        self.assertEqual(moved["project_root"], str(cloud.ROOT / "m14"))
        self.assertEqual(moved["eval_profiles"], str(cloud.ROOT / "m14/configs/profiles/val.json"))
        self.assertEqual(moved["ensemble_dir"], str(cloud.ROOT / "m14/runs/imports/drive_20260925/runs/aggregation/m14_s0/ensemble_r5"))
        for key in original.keys() - {"project_root", "eval_profiles", "ensemble_dir"}:
            self.assertEqual(moved[key], original[key])

    def test_preflight_requires_all_variants_and_ensembles(self):
        preflight = deepcopy(self.source)
        preflight["configurations"] = {s: cloud.portable_configuration(c)
                                       for s, c in preflight["configurations"].items()}
        preflight["fingerprint"] = self.base.fingerprint(preflight)
        self.assertEqual(cloud.validate_preflight(preflight, self.source, self.base), self.source["verification"])
        preflight["verification"] = preflight["verification"][:-1]
        preflight["fingerprint"] = self.base.fingerprint(preflight)
        with self.assertRaisesRegex(ValueError, "all ensembles and variants"):
            cloud.validate_preflight(preflight, self.source, self.base)

    def test_preflight_rejects_failed_checks(self):
        preflight = deepcopy(self.source)
        preflight["configurations"] = {s: cloud.portable_configuration(c)
                                       for s, c in preflight["configurations"].items()}
        preflight["verification"][0]["finite_feasible"] = False
        preflight["fingerprint"] = self.base.fingerprint(preflight)
        with self.assertRaisesRegex(ValueError, "checks failed"):
            cloud.validate_preflight(preflight, self.source, self.base)

    def test_worker_view_retains_master_fingerprint(self):
        manifest = deepcopy(self.source)
        manifest["execution"] = {"shards": cloud.partition_jobs(manifest["jobs"], 12)}
        manifest["fingerprint"] = self.base.fingerprint(manifest)
        shard = manifest["execution"]["shards"][5]
        captured = {}
        fake = SimpleNamespace()
        def original_worker(directory, seed):
            captured.update(directory=directory, seed=seed, manifest=fake.load_manifest(directory))
        fake.worker = original_worker
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            (out / "episodes").mkdir()
            directory = cloud.shard_directory(out, shard)
            directory.mkdir(parents=True)
            (directory / "episodes").symlink_to("../../episodes", target_is_directory=True)
            (directory / "shard.json").write_text(json.dumps(dict(**shard, run_fingerprint=manifest["fingerprint"])))
            with patch.object(cloud, "_base", return_value=fake), patch.object(cloud, "load_cloud_manifest", return_value=manifest):
                cloud.worker(out, 5)
            self.assertEqual(captured["manifest"]["fingerprint"], manifest["fingerprint"])
            self.assertEqual([j["id"] for j in captured["manifest"]["jobs"]], shard["job_ids"])
            self.assertEqual(captured["seed"], 1)
            self.assertEqual(len(manifest["jobs"]), 756)


if __name__ == "__main__":
    unittest.main()
