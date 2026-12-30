"""Rerun selection must track the last passing artifacts even without drift warnings."""

import errno
import json
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pact.drift import (
    ArtifactBaseline,
    build_dependency_graph_from_contracts,
    capture_baseline,
    detect_changed_components,
    select_affected_tests,
)


def artifacts(root, component):
    return {
        "contract": root / "contracts" / component / "interface.json",
        "tests": root / "tests" / component / "contract_test.py",
        "implementation": root / "src" / component / "reading.py",
    }


def snapshot(files):
    """Compare raw bytes and missing files independently of Pact's hash logic."""
    return {key: path.read_bytes() if path.exists() else None for key, path in files.items()}


def selection(root):
    graph = build_dependency_graph_from_contracts(root / "contracts")
    changed = detect_changed_components(root)
    return changed, select_affected_tests(changed, graph)


class DriftSequences(unittest.TestCase):
    def check_sequence(self, actions, label):
        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=2) as pool:
            root = Path(directory)
            for component, dependencies in (("meter", []), ("display", ["meter"])):
                files = artifacts(root, component)
                for path in files.values():
                    path.parent.mkdir(parents=True)
                files["contract"].write_text(json.dumps({"dependencies": dependencies}))
                files["tests"].write_text("def test_reading(): assert 0 == 0\n")
                files["implementation"].write_text("reading = 0\n")
                capture_baseline(component, root, test_passed=True)

            files = artifacts(root, "meter")
            baseline = root / ".pact/baselines/meter.json"
            passing = snapshot(files)
            saved = baseline.read_bytes()
            errors = []
            # Finish every trace so an early omission cannot hide recapture failures.
            for step, action in enumerate(["initial", *actions]):
                context = f"{label} step {step} ({action})"
                if action == "contract":
                    files[action].write_text(json.dumps({"dependencies": [], "version": step}))
                elif action == "tests":
                    files[action].write_text(f"def test_reading(): assert {step} >= 0\n")
                elif action == "implementation":
                    files[action].write_text(f"reading = {step}\n")
                elif action == "remove":
                    files["contract"].unlink(missing_ok=True)
                elif action == "truncate":
                    saved = b"{"
                    baseline.write_bytes(saved)
                    passing = None
                elif action == "fail":
                    capture_baseline("meter", root, test_passed=False)
                elif action == "pass":
                    passing = snapshot(files)
                    capture_baseline("meter", root, test_passed=True)
                    saved = baseline.read_bytes()
                    self.assertTrue(json.loads(saved)["test_passed"], context)
                else:
                    self.assertEqual(action, "initial")

                current = snapshot(files)
                expected = ([], []) if current == passing else (["meter"], ["display", "meter"])
                actual = selection(root)
                self.assertEqual(selection(root), actual, context)
                readers = [pool.submit(selection, root) for _ in range(2)]
                for reader in readers:
                    self.assertEqual(reader.result(), actual, context)
                self.assertEqual(snapshot(files), current, context)
                if baseline.read_bytes() != saved:
                    errors.append(f"{context} changed the saved meter baseline")
                if actual != expected:
                    errors.append(f"{context} expected {expected}, got {actual}")

            if errors:
                self.fail("\n".join(errors))

    def test_tests_only(self):
        self.check_sequence(["tests", "pass"], "tests only")

    def test_tests_only_failed_rerun(self):
        self.check_sequence(["tests", "fail", "pass"], "tests only failed rerun")

    def test_unchanged_recapture(self):
        self.check_sequence(["pass"], "unchanged recapture")

    def test_removed_contract(self):
        self.check_sequence(["remove", "pass"], "removed contract")

    def test_failed_first_run_then_removed_contract_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            display = artifacts(root, "display")["contract"]
            display.parent.mkdir(parents=True)
            display.write_text(json.dumps({"dependencies": ["meter"]}))
            capture_baseline("display", root)

            files = artifacts(root, "meter")
            contract = files["contract"]
            contract.parent.mkdir()
            contract.write_text(json.dumps({"dependencies": []}))
            files["implementation"].parent.mkdir(parents=True)
            files["implementation"].write_text("reading = 0\n")
            capture_baseline("meter", root, test_passed=False)
            self.assertEqual(selection(root), (["meter"], ["display", "meter"]))

            contract.unlink()
            contract.parent.rmdir()
            files["implementation"].write_text("reading = 1\n")
            self.assertEqual(selection(root), (["meter"], ["display", "meter"]))
            capture_baseline("meter", root)
            self.assertEqual(selection(root), ([], []))

    def test_case_only_rename(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = artifacts(root, "Meter")
            for key in ("contract", "implementation"):
                original[key].parent.mkdir(parents=True)
            original["contract"].write_text(json.dumps({"dependencies": []}))
            original["implementation"].write_text("reading = 0\n")
            capture_baseline("Meter", root)
            self.assertEqual(selection(root), ([], []))

            files = artifacts(root, "meter")
            for key in ("contract", "implementation"):
                original[key].parent.rename(files[key].parent)
            display = artifacts(root, "display")["contract"]
            display.parent.mkdir()
            display.write_text(json.dumps({"dependencies": ["meter"]}))
            saved = root / ".pact/baselines/Meter.json"
            renamed = saved.with_name("meter.json")
            if not renamed.exists():
                # Keep the old spelling as an alias on case-sensitive filesystems.
                saved.rename(renamed)
                saved.symlink_to(renamed.name)
            capture_baseline("display", root)
            original_bytes = saved.read_bytes()
            files["implementation"].write_text("reading = 2\n")
            capture_baseline("meter", root, test_passed=False)
            self.assertEqual(saved.read_bytes(), original_bytes)
            self.assertEqual(selection(root), (["meter"], ["display", "meter"]))
            capture_baseline("meter", root)
            capture_baseline("display", root)
            self.assertEqual(selection(root), ([], []))
            files["implementation"].write_text("reading = 1\n")
            self.assertEqual(selection(root), (["meter"], ["display", "meter"]))
            capture_baseline("meter", root)
            self.assertEqual(selection(root), ([], []))

    def test_unrelated_baseline_id_is_still_changed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            capture_baseline("other", root)
            saved = root / ".pact/baselines/other.json"
            saved.rename(saved.with_name("meter.json"))
            self.assertEqual(selection(root), (["meter"], ["meter"]))

    def test_failed_case_only_rename_without_contract(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reading = artifacts(root, "Meter")["implementation"]
            reading.parent.mkdir(parents=True)
            reading.write_text("reading = 0\n")
            capture_baseline("Meter", root)
            saved = root / ".pact/baselines/Meter.json"
            renamed = saved.with_name("meter.json")
            if not renamed.exists():
                renamed.symlink_to(saved.name)
            current = artifacts(root, "meter")["implementation"]
            reading.parent.rename(current.parent)
            display = artifacts(root, "display")["contract"]
            display.parent.mkdir(parents=True)
            display.write_text(json.dumps({"dependencies": ["meter"]}))
            capture_baseline("display", root)
            self.assertEqual(selection(root), ([], []))
            current.write_text("reading = 1\n")
            capture_baseline("meter", root, test_passed=False)
            self.assertEqual(selection(root), (["meter"], ["display", "meter"]))

    def test_recapture_preserves_permissions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            capture_baseline("meter", root)
            saved = root / ".pact/baselines/meter.json"
            saved.chmod(0o640)
            capture_baseline("meter", root)
            self.assertEqual(saved.stat().st_mode & 0o777, 0o640)
            self.assertEqual(selection(root), ([], []))

    def test_first_failure_without_hard_links(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            error = OSError(errno.EOPNOTSUPP, "Hard links unsupported")
            with patch.object(Path, "hardlink_to", side_effect=error):
                capture_baseline("meter", root, test_passed=False)
                self.assertEqual(selection(root), (["meter"], ["meter"]))
                capture_baseline("meter", root)
                capture_baseline("meter", root, test_passed=False)
                self.assertEqual(selection(root), ([], []))

    def test_interrupted_replace_preserves_baseline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            capture_baseline("meter", root)
            saved = root / ".pact/baselines/meter.json"
            original = saved.read_bytes()
            with patch.object(Path, "replace", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    capture_baseline("meter", root)
            self.assertEqual(saved.read_bytes(), original)
            self.assertEqual(list(saved.parent.iterdir()), [saved])
            self.assertEqual(selection(root), ([], []))

    def test_interrupted_capture_preserves_baseline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            capture_baseline("meter", root)
            saved = root / ".pact/baselines/meter.json"
            original = saved.read_bytes()
            with patch.object(ArtifactBaseline, "model_dump_json", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    capture_baseline("meter", root)
            self.assertEqual(saved.read_bytes(), original)
            self.assertEqual(selection(root), ([], []))

    def test_success_during_first_failure_serialization(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            serialize = ArtifactBaseline.model_dump_json

            def overlap(baseline, **kwargs):
                if not baseline.test_passed:
                    capture_baseline("meter", root)
                return serialize(baseline, **kwargs)

            with patch.object(ArtifactBaseline, "model_dump_json", overlap):
                capture_baseline("meter", root, test_passed=False)
            self.assertEqual(selection(root), ([], []))

    def test_relative_component_id(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            capture_baseline("./meter", root)
            self.assertEqual(selection(root), ([], []))

    def test_relative_component_dependency(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            display = artifacts(root, "display")["contract"]
            display.parent.mkdir(parents=True)
            display.write_text('{"component_id":"display","dependencies":["./meter"]}')
            reading = artifacts(root, "meter")["implementation"]
            reading.parent.mkdir(parents=True)
            reading.write_text("reading = 0\n")
            capture_baseline("./meter", root)
            capture_baseline("display", root)
            self.assertEqual(selection(root), ([], []))

            reading.write_text("reading = 1\n")
            self.assertEqual(selection(root), (["./meter"], ["./meter", "display"]))

    def test_double_slash_component_dependency(self):
        for component in (".//meter", "meter"):
            with self.subTest(component=component), TemporaryDirectory() as directory:
                root = Path(directory)
                reading = artifacts(root, "meter")["implementation"]
                reading.parent.mkdir(parents=True)
                reading.write_text("reading = 0\n")
                capture_baseline(component, root)
                display = artifacts(root, "display")["contract"]
                display.parent.mkdir(parents=True)
                display.write_text(f'{{"component_id":"display","dependencies":["{component}"]}}')
                capture_baseline("display", root)
                self.assertEqual(selection(root), ([], []))

                reading.write_text("reading = 1\n")
                self.assertEqual(selection(root), ([component], sorted([component, "display"])))
                capture_baseline(component, root)
                self.assertEqual(selection(root), ([], []))

    def test_failed_capture_with_relative_dependency(self):
        for saved_id, dependency in (
            ("meter", "./meter"),
            ("meter", "meter"),
            ("meter", ".//meter"),
            ("./meter", "meter"),
        ):
            with self.subTest(saved=saved_id, dependency=dependency), TemporaryDirectory() as directory:
                root = Path(directory)
                reading = artifacts(root, "meter")["implementation"]
                reading.parent.mkdir(parents=True)
                reading.write_text("reading = 0\n")
                capture_baseline(saved_id, root)
                display = artifacts(root, "display")["contract"]
                display.parent.mkdir(parents=True)
                display.write_text(json.dumps({"dependencies": [dependency]}))
                capture_baseline("display", root)
                capture_baseline(dependency, root, test_passed=False)
                self.assertEqual(selection(root), ([], []))

                reading.write_text("reading = 1\n")
                self.assertEqual(selection(root), ([saved_id], sorted([saved_id, "display"])))
                capture_baseline(dependency, root)
                self.assertEqual(selection(root), ([], []))

    def test_unchanged_repeated_relative_prefix(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            capture_baseline("././meter", root)
            self.assertEqual(selection(root), ([], []))

    def test_unchanged_empty_component_id(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            capture_baseline("", root)
            self.assertEqual(selection(root), ([], []))

    def test_truncated_baseline(self):
        self.check_sequence(["truncate", "pass"], "truncated baseline")

    def test_coordinated_update(self):
        self.check_sequence(["contract", "tests", "implementation", "pass"], "coordinated")

    def test_failed_rerun_preserves_passing_baseline(self):
        self.check_sequence(["implementation", "fail", "pass"], "failed rerun")

    def test_seeded_sequences(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                actions = random.Random(seed).choices(
                    ["contract", "tests", "implementation", "remove", "truncate", "fail", "pass"],
                    weights=[3, 4, 3, 2, 1, 2, 4],
                    k=50,
                )
                self.check_sequence(actions, f"seed {seed}")
