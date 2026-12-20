"""Offline tests for scripts/sync_repo.py using a temporary bare git remote."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sync_repo


def _run_git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)


class SyncRepoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.remote = self.root / "remote.git"
        self.remote.mkdir()
        _run_git(self.remote, "init", "--bare", "-b", "main")

        self.dev = self.root / "dev"
        subprocess.run(["git", "clone", str(self.remote), str(self.dev)], check=True, capture_output=True)
        _run_git(self.dev, "config", "user.email", "test@example.invalid")
        _run_git(self.dev, "config", "user.name", "Test")
        (self.dev / "a.txt").write_text("v1\n", encoding="utf8")
        _run_git(self.dev, "add", "a.txt")
        _run_git(self.dev, "commit", "-m", "init")
        _run_git(self.dev, "branch", "-M", "main")
        _run_git(self.dev, "push", "-u", "origin", "main")

    def test_push_pull_and_safety_guards(self):
        # Refuse sensitive/artifact files before staging.
        for bad in (".env", ".env.local", "sessions/a.json", "model.safetensors", "state.pt"):
            with self.assertRaises(ValueError):
                sync_repo.push_repo(self.dev, "main", "bad", [bad])

        # First pull clones into a missing directory (Colab fresh session).
        colab = self.root / "colab"
        sync_repo.pull_repo(colab, str(self.remote), "main")
        self.assertEqual((colab / "a.txt").read_text(encoding="utf8"), "v1\n")

        # Push explicit file only; untracked unrelated file stays untouched.
        (self.dev / "a.txt").write_text("v2\n", encoding="utf8")
        (self.dev / "ignore_me.txt").write_text("local\n", encoding="utf8")
        sync_repo.push_repo(self.dev, "main", "update a", ["a.txt"])

        # Subsequent pull fast-forwards cleanly.
        sync_repo.pull_repo(colab, str(self.remote), "main")
        self.assertEqual((colab / "a.txt").read_text(encoding="utf8"), "v2\n")
        self.assertFalse((colab / "ignore_me.txt").exists())

        # Pull refuses to overwrite dirty tracked file in Colab.
        (colab / "a.txt").write_text("dirty\n", encoding="utf8")
        with self.assertRaisesRegex(RuntimeError, "belum di-commit"):
            sync_repo.pull_repo(colab, str(self.remote), "main")

        # Pushing with nothing staged and no ahead commits is a no-op.
        msg = sync_repo.push_repo(self.dev, "main", "noop", [])
        self.assertIn("Tidak ada commit", msg)


if __name__ == "__main__":
    unittest.main()
