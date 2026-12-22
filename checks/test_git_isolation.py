"""Exercise real, disposable Git repositories without launching engine processes."""
import os
import subprocess
import unittest
from unittest.mock import Mock, patch

from checks import test_cold_only
from redrsi_serve import run
from redrsi_serve.source_control import WorkspaceIsolationError


def git(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, stderr=subprocess.PIPE)


class GitIsolationTests(unittest.TestCase):
    def setUp(self):
        # Even when invoked from a Git hook, the fixtures must own their indexes.
        clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        clean.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        env = patch.dict(os.environ, clean, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.case = c = test_cold_only.ColdEvaluation()
        self.addCleanup(c.doCleanups)
        c.setUp()
        c.mock_service()
        self.engine = e = c.engine
        self.work = e.engine_dir
        self.root = e.run_dir.parent
        e.extract_cli_schema = Mock(side_effect=AssertionError("Workspace must be checked before probing"))
        self.source = self.root / "source"

    def test_prepare_rejects_engine_symlink(self):
        self.work.rename(self.source)
        self.work.symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.prepare_workspace()

    def test_prepare_rejects_original_checkout_as_destination(self):
        self.engine.source_engine_dir = self.work
        self.engine.source_engine_spec = str(self.work)
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.prepare_workspace()

    def test_start_cannot_adopt_an_existing_checkout_or_create_a_missing_resume_board(self):
        e = self.engine
        board = e.run_dir / "shared_board.json"
        board.unlink(missing_ok=True)
        with patch.object(run, "_run_controller_foreground") as start, patch("sys.stderr"):
            for option in ("--run-dir", "--resume-dir"):
                args = run._build_parser().parse_args([
                    "start", "--foreground", "--model", str(e.model_path), option, str(e.run_dir),
                ])
                self.assertEqual(run.cmd_start(args), 2)
                self.assertFalse(board.exists())
            start.assert_not_called()

    def test_resume_and_evaluation_cannot_fall_back_to_parent_repository(self):
        git(self.root, "init", "-q")
        (self.work / ".git").rename(self.root / "saved.git")
        self.assertEqual(git(self.work, "rev-parse", "--show-toplevel").decode().strip(), str(self.root))
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.resume_workspace_and_start({})
        self.assert_candidate_blocked()

    def test_resume_requires_the_accepted_commit_and_unchanged_sources(self):
        c = self.case
        c.layer.write_text(c.changed)
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.resume_workspace_and_start({}, expected_commit=c.base)
        git(self.work, "commit", "-qam", "manual change")
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.resume_workspace_and_start({}, expected_commit=c.base)
        self.engine.start_or_restart_server.assert_not_called()
        self.assertEqual(c.layer.read_text(), c.changed)

    def test_external_git_directory_is_rejected(self):
        dotgit = self.work / ".git"
        external = dotgit.rename(self.root / "external.git")
        dotgit.write_text(f"gitdir: {external}\n")
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.prepare_workspace()
        dotgit.unlink()
        dotgit.symlink_to(external, target_is_directory=True)
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.prepare_workspace()

    def test_resume_refuses_staged_only_edits_and_foreign_snapshots(self):
        c = self.case
        c.layer.write_text(c.changed)
        git(self.work, "add", c.filename)
        c.layer.write_text(c.original)
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.resume_workspace_and_start({}, expected_commit=c.base)
        git(self.work, "reset", "-q", "HEAD", "--", c.filename)
        (self.work / "orsi_accepted_launch.json").write_text("{}")
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.resume_workspace_and_start({}, expected_commit=c.base)
        self.engine.start_or_restart_server.assert_not_called()

    def assert_candidate_blocked(self):
        c = self.case
        with self.assertRaises(WorkspaceIsolationError):
            self.engine.apply_verify_and_commit_or_revert(c.req, {c.filename: c.changed}, 100)
        self.engine.stop_server.assert_not_called()
        self.engine.start_or_restart_server.assert_not_called()
        self.assertEqual(c.layer.read_text(), c.original)

    def test_candidate_cannot_use_relocated_git_worktree(self):
        git(self.work, "config", "core.worktree", str(self.root))
        self.assert_candidate_blocked()

    def test_candidate_cannot_follow_source_symlink_outside_engine(self):
        external = self.case.layer.rename(self.root / "external.py")
        self.case.layer.symlink_to(external)
        self.assert_candidate_blocked()

    def test_candidate_cannot_follow_snapshot_symlink_outside_engine(self):
        external = self.root / "external.json"
        external.write_bytes(b"{}")
        (self.work / "orsi_accepted_launch.json").symlink_to(external)
        self.assert_candidate_blocked()
        self.assertEqual(external.read_bytes(), b"{}")

    def test_git_redirection_rejected_before_commit(self):
        git(self.root, "init", "-q")
        for name, path in (("GIT_DIR", self.root / ".git"), ("GIT_WORK_TREE", self.root),
                           ("GIT_INDEX_FILE", self.root / ".git/index")):
            with self.subTest(name=name), patch.dict(os.environ, {name: str(path)}):
                with self.assertRaises(WorkspaceIsolationError):
                    self.engine._git_commit_accepted(self.case.req, 111)
                self.assertFalse((self.work / "orsi_accepted_launch.json").exists())
        self.assertFalse((self.root / ".git/index").exists())

    def test_accept_and_reject_touch_only_independent_clone(self):
        c, e = self.case, self.engine
        self.work.rename(self.source)
        git(self.root, "init", "-q")
        git(self.root, "-c", "user.email=test@example.invalid", "-c", "user.name=Parent",
            "commit", "-qm", "parent", "--allow-empty")
        repos = (self.root, self.source)
        for repo in repos:
            (repo / "notes").write_text("staged")
            git(repo, "add", "notes")
            (repo / "notes").write_text("unstaged")
            (repo / "scratch").write_text("untracked")

        def snapshots():
            return [(git(p, "symbolic-ref", "HEAD"), git(p, "rev-parse", "HEAD"),
                     git(p, "ls-files", "--stage"), git(p, "diff", "--binary"),
                     (p / "scratch").read_bytes()) for p in repos]

        before = snapshots()
        e.source_engine_dir = self.source
        e.source_engine_spec = str(self.source)
        e.extract_cli_schema = Mock(return_value={"max_num_seqs": {}})
        e._build_deterministic_inputs = Mock()
        with patch("redrsi_serve.runtime.workspace.introspect_model_and_engine", return_value={}):
            e.prepare_workspace()
        self.assertFalse((self.work / "notes").exists())
        self.assertFalse((self.work / ".git/objects/info/alternates").exists())
        self.assertEqual(snapshots(), before)

        result = e.apply_verify_and_commit_or_revert(c.req, {c.filename: c.changed}, 100)
        self.assertTrue(result["accepted"], result.get("reject_reason"))
        accepted_head = e.current_git_head()
        self.assertNotEqual(accepted_head, c.base)
        self.assertEqual(snapshots(), before)

        e._run_golden_accuracy.return_value = False, "mismatch", [], b""
        result = e.apply_verify_and_commit_or_revert(c.req, {c.filename: c.original}, 90)
        self.assertFalse(result["accepted"])
        self.assertEqual(e.current_git_head(), accepted_head)
        self.assertEqual(c.layer.read_text(), c.changed)
        self.assertEqual(snapshots(), before)
