"""Self-contained source snapshots for long-running experiment lineages."""
import os
import subprocess
from pathlib import Path


class WorkspaceIsolationError(RuntimeError):
    """A workspace identity error must stop the experiment before any repair or patch."""


def engine_file(engine_dir, relative_path) -> Path:
    """Return the exact file owned by a transaction, without following aliases."""
    root = Path(engine_dir)
    rel = Path(relative_path)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or ".git" in rel.parts:
        raise WorkspaceIsolationError(f"Invalid engine file: {rel}")
    path = root / rel
    if root.is_symlink() or path.resolve() != root.resolve() / rel:
        raise WorkspaceIsolationError(f"Cannot modify a symlink in the engine workspace: {rel}")
    return path


def validate_git_environment() -> None:
    """A subprocess cwd cannot override Git's inherited repository, index or object paths."""
    redirects = {
        "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_CONFIG", "GIT_SHALLOW_FILE",
        "GIT_GRAFT_FILE", "GIT_CONFIG_PARAMETERS",
    }.intersection(os.environ)
    if os.environ.get("GIT_CONFIG_COUNT", "0") != "0":
        redirects.add("GIT_CONFIG_COUNT")
    if redirects:
        raise WorkspaceIsolationError("Unset Git overrides before starting an experiment: " + ", ".join(sorted(redirects)))


def validate_git_repository(engine_dir) -> None:
    """Require a standalone checkout. Never let Git discover an enclosing repository."""
    validate_git_environment()
    engine = Path(engine_dir)
    git_dir = engine / ".git"
    if engine.is_symlink() or git_dir.is_symlink() or not git_dir.is_dir():
        raise WorkspaceIsolationError(f"Expected an independent Git repository with a real .git directory in {engine}")
    for name in ("HEAD", "config", "index", "objects", "refs", "logs", "packed-refs", "commondir"):
        if (git_dir / name).is_symlink():
            raise WorkspaceIsolationError(f"Git metadata must not be a symlink: {git_dir / name}")
    if (git_dir / "objects/info/alternates").exists():
        raise WorkspaceIsolationError(f"Engine Git object storage must be independent: {git_dir}")
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel", "--absolute-git-dir", "--git-common-dir"],
            cwd=engine, capture_output=True, text=True, timeout=15, check=True,
        )
        # Older Git releases report the common directory relative to the working tree.
        paths = [(engine / line).resolve() for line in result.stdout.splitlines()]
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        raise WorkspaceIsolationError(f"Cannot verify Git checkout in {engine}") from exc
    if paths != [engine.resolve(), git_dir.resolve(), git_dir.resolve()]:
        raise WorkspaceIsolationError(f"Git worktree, Git directory or common directory does not belong to {engine}")


def validate_engine_workspace(run_dir, engine_dir, *, allow_uninitialized=False, source_engine_dir=None) -> None:
    """Only a fresh experiment may create a checkout in an absent or empty engine directory."""
    validate_git_environment()
    engine = Path(engine_dir)
    expected = Path(run_dir).resolve() / "engine"
    if engine.is_symlink() or engine.resolve() != expected:
        raise WorkspaceIsolationError(f"Expected a real engine directory at {expected}")
    if source_engine_dir is not None:
        source = Path(source_engine_dir).resolve()
        if source == expected or expected in source.parents:
            raise WorkspaceIsolationError(f"Engine workspace overlaps its source repository: {source}")
    if allow_uninitialized and (not engine.exists() or (engine.is_dir() and not any(engine.iterdir()))):
        return
    validate_git_repository(engine)


def clone_independent(source, destination, *, no_checkout=False):
    # --shared chains eventually hit Git's alternate-object nesting limit and
    # depend on every ancestor's GC/lifetime. Pack transfer resolves the source
    # once and leaves the new run with its own complete object database.
    validate_git_environment()
    if Path(destination).is_symlink():
        raise WorkspaceIsolationError(f"Git clone destination must not be a symlink: {destination}")
    command=['git','clone','--no-local']
    if no_checkout:
        command.append('--no-checkout')
    command.extend([str(source),str(destination)])
    result=subprocess.run(command,capture_output=True,text=True,timeout=180)
    if result.returncode:
        raise RuntimeError(f'Independent source clone failed: {result.stderr[-2400:]}')
    validate_git_repository(destination)
