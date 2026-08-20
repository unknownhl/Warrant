"""Build patch contexts from manifest fix groups."""

from __future__ import annotations

from typing import List

from . import git_utils
from .schemas import FixGroupTask, FixInstance


def build_fix_instance(
    repo_path: str,
    task_id: str,
    group: FixGroupTask,
) -> FixInstance:
    commits = [git_utils.normalize_commit(repo_path, commit) for commit in group.commits]
    if not commits:
        raise ValueError("fix group {0} has no commits".format(group.group_id))

    linear = _is_linear_group(repo_path, commits)
    if linear:
        base_commit = git_utils.get_first_parent(repo_path, commits[0])
        if not base_commit:
            raise ValueError("fix commit {0} has no parent".format(commits[0]))
        patched_commit = commits[-1]
        patch_text = git_utils.get_diff_between(repo_path, base_commit, patched_commit)
        changed_files = git_utils.get_changed_files(repo_path, base_commit, patched_commit)
    else:
        base_commit = git_utils.get_first_parent(repo_path, commits[0])
        if not base_commit:
            raise ValueError("fix commit {0} has no parent".format(commits[0]))
        patched_commit = commits[0]
        patch_text = "\n\n".join(
            [
                "### non-linear fix commit {0}\n{1}".format(commit, git_utils.get_commit_patch(repo_path, commit))
                for commit in commits
            ]
        )
        changed_files = sorted(
            {
                path
                for commit in commits
                for path in git_utils.get_commit_changed_files(repo_path, commit)
            }
        )

    return FixInstance(
        task_id=task_id,
        group_id=group.group_id,
        repo_path=repo_path,
        commits=commits,
        base_commit=base_commit,
        patched_commit=patched_commit,
        patch_text=patch_text,
        changed_files=changed_files,
        linear=linear,
    )


def validate_fix_commits_exist(repo_path: str, groups: List[FixGroupTask]) -> None:
    missing = []
    for group in groups:
        for commit in group.commits:
            if not git_utils.commit_exists(repo_path, commit):
                missing.append(commit)
    if missing:
        raise ValueError("Missing fix commits in {0}: {1}".format(repo_path, ", ".join(missing)))


def _is_linear_group(repo_path: str, commits: List[str]) -> bool:
    if len(commits) <= 1:
        return True
    for prev, nxt in zip(commits, commits[1:]):
        if not git_utils.is_ancestor(repo_path, prev, nxt):
            return False
    return True
