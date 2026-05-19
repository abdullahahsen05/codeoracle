from pathlib import Path
from git import Repo
from code_eval_harness.config import DATA_DIR


def repo_dir(repo: str) -> Path:
    return DATA_DIR / repo.replace("/", "__")


def clone_repo(repo: str) -> Path:
    target = repo_dir(repo)
    if target.exists() and (target / ".git").exists():
        return target
    # Remove partial/broken clone before retrying
    if target.exists():
        import shutil
        shutil.rmtree(target)
    url = f"https://github.com/{repo}.git"
    Repo.clone_from(url, target, depth=1)
    return target
