"""Read-only upstream inventory, pinned source snapshots and PyPI metadata."""
from __future__ import annotations
import concurrent.futures
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from basic_v2_common import sha, save_json

ROOT = Path(__file__).resolve().parent
REPOS = ("serengil/deepface", "justinshenk/fer", "cosanlab/py-feat", "sb-ai-lab/EmotiEffLib",
         "TadasBaltrusaitis/OpenFace", "Talented-Q/POSTER_V2", "zczcwh/POSTER", "microsoft/FERPlus",
         "cleanlab/cleanlab", "taotaonice/FER")


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "MimikStudio-research/1.0", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=35) as response:
        return response.read()


def repository(name):
    directory = ROOT/"third_party/github/sources"/name.replace("/", "__")
    directory.mkdir(parents=True, exist_ok=True)
    info = json.loads(get("https://api.github.com/repos/"+name))
    commit = json.loads(get("https://api.github.com/repos/"+name+"/commits/"+info["default_branch"]))["sha"]
    metadata = {"repository": info["full_name"], "url": info["html_url"], "stars": info["stargazers_count"],
                "forks": info["forks_count"], "archived": info["archived"], "pushed_at": info["pushed_at"],
                "default_branch": info["default_branch"], "commit": commit, "code_license": (info.get("license") or {}).get("spdx_id"),
                "description": info["description"], "source_files": {}, "weight_license_is_separate": True}
    candidates = ["README.md", "LICENSE", "LICENSE.md", "LICENSE.txt", "requirements.txt", "pyproject.toml", "setup.py"]
    if name == "sb-ai-lab/EmotiEffLib":
        candidates += ["emotiefflib/pyproject.toml", "emotiefflib/README.md", "emotiefflib/emotiefflib/facial_analysis.py"]
    if name == "serengil/deepface":
        candidates += ["deepface/models/demography/Emotion.py", "deepface/commons/package_utils.py"]
    if name == "cosanlab/py-feat":
        candidates += ["LICENSES/PYFEAT-V1.md", "LICENSES/PYFEAT-V2.md", "LICENSES/DATASETS.md"]
    if name == "microsoft/FERPlus":
        candidates += ["fer2013new.csv"]
    for filename in candidates:
        url = f"https://raw.githubusercontent.com/{info['full_name']}/{commit}/{filename}"
        try:
            content = get(url)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                continue
            raise
        destination = directory/filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        metadata["source_files"][filename] = {"url": url, "sha256": sha(destination), "bytes": len(content)}
    save_json(directory/"repository.json", metadata)
    return metadata


def main():
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(repository, name): name for name in REPOS}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                print(json.dumps({key: result[key] for key in ("repository", "stars", "code_license", "commit", "archived")}), flush=True)
            except Exception as error:
                results.append({"repository": futures[future], "error": str(error)})
                print(json.dumps(results[-1]), flush=True)
    packages = {}
    for name in ("emotiefflib", "deepface", "fer", "py-feat", "cleanlab", "onnxruntime"):
        value = json.loads(get(f"https://pypi.org/pypi/{name}/json"))["info"]
        packages[name] = {key: value.get(key) for key in ("version", "requires_python", "requires_dist", "license")}
    save_json(ROOT/"reports/github_integrations/research_inventory.json", {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "repositories": results, "pypi": packages})
    print(json.dumps({"packages": {k: {a: v[a] for a in ("version", "requires_python")} for k,v in packages.items()}}), flush=True)


if __name__ == "__main__":
    main()
