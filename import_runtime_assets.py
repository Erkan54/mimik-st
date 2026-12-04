"""Import verified runtime weights from your authorized local model package.

The source repository deliberately contains no face photos or model binaries.
Every imported file must match runtime_assets.manifest.json exactly.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile


def digest_stream(handle):
    value=hashlib.sha256()
    for chunk in iter(lambda:handle.read(1024*1024),b""):value.update(chunk)
    return value.hexdigest()


def import_assets(root,source):
    root,source=Path(root).resolve(),Path(source).resolve()
    manifest=json.loads((root/"runtime_assets.manifest.json").read_text(encoding="utf-8"))
    results=[]
    archive=zipfile.ZipFile(source) if source.is_file() else None
    try:
        for name,spec in manifest["assets"].items():
            destination=(root/name).resolve()
            if not destination.is_relative_to(root):raise ValueError("Unsafe runtime asset path")
            if destination.exists():
                with destination.open("rb") as handle:actual=digest_stream(handle)
                if actual!=spec["sha256"]:raise ValueError("Existing model differs; refusing to overwrite: "+name)
                results.append({"path":name,"status":"already_verified"})
                continue
            if archive:
                entry=next((key for key in ("Mimik_Studio/"+name,name) if key in archive.namelist()),None)
                if entry is None:raise FileNotFoundError("Runtime package lacks "+name)
                opener=lambda key=entry:archive.open(key)
            else:
                original=(source/name).resolve()
                if not original.is_relative_to(source):raise ValueError("Unsafe source path")
                opener=lambda path=original:path.open("rb")
            with opener() as handle:actual=digest_stream(handle)
            if actual!=spec["sha256"]:raise ValueError("Runtime asset checksum mismatch: "+name)
            destination.parent.mkdir(parents=True,exist_ok=True)
            temporary=destination.with_name(destination.name+".part")
            with opener() as handle,temporary.open("wb") as target:shutil.copyfileobj(handle,target,1024*1024)
            with temporary.open("rb") as handle:copied=digest_stream(handle)
            if copied!=spec["sha256"]:raise ValueError("Copied model checksum mismatch: "+name)
            os.replace(temporary,destination)
            results.append({"path":name,"status":"imported_verified"})
    finally:
        if archive:archive.close()
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-local",type=Path,required=True,help="Authorized source workspace or runtime package ZIP")
    args=parser.parse_args()
    result=import_assets(Path(__file__).resolve().parent,args.from_local)
    print(json.dumps({"verified_assets":len(result),"status":"ready"},indent=2))
