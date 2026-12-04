"""Acquire expression-only ONNX weights from pinned official upstreams."""
import concurrent.futures
import json
import os
import urllib.request
from pathlib import Path
from basic_v2_common import save_json, sha

ROOT = Path(__file__).resolve().parent


def acquire(identifier, filename, url, source, labels, size, normalization):
    destination = ROOT/"models/github"/filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix+".part")
        request = urllib.request.Request(url, headers={"User-Agent": "MimikStudio/1"})
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as handle:
            for chunk in iter(lambda: response.read(1024*1024), b""):
                handle.write(chunk)
        if temporary.stat().st_size < 100_000:
            raise ValueError("Expected model weights, received a short response")
        os.replace(temporary, destination)
    return {"id": identifier, "path": destination.relative_to(ROOT).as_posix(), "sha256": sha(destination),
            "bytes": destination.stat().st_size, "url": url, "source_repository": source, "labels": labels,
            "input_size": size, "normalization": normalization, "input_color": "replicated_grayscale",
            "runtime": "onnx", "code_license": "Apache-2.0" if "EmotiEff" in source else "MIT",
            "weight_provenance": "Upstream pretrained artifact; source-data/model rights are separate from code license.",
            "evaluation_overlap": "Upstream training image identities cannot be fully audited against local web image sources.",
            "crying_supported": False}


def main():
    info = json.loads((ROOT/"third_party/github/sources/sb-ai-lab__EmotiEffLib/repository.json").read_text(encoding="utf-8"))
    base = f"https://raw.githubusercontent.com/{info['repository']}/{info['commit']}/models/affectnet_emotions/onnx/"
    jobs = [
        ("emotieff_b0", "enet_b0_8_best_vgaf.onnx", base+"enet_b0_8_best_vgaf.onnx", info["repository"],
         ["anger", "contempt", "disgust", "fear", "smile", "neutral", "sad_face", "surprise"], 224, "imagenet_rgb"),
        ("emotieff_b2", "enet_b2_7.onnx", base+"enet_b2_7.onnx", info["repository"],
         ["anger", "disgust", "fear", "smile", "neutral", "sad_face", "surprise"], 260, "imagenet_rgb"),
        ("deepface", "deepface_emotion.onnx", "https://github.com/serengil/deepface_models/releases/download/v1.0/facial_expression_model_weights.onnx", "serengil/deepface",
         ["anger", "disgust", "fear", "smile", "sad_face", "surprise", "neutral"], 48, "raw_0_255_nhwc"),
    ]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(acquire, *job): job[0] for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps({k: result[k] for k in ("id", "path", "bytes", "sha256")}), flush=True)
    save_json(ROOT/"models/github/registry.json", {"schema_version": 1, "models": results,
              "scope": "Expression-only research integration. No identity, age, gender, or ethnicity inference is enabled."})


if __name__ == "__main__":
    main()
