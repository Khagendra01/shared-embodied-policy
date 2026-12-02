"""Small, bounded Modal jobs. No model weights or datasets are downloaded locally."""
import json
from pathlib import Path

import modal

app = modal.App("shared-embodied-policy-preflight")
results = modal.Volume.from_name("sep-results", create_if_missing=True, version=2)
cpu_image = modal.Image.debian_slim(python_version="3.11")
gpu_image = cpu_image.pip_install("numpy==1.26.4", "torch==2.2.0")


@app.function(image=cpu_image, timeout=180, retries=0, max_containers=1,
              volumes={"/results": results})
def audit_upstream():
    """Resolve immutable upstream/model revisions and save a provenance lock."""
    import datetime
    import hashlib
    import urllib.request

    def read(url):
        request = urllib.request.Request(url, headers={"User-Agent": "sep-research-preflight"})
        with urllib.request.urlopen(request, timeout=25) as response:
            return response.read()

    repositories = {
        "openvla_oft": "moojink/openvla-oft",
        "libero": "Lifelong-Robot-Learning/LIBERO",
        "transformers": "moojink/transformers-openvla-oft",
        "dlimp": "moojink/dlimp_openvla",
    }
    lock = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "repositories": {}, "model": {}}
    for name, repo in repositories.items():
        metadata = json.loads(read(f"https://api.github.com/repos/{repo}"))
        branch = metadata["default_branch"]
        commit = json.loads(read(f"https://api.github.com/repos/{repo}/commits/{branch}"))["sha"]
        entry = {"url": f"https://github.com/{repo}.git", "commit": commit,
                 "license_spdx": (metadata.get("license") or {}).get("spdx_id")}
        # Preserve dependency manifests, not just a branch name.
        if name == "openvla_oft":
            entry["manifest_sha256"] = hashlib.sha256(read(
                f"https://raw.githubusercontent.com/{repo}/{commit}/pyproject.toml")).hexdigest()
        lock["repositories"][name] = entry
    model_id = "moojink/openvla-7b-oft-finetuned-libero-spatial"
    metadata = json.loads(read(f"https://huggingface.co/api/models/{model_id}"))
    lock["model"] = {"id": model_id, "revision": metadata["sha"],
                     "license": metadata.get("cardData", {}).get("license")}
    Path("/results/sources.lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    results.commit()
    return lock


@app.function(image=gpu_image, gpu="T4", timeout=120, retries=0, max_containers=1,
              volumes={"/results": results})
def gpu_smoke():
    """Verify CUDA and persist diagnostics; deliberately does not load a VLA."""
    import datetime
    import time
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the requested GPU container")
    torch.manual_seed(7)
    a = torch.randn(256, 256, device="cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    product = a @ a.T
    torch.cuda.synchronize()
    assert torch.isfinite(product).all().item()
    report = {"kind": "cuda_smoke_only", "gpu": torch.cuda.get_device_name(0),
              "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
              "matmul_seconds": time.perf_counter() - started,
              "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    Path("/results/gpu-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    results.commit()
    return report


@app.local_entrypoint()
def main(job: str = "audit"):
    if job not in {"audit", "gpu"}:
        raise ValueError("job must be audit or gpu")
    report = audit_upstream.remote() if job == "audit" else gpu_smoke.remote()
    destination = Path("artifacts")
    destination.mkdir(exist_ok=True)
    filename = "sources.lock.json" if job == "audit" else "gpu-smoke.json"
    (destination / filename).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
