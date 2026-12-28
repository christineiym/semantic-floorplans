"""Check that this machine can run the probe and training. Prints PASS / WARN / FAIL per item.

    .venv/bin/python check_env.py
"""
import importlib.metadata as md
import os
import shutil
import sys

ok = True


def report(status, what, detail=""):
    global ok
    if status == "FAIL":
        ok = False
    print(f"[{status}] {what}" + (f": {detail}" if detail else ""), flush=True)


def check_data(here):
    """If the training data is unpacked, check it is complete (record checksums, every image present)."""
    import hashlib
    import json
    man_path = os.path.join(here, "data", "MANIFEST.json")
    if not os.path.exists(man_path):
        report("WARN", "training data", "not unpacked yet (only needed for training)")
        return
    man = json.load(open(man_path))
    for rel, info in man["files"].items():
        p = os.path.join(here, rel)
        if not os.path.exists(p):
            report("FAIL", rel, "missing"); continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h != info["sha256"]:
            report("FAIL", rel, "checksum mismatch: the copy is damaged; copy and unpack the data again"); continue
        base = os.path.dirname(p)
        missing = 0
        n = 0
        with open(p) as fh:
            for line in fh:
                if line.strip():
                    n += 1
                    for img in json.loads(line)["images"]:
                        missing += not os.path.exists(os.path.join(base, img))
        report("FAIL" if missing else "PASS", rel, f"{n} records" + (f", {missing} images MISSING" if missing else ", all images present"))
    for split in ["val", "test"]:
        p = os.path.join(here, "data", split, "items.csv")
        if os.path.exists(p):
            import csv
            rows = list(csv.DictReader(open(p)))
            missing = sum(not os.path.exists(os.path.join(here, "data", split, r["image"])) for r in rows)
            report("FAIL" if missing else "PASS", f"data/{split}/items.csv", f"{len(rows)} images" + (f", {missing} MISSING" if missing else ""))


def main():
    report("PASS" if sys.version_info[:2] == (3, 12) else "WARN", "python", sys.version.split()[0])
    import sysconfig
    inc = os.path.join(sysconfig.get_paths()["include"], "Python.h")
    report("PASS" if os.path.exists(inc) else "FAIL", "Python C headers (Triton compiles against them)",
           inc if os.path.exists(inc) else "missing: this .venv uses a system Python. Fix: rm -rf .venv && ./setup.sh")
    try:
        import torch
    except Exception as e:
        report("FAIL", "import torch", repr(e)); return
    report("PASS", "torch", f"{torch.__version__} (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        report("FAIL", "CUDA visible to PyTorch", "torch.cuda.is_available() is False; check nvidia-smi and the driver")
        return
    p = torch.cuda.get_device_properties(0)
    report("PASS", "GPU", f"{p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}")
    report("PASS" if torch.cuda.is_bf16_supported() else "FAIL", "bf16 support")
    try:
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        (a @ a).sum().item()
        report("PASS", "bf16 matmul on GPU")
    except Exception as e:
        report("FAIL", "bf16 matmul on GPU", repr(e))

    for pkg in ["transformers", "peft", "bitsandbytes", "accelerate", "flash-linear-attention", "triton", "torchvision"]:
        try:
            report("PASS", pkg, md.version(pkg))
        except md.PackageNotFoundError:
            report("FAIL" if pkg not in ("flash-linear-attention",) else "WARN", pkg, "not installed")

    try:
        import bitsandbytes as bnb
        lin = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
        x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        lin(x).sum().backward()
        report("PASS", "bitsandbytes 4-bit layer forward/backward")
    except Exception as e:
        report("FAIL", "bitsandbytes 4-bit layer", repr(e)[:300])

    try:
        import torch.nn.functional as F
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        B, T, H, K = 1, 128, 2, 64
        q, k, v = (torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
        g = F.logsigmoid(torch.randn(B, T, H, device="cuda", dtype=torch.float32))
        beta = torch.rand(B, T, H, device="cuda", dtype=torch.bfloat16).sigmoid()
        o, _ = chunk_gated_delta_rule(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, g=g, beta=beta)
        o.float().sum().backward()
        report("PASS", "flash-linear-attention (Triton) kernel forward/backward")
    except Exception as e:
        report("FAIL", "flash-linear-attention kernel", repr(e)[:300] +
               "\n       Training would crash in this kernel. Remove it to use the slower PyTorch path:"
               "\n       uv pip uninstall --python .venv/bin/python flash-linear-attention fla-core")

    try:
        from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
        report("PASS", "transformers has Qwen3.5")
    except Exception as e:
        report("FAIL", "transformers has Qwen3.5", repr(e))

    here = os.path.dirname(os.path.abspath(__file__))
    free = shutil.disk_usage(here).free / 2**30
    report("PASS" if free > 30 else "WARN", "free disk here", f"{free:.0f} GB (probe needs ~25 GB: models 13.5 + venv ~8)")
    try:
        with open("/proc/meminfo") as fh:
            mem = {l.split(":")[0]: int(l.split()[1]) for l in fh}
        avail = mem["MemAvailable"] / 2**20
        report("PASS" if avail > 10 else "WARN", "available RAM", f"{avail:.1f} GB")
    except OSError:
        pass
    for m in ["qwen3.5-4b", "qwen3.5-2b"]:
        d = os.path.join(here, "models", m)
        n = len([f for f in os.listdir(d) if f.endswith(".safetensors")]) if os.path.isdir(d) else 0
        report("PASS" if n else "WARN", f"model {m}", "downloaded" if n else "not downloaded yet (download_models.sh)")
    check_data(here)
    print("\nALL REQUIRED CHECKS PASSED" if ok else "\nSOME CHECKS FAILED (see FAIL lines above)")


if __name__ == "__main__":
    main()
