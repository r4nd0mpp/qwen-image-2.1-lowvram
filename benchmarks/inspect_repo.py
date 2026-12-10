import json, struct, urllib.request
from huggingface_hub import HfApi, hf_hub_url

REPO = "abenzerps/Qwen-Image-2.1-Turbo-Quantized"

def read_safetensors_header(repo_id, filename):
    url = hf_hub_url(repo_id=repo_id, filename=filename)
    req = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        hdr_len = struct.unpack("<Q", r.read(8))[0]
    req2 = urllib.request.Request(url, headers={"Range": f"bytes=8-{8+hdr_len-1}", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req2, timeout=30) as r:
        hdr = json.loads(r.read(hdr_len).decode("utf-8"))
    return hdr_len, hdr

def main():
    api = HfApi()
    info = api.model_info(REPO, files_metadata=True)
    print(f"Repo: {info.id} | Last modified: {info.last_modified}")
    print("\n--- Files ---")
    int8_file = None
    for s in info.siblings:
        sz = f"{s.size/1e9:.2f} GB" if s.size else "?"
        print(f"  {s.rfilename:62s} {sz}")
        if "int8" in s.rfilename.lower() and s.rfilename.endswith(".safetensors") and "text_encoder" not in s.rfilename.lower():
            int8_file = s.rfilename

    if not int8_file:
        print("\nNo DiT int8 safetensors found.")
        return

    print(f"\n--- Inspecting safetensors header: {int8_file} ---")
    hdr_len, hdr = read_safetensors_header(REPO, int8_file)
    meta = hdr.pop("__metadata__", {})
    print(f"Header size: {hdr_len} bytes | Total tensors: {len(hdr)}")
    print("Metadata:", json.dumps(meta, indent=2)[:1500])

    # Summarize dtypes, total bytes, and block structure
    dtype_counts = {}
    total_bytes = 0
    block_indices = set()
    sample_block0 = []
    other_keys = []
    for k, v in hdr.items():
        dt = v["dtype"]
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
        off = v["data_offsets"]
        total_bytes += (off[1] - off[0])
        parts = k.split(".")
        found_blk = False
        for idx, p in enumerate(parts):
            if p.isdigit():
                block_indices.add(int(p))
                if int(p) == 0:
                    sample_block0.append((k, dt, v["shape"]))
                found_blk = True
                break
        if not found_blk:
            other_keys.append((k, dt, v["shape"]))

    print(f"\nTotal tensor bytes: {total_bytes/1e9:.3f} GB")
    print("Dtype counts:", dtype_counts)
    print(f"Detected numeric block indices: {min(block_indices) if block_indices else None}..{max(block_indices) if block_indices else None} (count={len(block_indices)})")

    print("\n--- Sample Block 0 Tensors (first 30) ---")
    for k, dt, sh in sorted(sample_block0)[:30]:
        print(f"  {k:65s} {dt:6s} {sh}")

    print("\n--- Non-Block Tensors (first 20) ---")
    for k, dt, sh in sorted(other_keys)[:20]:
        print(f"  {k:65s} {dt:6s} {sh}")

if __name__ == "__main__":
    main()
