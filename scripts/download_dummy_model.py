#!/usr/bin/env python3
"""Mirror a Hugging Face model with synthetic checkpoints and no weight downloads."""

from __future__ import annotations

import argparse
import fnmatch
import io
import json
import mmap
import os
import pickle
import re
import struct
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import requests
from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from huggingface_hub.utils import build_hf_headers
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PYTORCH_SUFFIXES = {".bin", ".ckpt", ".pt", ".pth"}
WEIGHT_SUFFIXES = PYTORCH_SUFFIXES | {".safetensors", ".gguf", ".h5", ".msgpack", ".onnx", ".onnx_data", ".pb", ".pdparams", ".tflite"}
MAX_METADATA_BYTES = 64 * 1024**2
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class RemoteFile(io.RawIOBase):
    """Seekable HTTP Range reader for checkpoint headers and ZIP directories."""

    def __init__(self, url: str, size: int, *, hf_auth=True):
        super().__init__()
        self.url = url
        self.size = size
        self.offset = 0
        self.session = requests.Session()
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        if hf_auth:
            self.session.headers.update(build_hf_headers())
        self.session.headers["Accept-Encoding"] = "identity"

    def close(self):
        self.session.close()
        super().close()

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.offset, os.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise OSError("Negative file offset")
        self.offset = base + offset
        return self.offset

    def tell(self):
        return self.offset

    def read(self, size=-1):
        size = self.size - self.offset if size < 0 else min(size, self.size - self.offset)
        if size <= 0:
            return b""
        if size > MAX_METADATA_BYTES:
            raise ValueError(f"Checkpoint metadata request exceeds {MAX_METADATA_BYTES} bytes")
        last = self.offset + size - 1
        with self.session.get(self.url, headers={"Range": f"bytes={self.offset}-{last}"}, stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if response.status_code != 206 or not match or tuple(map(int, match.groups())) != (self.offset, last, self.size):
                raise OSError(f"Server did not honor the requested checkpoint byte range for {self.url}")
            data = response.raw.read(size + 1)
        if len(data) != size:
            raise OSError(f"Incomplete checkpoint metadata for {self.url}")
        self.offset += size
        return data


def write_safetensors(source, target, *, metadata_only):
    size = struct.unpack("<Q", source.read(8))[0]
    if not 0 < size <= MAX_METADATA_BYTES:
        raise ValueError(f"Invalid safetensors header length: {size}")
    header = json.loads(source.read(size))
    metadata = header.get("__metadata__", {})
    if metadata.get("_is_dummy_meta") == "true":
        raise ValueError("Source already contains LightX2V dummy metadata")
    tensors = {name: value for name, value in header.items() if name != "__metadata__"}
    if not tensors:
        raise ValueError("Checkpoint contains no tensors")
    payload_size = max(tensor["data_offsets"][1] for tensor in tensors.values())
    source.seek(0, os.SEEK_END)
    if source.tell() != 8 + size + payload_size:
        raise ValueError("Safetensors header does not match checkpoint size")
    if metadata_only:
        metadata = metadata | {
            "_is_dummy_meta": "true",
            "_tensor_meta": json.dumps({name: {"shape": value["shape"], "dtype": value["dtype"]} for name, value in tensors.items()}, separators=(",", ":")),
        }
        header = {"__metadata__": metadata}
        payload_size = 0
    else:
        header["__metadata__"] = metadata | {"_dummy_zero_weights": "true"}
    write_sparse_safetensors(target, header, payload_size)


def write_sparse_safetensors(target, header, payload_size):
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with target.open("wb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        output.truncate(output.tell() + payload_size)


def write_pytorch(source, target):
    import torch
    from torch.utils._pytree import tree_map_only

    # Torch ZIP archives store the object graph in data.pkl and tensor bytes in
    # separate data/ records. Meta loading only needs the object graph.
    with zipfile.ZipFile(source) as archive, tempfile.TemporaryFile() as checkpoint:
        entries = archive.infolist()
        pickle_entries = [entry for entry in entries if entry.filename.count("/") == 1 and entry.filename.endswith("/data.pkl")]
        if len(pickle_entries) != 1:
            raise ValueError("Expected a torch.save ZIP archive with one data.pkl record")
        prefix = pickle_entries[0].filename.removesuffix("data.pkl")
        if pickle_entries[0].file_size > MAX_METADATA_BYTES:
            raise ValueError("PyTorch checkpoint data.pkl exceeds the metadata limit")
        with zipfile.ZipFile(checkpoint, "w") as empty:
            for entry in entries:
                name = entry.filename
                if name.startswith(prefix + "data/") and not entry.is_dir():
                    empty.writestr(name, b"")
                elif name in {prefix + item for item in ("data.pkl", "version", "byteorder", ".format_version", ".storage_alignment")}:
                    if entry.file_size > MAX_METADATA_BYTES:
                        raise ValueError(f"PyTorch checkpoint record too large: {name}")
                    empty.writestr(name, archive.read(entry))
        checkpoint.seek(0)
        structure = torch.load(checkpoint, map_location="meta", weights_only=True)

    weights = tree_map_only(torch.Tensor, lambda tensor: torch.empty_like(tensor, device="cpu"), structure)
    with target.open("wb") as output, torch.serialization.skip_data():
        torch.save(weights, output)


def seed_hunyuan3d_surface(path):
    import torch

    # Keep the full geometry decoder workload and give marching cubes a surface
    # to extract. The first three cosine features are cos(x), cos(y), cos(z).
    with torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        vae = torch.load(path, mmap=True, weights_only=True)["vae"]
    query = vae["geo_decoder.query_proj.weight"]
    if query.shape[1] != 51:
        raise ValueError("Unexpected Hunyuan3D-2.1 Fourier feature layout")
    query[0, 27::8].fill_(1)
    vae["geo_decoder.query_proj.bias"][0] = -2.99
    vae["geo_decoder.ln_post.weight"][0] = 1
    vae["geo_decoder.output_proj.weight"][0, 0] = 0.03


@contextmanager
def new_weight_file(target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.chmod(0o644)
        if target.exists() and target.stat().st_size:
            raise FileExistsError(target)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def create_dummy(source, target: Path, *, metadata_only=False, seed_surface=False):
    with new_weight_file(target) as temporary:
        if target.suffix == ".safetensors":
            write_safetensors(source, temporary, metadata_only=metadata_only)
        elif target.suffix in PYTORCH_SUFFIXES and not metadata_only:
            write_pytorch(source, temporary)
            if seed_surface:
                seed_hunyuan3d_surface(temporary)
        else:
            raise ValueError(f"Unsupported dummy checkpoint format: {target.suffix}")


def build_from_config(directory: Path, output: Path, metadata_only):
    import torch

    config = json.loads((directory / "config.json").read_text())
    if "_class_name" in config:
        import diffusers

        model_class = getattr(diffusers, config["_class_name"])
        with torch.device("meta"):
            model = model_class.from_config(config)
        filename = "diffusion_pytorch_model.safetensors"
    else:
        import transformers

        model_class = getattr(transformers, config["architectures"][0])
        model_config = transformers.AutoConfig.from_pretrained(directory, local_files_only=True)
        with torch.device("meta"):
            model = model_class(model_config)
        filename = "model.safetensors"

    state = model.state_dict()
    index_path = directory / f"{filename}.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        weight_map = dict.fromkeys(state, filename)
    if not weight_map:
        raise ValueError(f"No checkpoint tensor names found in {directory}")
    names = {name: name for name in weight_map}
    if hasattr(model, "_get_key_renaming_mapping"):
        names = model._get_key_renaming_mapping(list(weight_map), getattr(model, "_checkpoint_conversion_mapping", None))
    if missing := set(names.values()) - state.keys():
        raise ValueError(f"Model and shard index disagree. Missing tensors: {sorted(missing)[:8]}")

    dtypes = {
        torch.bfloat16: "BF16",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.int16: "I16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bool: "BOOL",
    }
    shards = {}
    for key, shard in weight_map.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name: {shard!r}")
        tensor = state[names[key]]
        dtype = torch.bfloat16 if tensor.dtype.is_floating_point else tensor.dtype
        shards.setdefault(shard, {})[key] = (list(tensor.shape), dtypes[dtype], tensor.numel() * dtype.itemsize)

    for shard, tensors in shards.items():
        target = output / shard
        if target.exists() and target.stat().st_size:
            continue
        metadata = {"format": "pt"}
        offset = 0
        header = {"__metadata__": metadata}
        if any(fnmatch.fnmatchcase(shard, pattern) for pattern in metadata_only):
            metadata["_is_dummy_meta"] = "true"
            metadata["_tensor_meta"] = json.dumps({name: {"shape": shape, "dtype": dtype} for name, (shape, dtype, _) in tensors.items()}, separators=(",", ":"))
        else:
            metadata["_dummy_zero_weights"] = "true"
            for name, (shape, dtype, size) in tensors.items():
                header[name] = {"shape": shape, "dtype": dtype, "data_offsets": [offset, offset + size]}
                offset += size
        with new_weight_file(target) as temporary:
            write_sparse_safetensors(temporary, header, offset)
        print(f"{target}: {target.stat().st_blocks * 512:,} bytes allocated on disk", flush=True)


def mirror(args):
    if args.modelscope:
        base_url = f"https://www.modelscope.cn/api/v1/models/{args.repo_id}/repo"
        revision = args.revision or "master"
        response = requests.get(f"{base_url}/files", params={"Revision": revision, "Recursive": "true"}, timeout=45)
        response.raise_for_status()
        files = [SimpleNamespace(rfilename=item["Path"], size=item["Size"]) for item in response.json()["Data"]["Files"] if item["Type"] != "tree"]
    else:
        info = HfApi().model_info(args.repo_id, revision=args.revision or "main", files_metadata=True)
        revision = info.sha
        files = info.siblings
    print(f"{args.repo_id}@{revision} -> {args.output}", flush=True)
    for item in files:
        path = PurePosixPath(item.rfilename)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Invalid repository path: {item.rfilename!r}")

    def weight_file(item):
        return Path(item.rfilename).suffix.lower() in WEIGHT_SUFFIXES or any(fnmatch.fnmatchcase(item.rfilename, pattern) for pattern in args.weight_pattern)

    def source_url(name):
        if args.modelscope:
            return requests.Request("GET", base_url, params={"Revision": revision, "FilePath": name}).prepare().url
        return hf_hub_url(args.repo_id, name, revision=revision)

    def download_asset(item):
        name = item.rfilename
        if not args.modelscope:
            hf_hub_download(args.repo_id, name, revision=revision, local_dir=args.output)
            return
        target = args.output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(source_url(name), stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                try:
                    for chunk in response.iter_content(chunk_size=1024**2):
                        output.write(chunk)
                    if output.tell() != item.size:
                        raise OSError(f"Incomplete asset: {name}")
                    output.close()
                    temporary.chmod(0o644)
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)

    def prepare_weight(item):
        name = item.rfilename
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size:
            print(f"Keeping {name}", flush=True)
        elif args.prepare_only or any(fnmatch.fnmatchcase(name, pattern) for pattern in args.skip_weight):
            path.touch(exist_ok=True)
        else:
            metadata_only = any(fnmatch.fnmatchcase(name, pattern) for pattern in args.metadata_only)
            with RemoteFile(source_url(name), item.size, hf_auth=not args.modelscope) as source:
                create_dummy(source, path, metadata_only=metadata_only, seed_surface=name == args.hunyuan3d_surface)
            print(f"{name}: {path.stat().st_blocks * 512:,} bytes allocated on disk", flush=True)

    def process(operation, item):
        try:
            operation(item)
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile, struct.error) as error:
            print(f"Failed {item.rfilename}: {error}", flush=True)
            return False
        return True

    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".dummy-model.lock"), ThreadPoolExecutor(max_workers=args.workers) as pool:
        assets = [item for item in files if not weight_file(item)]
        weights = [item for item in files if weight_file(item)]
        downloaded = list(pool.map(lambda item: process(download_asset, item), assets))
        prepared = list(pool.map(lambda item: process(prepare_weight, item), weights))
    print(f"Assets: {sum(downloaded)}/{len(assets)}. Weight paths: {sum(prepared)}/{len(weights)}.", flush=True)
    return 0 if all(downloaded) and all(prepared) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id", nargs="?", help="Hugging Face model repository")
    parser.add_argument("output", type=Path)
    parser.add_argument("--from-config", type=Path, help="Build safetensors using a local component config and optional shard index")
    parser.add_argument("--revision")
    parser.add_argument("--modelscope", action="store_true", help="Use ModelScope for an auxiliary model unavailable on Hugging Face")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true", help="Download assets and leave empty weight files")
    parser.add_argument("--weight-pattern", action="append", default=[], help="Treat an additional repository-relative glob as weights")
    parser.add_argument("--skip-weight", action="append", default=[], help="Leave selected weights empty")
    parser.add_argument("--metadata-only", action="append", default=[], help="Write LightX2V dummy metadata for selected safetensors globs")
    parser.add_argument("--hunyuan3d-surface", metavar="FILE", help="Seed the Hunyuan3D-2.1 shape checkpoint with a synthetic surface for mesh extraction")
    args = parser.parse_args()
    if args.from_config:
        if args.repo_id:
            parser.error("Pass a local config directory or a repository ID")
        args.output.mkdir(parents=True, exist_ok=True)
        with FileLock(args.output / ".dummy-model.lock"):
            build_from_config(args.from_config, args.output, args.metadata_only)
        return 0
    if not args.repo_id or args.workers < 1:
        parser.error("Pass a repository ID and a positive worker count")
    return mirror(args)


if __name__ == "__main__":
    raise SystemExit(main())
