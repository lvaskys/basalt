"""Write a version 2 .basalt file from a version 1 file, without re-quantizing anything.

    python3 tools/migrations/basalt_v1_to_v2.py OLD.basalt NEW.basalt [--reflink] [--force]

Every model section is copied byte for byte (its SHA-256 checked against OLD's table); `profile` is dropped; `hc8` is
computed from the file's own hyper-connection matrices (tools/convert/hc8.py); `meta` loses `profile`, `hc8`,
`sampling` and the converter's git revision, and records version 2. Sampling defaults that only `meta.sampling` held
move to `gguf_kv` as llama.cpp's general.sampling.* keys. Legacy folded Gyro layouts are upgraded to layout v8.
Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "convert"))
import hc8 as H  # noqa: E402
from model_file import HEADER_BYTES, SECTION_ALIGN, ModelFile, ModelWriter, _write_zeros  # noqa: E402

DROPPED = ("profile", "hc8", "meta")
LEGACY_GYRO = re.compile(rb"# experts v7: layer gu_type d_type offset blob_bytes \(n_expert (\d+), total (\d+)\)")
# meta.sampling key -> GGUF key
SAMPLING_KV = {"temperature": "general.sampling.temp", "top_p": "general.sampling.top_p",
               "top_k": "general.sampling.top_k", "min_p": "general.sampling.min_p",
               "repetition_penalty": "general.sampling.penalty_repeat",
               "penalty_last_n": "general.sampling.penalty_last_n"}


def die(msg: str):
    raise SystemExit(f"migration: {msg}")


def new_meta(meta: dict) -> dict:
    meta = dict(meta)
    kv = dict(meta.get("gguf_kv") or {})
    for key, value in (meta.pop("sampling", None) or {}).items():
        if key in SAMPLING_KV and value is not None:
            kv.setdefault(SAMPLING_KV[key], value)
    meta["gguf_kv"] = kv
    for key in ("profile", "hc8"):
        meta.pop(key, None)
    if isinstance(meta.get("converter"), dict):
        meta["converter"] = {k: v for k, v in meta["converter"].items() if k != "git"}
    meta["version"] = 2
    return meta


def check_section(model: ModelFile, name: str) -> None:
    if not model.verify(name):
        die(f"section {name}: its bytes do not match the SHA-256 in {model.path}'s table")


def upgraded_gyro_layout(old: ModelFile) -> bytes | None:
    if "experts.hadamard" not in old.sections or "experts.layout" not in old.sections:
        return None
    lines = old.read("experts.layout").splitlines()
    if not lines or not lines[0].startswith(b"# experts v7:"):
        return None
    check_section(old, "experts.layout")
    header = LEGACY_GYRO.fullmatch(lines[0])
    if not header or "experts" not in old.sections or not old.read("experts.hadamard").startswith(b"# basalt hadamard v1:"):
        die("expected the five-column Gyro v7 layout and its Hadamard section")
    n_expert, total = map(int, header.groups())
    if n_expert < 1 or total < 1 or total != old.section("experts")[1]:
        die("legacy Gyro layout: invalid expert count or section size")
    rows = [lines[0].replace(b"v7:", b"v8:").replace(b"blob_bytes", b"blob_bytes up_type")]
    offset = 0
    for layer, row in enumerate(lines[1:]):
        fields = row.split()
        if len(fields) != 5 or not all(f.isdigit() for f in fields):
            die(f"legacy Gyro layout: expected five integer columns for layer {layer}")
        l, _, _, at, size = map(int, fields)
        if l != layer or at != offset or size < 1:
            die(f"legacy Gyro layout: invalid layer, offset or blob size at layer {layer}")
        offset += n_expert * size
        # The legacy converter required gate and up to have the same type.
        rows.append(b" ".join(fields + [fields[1]]))
    if offset != total:
        die("legacy Gyro layout: expert rows do not cover the experts section")
    return b"\n".join(rows) + b"\n"


def write_v2(old: ModelFile, partial: Path, reflink: bool) -> int:
    end = HEADER_BYTES
    size = os.path.getsize(old.path)
    for name, (off, length, _) in sorted(old.sections.items(), key=lambda entry: entry[1][0]):
        if off % SECTION_ALIGN or off < end or off + length > size:
            die(f"section {name}: invalid section range")
        end = off + length
    check_section(old, "meta")
    meta = new_meta(json.loads(old.read("meta")))
    layout = upgraded_gyro_layout(old)
    dropped = (*DROPPED, "experts.layout") if layout is not None else DROPPED
    names = [name for name in old.names() if name not in dropped]

    if reflink:
        # Validate the cloned data before opening it for updates. Its retained section offsets are already aligned.
        keep = []
        for name in names:
            check_section(old, name)
            keep.append((name, *old.sections[name]))
            print(f"  {name:<44} {old.section(name)[1] / (1 << 30):9.3f} GiB", flush=True)
    else:
        keep = None

    w = ModelWriter(str(partial), keep=keep)
    try:
        if reflink:
            end = w.f.tell()
            for name in dropped:
                if name in old.sections:
                    off, size = old.section(name)
                    if off < end:
                        w.f.seek(off)
                        _write_zeros(w.f, min(size, end - off))
            w.f.seek(end)
        else:
            for name in names:
                off, size = old.section(name)
                w.add_file(name, old.path, off, size)
                if w.entries[-1][3] != old.sections[name][2]:
                    die(f"section {name}: its bytes do not match the SHA-256 in {old.path}'s table")
                print(f"  {name:<44} {size / (1 << 30):9.3f} GiB", flush=True)
        if layout is not None:
            w.add_bytes("experts.layout", layout)
            print("  experts.layout                               v7 -> v8", flush=True)
        try:
            table = H.from_writer(w)
        except H.Hc8Error as e:
            die(f"hc8: {e}")
        w.add_bytes("hc8", table)
        print(f"  {'hc8':<44} {len(table) / (1 << 30):9.3f} GiB", flush=True)
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        return len(w.entries)
    finally:
        w.f.close()


def migrate(src: Path, out: Path, *, reflink: bool = False, force: bool = False) -> None:
    if out.exists():
        if out.samefile(src):
            die("NEW must be another file than OLD")
        if not force:
            die(f"{out} exists (use --force to overwrite)")
    try:
        old = ModelFile(str(src), versions=(1, 2))
    except ValueError as e:
        die(str(e))
    if old.version != 1:
        die(f"{src} is .basalt version {old.version}; this script reads version 1")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=out.name + ".", dir=out.parent) as tmp:
        partial = Path(tmp) / "model.partial"
        if reflink:
            try:
                partial.touch(exist_ok=False)
                subprocess.run(["cp", "--reflink=always", "--", str(src), str(partial)], check=True)
            except (OSError, subprocess.CalledProcessError) as e:
                die(f"copy-on-write clone failed: {e}")
            old = ModelFile(str(partial), versions=(1,))
        count = write_v2(old, partial, reflink)
        if out.exists() and not force:
            die(f"{out} exists (use --force to overwrite)")
        os.replace(partial, out)
    print(f"done: {count} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - t0:.1f} s -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", help="the version 1 .basalt file (read only)")
    ap.add_argument("new", help="the version 2 .basalt file to write")
    ap.add_argument("--reflink", action="store_true", help="share disk extents with OLD (requires GNU cp and a reflink-capable filesystem)")
    ap.add_argument("--force", action="store_true", help="overwrite NEW")
    a = ap.parse_args()
    src, out = Path(a.old), Path(a.new)
    if not src.is_file():
        die(f"missing input: {src}")
    migrate(src, out, reflink=a.reflink, force=a.force)


if __name__ == "__main__":
    main()
