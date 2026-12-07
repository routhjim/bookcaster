"""What a book keeps and what is waste (bookcaster tidy / archive).

A book's folder holds its essentials (the text, the recordings, the cast, looks and plans, the character sheets, each
character's LoRA in use, the figures, sets and keys, the finished audio and video) beside what making them left
behind. Only what a rule below names is waste; everything else stays. The rules name leftovers the flow itself can
tell are no longer read:

  lora        a trained character LoRA's leftovers, once its pick stands (lora/USE names a file that exists): the
              other training steps, the training state kept to resume a training, the training cache, and the copy
              of the LoRA before it (lora.prev)
  old flow    the work folder of the retired staging flow (work/video/<chapter>/mannequin)
  superseded  folders set aside under a dated name when their content was made again (work/video/old-MMDD,
              charlora_old_MMDD, charlora_prev_MMDD), and a place's snapshots before a rebuild, all but the newest
  cloud       the raw point cloud the shape model writes beside every model it makes (<name>.ply beside
              <name>.glb): nothing reads it
  shaped      in the 3D build area (lab/img3d_props): the shape model's own model, texture and cut-out of a piece
              whose finished object stands in the library with its checks passed (the library holds the object
              and its textures; like a LoRA's training leftovers once its pick stands); and of a piece whose
              object stands there with its checks failed, once a day old (a failed try that is made again is
              cleared at once by the flow itself; one still there a day on is kept as it is)

tidy() lists them (and removes them when told to); archive() copies a book without them to another disk.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

AUTO = ("lora", "cloud")         # what a finished job clears by itself: what a LoRA's pick proves unused, and the
                                 # point clouds nothing reads
BUILD_AGE_H = 1                  # the shared 3D build area: nothing written in the last hour is touched (a piece
                                 # another job is making now; a day here kept 38 GB of a day's rebuilds, 12-07)
FAILED_AGE_H = 24                # a piece whose object failed its checks: its files stay this long (a try made again)
DATED = re.compile(r"^(old-\d{4}|charlora_(old|prev)_\d{4})$")


def lora_waste(who: Path) -> list:
    """One character's LoRA folder (charlora/<who>): its leftovers, none while no pick stands."""
    ld = who / "lora"
    use = ld / "USE"
    if not use.is_file():
        return []
    name = use.read_text().strip()
    if not name or not (ld / name).is_file():
        return []
    out = [(p, "lora", "a training step not in use") for p in sorted(ld.glob("step_*.safetensors")) if p.name != name]
    out += [(p, "lora", "training state, kept only to resume a training") for p in sorted(ld.glob("*.pt"))]
    if (ld / "cache").is_dir():
        out.append((ld / "cache", "lora", "the training cache"))
    if (who / "lora.prev").is_dir():
        out.append((who / "lora.prev", "lora", "the LoRA before the one in use"))
    return out


def waste(book: Path) -> list:
    """[(path, kind, why)] of a book's waste, by the rules above."""
    vd = Path(book) / "work" / "video"
    out = []
    if not vd.is_dir():
        return out
    for who in sorted((vd / "charlora").glob("*")) if (vd / "charlora").is_dir() else []:
        if who.is_dir():
            out += lora_waste(who)
    for d in sorted(vd.glob("*/mannequin")):
        if d.is_dir():
            out.append((d, "old flow", "the retired staging flow's work"))
    for d in sorted(vd.iterdir()):
        if d.is_dir() and DATED.match(d.name):
            out.append((d, "superseded", "set aside when it was made again"))
    out += cloud_waste(vd)
    for h in sorted(vd.glob("engine/*/history")):
        snaps = sorted((s for s in h.iterdir() if s.is_dir()), key=lambda s: s.stat().st_mtime)
        try:                 # (the snapshot marked as the place's approved state stays: tools/assets/place_keep.py)
            keep = json.loads((h.parent / "approved.json").read_text()).get("snapshot")
        except (OSError, ValueError, AttributeError):
            keep = None
        out += [(s, "superseded", "a place's snapshot before a rebuild, not the newest") for s in snaps[:-1]
                if s.name != keep]
    return out


def cloud_waste(root: Path, min_age_h: float = 0) -> list:
    """The point clouds under root: <name>.ply with <name>.glb beside it (the shape model's pair)."""
    import time
    old = time.time() - min_age_h * 3600
    return [(f, "cloud", "the shape model's raw point cloud, read by nothing")
            for f in sorted(Path(root).rglob("*.ply"))
            if f.is_file() and not f.is_symlink() and f.with_suffix(".glb").exists() and f.stat().st_mtime <= old]


def build_waste(ue_home: Path, min_age_h: float = BUILD_AGE_H) -> list:
    """The 3D build area's waste (ue_home/lab): the point clouds, and what the shape model left of every piece whose
    finished object (<id>_tr) is in the library's manifest with its exported model there: its checks passed, or
    failed and the files FAILED_AGE_H old."""
    import json
    import time
    ue_home = Path(ue_home)
    lab, lib = ue_home / "lab", ue_home / "library"
    if not lab.is_dir():
        return []
    out = cloud_waste(lab, min_age_h)
    try:
        assets = json.loads((lib / "manifest.json").read_text()).get("assets") or {}
    except (OSError, ValueError):
        assets = {}
    now = time.time()
    for aid, m in sorted(assets.items()):
        if not (aid.endswith("_tr") and isinstance(m, dict) and m.get("dir")):
            continue
        if not (lib / m["dir"] / "export" / f"{aid}.glb").is_file():
            continue
        old = now - (min_age_h if m.get("checks_passed") is True else max(min_age_h, FAILED_AGE_H)) * 3600
        did = aid[:-3]
        for f in (lab / "img3d_props" / f"{did}{e}" for e in (".glb", "_base.png", "_cutout.png")):
            if f.is_file() and not f.is_symlink() and f.stat().st_mtime <= old:
                out.append((f, "shaped", "the shape model's files of a piece whose finished object is in the library"))
    return out


def size(p: Path) -> int:
    """Bytes on disk of a file or a folder."""
    if Path(p).is_file():
        return Path(p).stat().st_size
    r = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True)
    try:
        return int(r.stdout.split()[0])
    except (IndexError, ValueError):
        return 0


def tidy(book: Path, do: bool = False, kinds: tuple | None = None, log=print) -> int:
    """A book's waste listed by kind with its size; removed when do. kinds: only these kinds. -> bytes found
    (freed, when do)."""
    return _clear(Path(book).name, [(p, k, w) for p, k, w in waste(book) if kinds is None or k in kinds], do, log)


def tidy_builds(ue_home: Path, do: bool = False, log=print) -> int:
    """The 3D build area's waste listed and, when do, removed. -> bytes."""
    return _clear("3D build area", build_waste(ue_home), do, log)


def _clear(name: str, rows: list, do: bool, log) -> int:
    total, by = 0, {}
    for p, k, w in rows:
        n = size(p)
        total += n
        by.setdefault((k, w), [0, 0])
        by[(k, w)][0] += n
        by[(k, w)][1] += 1
        if do:
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink(missing_ok=True)
    for (k, w), (n, c) in sorted(by.items(), key=lambda x: -x[1][0]):
        log(f"  {n / 2**30:7.1f} GB  {k}: {w} ({c})")
    log(f"{name}: {total / 2**30:.1f} GB of waste " + ("removed" if do else "found (add --do to remove it)")
        if rows else f"{name}: nothing to tidy")
    return total


def archive(book: Path, dest: Path, log=print) -> int:
    """The book without its waste copied to dest/<book> (only what changed since the last copy; a file gone from
    the book stays in the copy). -> rsync's return code."""
    book = Path(book)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    ex = [f"--exclude=/{p.relative_to(book)}" for p, _, _ in waste(book)]
    r = subprocess.run(["rsync", "-a", *ex, f"{book}/", f"{dest / book.name}/"])
    log(f"{book.name}: " + (f"essentials copied to {dest / book.name}" if r.returncode == 0
                            else f"the copy FAILED (rsync {r.returncode})"))
    return r.returncode
