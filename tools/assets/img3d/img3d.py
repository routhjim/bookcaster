"""Picture to 3D: one drawing in, a textured .glb out, with TRELLIS.2 (MIT) through the trellis.cpp port (MIT).

    python tools/assets/img3d/img3d.py DRAWING.png OUT.glb [--res 1024|1536] [--seed N] [--atlas 4096]
                                       [--build vulkan|rocm] [--device 65|05|igpu] [-- EXTRA trellis-cli ARGS]

Run it through the line (it takes the device's lock itself, as the other tools do):

    python tools/assets/run_asset.py --line-cmd engine shape --id NAME --detach -- \
        python tools/assets/img3d/img3d.py DRAWING.png OUT.glb

The engine station borrows the engine card while the engine has no work (measured 11-11: the image model keeps the
Blender card busy, the iGPU is ~2.6x slower). The device comes from --device, else the line's station
(ASSETS_LINE_STATION); there is no CPU fallback. Writes beside OUT.glb: OUT.ply (the raw point cloud the port also
writes), OUT_base.png (the base-colour atlas), OUT_cutout.png (the background cut-out it worked from), OUT.log (the
port's verbose log, each line stamped with seconds since start) and OUT.json (device, build, settings, seconds per
stage, mesh size). The port gives base colour only (no normal or roughness maps); derive those downstream.

Environment:
    ASSETS_TRELLIS_HOME    the port's install (bin-vulkan/, bin-rocm/)     [$ASSETS_UE_HOME/tools/trellis]
    ASSETS_TRELLIS_MODELS  the GGUF weights                                [~/models/trellis2-gguf]
    ASSETS_TRELLIS_OMP     folder holding libomp.so (ROCm build only)      [unset: the ROCm build will not start]
    ASSETS_HIP_INDEX       helper mapping a device to its HIP index        [~/bin/hip-index]
    ASSETS_IMG3D_TORCH_PY  Python with torch + trimesh for inner_wall.py   [~/tts-ab/.venv-hy3d/bin/python]

After the port, inner_wall.py deletes the mesh's hidden inner wall on the same device (--keep-inner skips it); the
raw mesh is not kept.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

HOME_T = Path(os.path.expanduser(os.environ.get("ASSETS_TRELLIS_HOME", str(C.UE_HOME / "tools" / "trellis"))))
MODELS = Path(os.path.expanduser(os.environ.get("ASSETS_TRELLIS_MODELS", "~/models/trellis2-gguf")))
OMP = os.environ.get("ASSETS_TRELLIS_OMP")
HIP_INDEX = Path(os.path.expanduser(os.environ.get("ASSETS_HIP_INDEX", "~/bin/hip-index")))
# a Python with torch and trimesh for the inner-wall clean-up (inner_wall.py) on the same device
TORCH_PY = os.path.expanduser(os.environ.get("ASSETS_IMG3D_TORCH_PY", "~/tts-ab/.venv-hy3d/bin/python"))
STAGES = {"1": "preprocess", "2": "condition", "3": "structure", "4": "shape_flow", "5": "shape_decode",
          "6": "texture", "7": "write_mesh"}


def log(msg):
    print(f"[img3d] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def take_lock(dev, poll=2.0):
    path = f"/tmp/gpu-{dev}.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    t, said = time.time(), False
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if not said:
                log(f"{path} is held: polling")
                said = True
            time.sleep(poll)
    if said:
        log(f"got {path} after {time.time() - t:.0f} s")
    return fd


SERVE_BUILD = os.environ.get("ASSETS_TRELLIS_SERVE_BUILD", "rocm2")   # a build whose trellis-cli has --serve


def serve_build():
    """The build to serve from, or None when this machine has none (each shape then runs as its own process)."""
    b = HOME_T / f"bin-{SERVE_BUILD}"
    return SERVE_BUILD if (b / "trellis-cli").exists() else None


def device_env(dev, build):
    """Environment that shows the port exactly one device: dev (a card's PCI bus or "igpu")."""
    bus = C.IGPU_BUS if dev == "igpu" else dev
    # (every ROCm shape, a prop's as much as a figure's, runs the build made on this machine when there is one:
    # the same generator with its host-side steps threaded, about a third quicker a shape, 11-28;
    # ASSETS_TRELLIS_PLAIN=1 keeps the packaged build)
    if build == "rocm" and serve_build() and dev != "igpu" and not os.environ.get("ASSETS_TRELLIS_PLAIN"):
        build = SERVE_BUILD
    bindir = HOME_T / f"bin-{build}"
    env = dict(os.environ)
    if build == "vulkan":
        env.update(LD_LIBRARY_PATH=str(bindir), DRI_PRIME=f"pci-0000_{bus}_00_0!",
                   MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE="1")
        env.pop("MESA_VK_DEVICE_SELECT", None)
    else:
        # (the packaged ROCm build needs a libomp.so given to it; one built here links the system's own)
        if build == "rocm" and not OMP:
            raise SystemExit("the ROCm build needs libomp.so: set ASSETS_TRELLIS_OMP to its folder")
        idx = subprocess.run([str(HIP_INDEX), dev], capture_output=True, text=True, check=True).stdout.strip()
        env.update(LD_LIBRARY_PATH=f"{bindir}:{OMP}" if OMP else str(bindir), HIP_VISIBLE_DEVICES=idx)
        if dev == "igpu":
            env["HSA_CU_MASK"] = f"{idx}:0-38"              # one CU left for the desktop
    return env, bindir


def inner_wall(out, dev, logp, stage_t):
    """The generator's surface is a hollow double wall: delete the inner wall, once, for every model."""
    raw = out.with_name(out.stem + "_raw.glb")
    out.replace(raw)
    env2 = dict(os.environ)
    env2["HIP_VISIBLE_DEVICES"] = subprocess.run([str(HIP_INDEX), dev], capture_output=True, text=True,
                                                 check=True).stdout.strip()
    t1 = time.time()
    r2 = subprocess.run([TORCH_PY, "-I", str(Path(__file__).with_name("inner_wall.py")), str(raw), str(out)],
                        env=env2, capture_output=True, text=True)
    with open(logp, "a") as f:
        f.write(r2.stdout + r2.stderr)
    if r2.returncode != 0 or not out.exists():
        raw.replace(out)
        log(f"inner-wall step failed (rc {r2.returncode}); kept the raw mesh")
    else:
        raw.unlink()
        ln = [x for x in r2.stdout.splitlines() if x.startswith("INNER_WALL")]
        stage_t["inner_wall"] = round(time.time() - t1, 1)
        log(ln[-1] if ln else "inner wall removed")


def serve(feed, build, dev):
    """One generator kept running for many shapes, its weights loaded once (trellis-cli --serve): job rows
    {"id", "image", "out", "res", "seed", "atlas"} are read from FEED (a pipe) until it ends; each shape writes
    the same files as a run of its own (OUT.glb, OUT.log, OUT.json, the cutout and base pictures) and is
    answered with one JSON row {"id", "rc", "seconds"} on stdout. The device's lock is held throughout.
    (Every shape used to start the generator anew: 22 s of loading weights each time, and one checkpoint
    loaded three times within a run, 11-28.)"""
    if dev is None:
        st = os.environ.get("ASSETS_LINE_STATION", "")
        dev = st[4:] if st.startswith("card") else (st or None)
    if dev not in ("igpu",) and not (dev and re.fullmatch(r"[0-9a-f]{2}", dev)):
        raise SystemExit("no device: pass --device 65|05|igpu or run through the line (never the CPU)")
    env, bindir = device_env(dev, build)
    fd = take_lock(dev)
    child = subprocess.Popen([str(bindir / "trellis-cli"), "--serve", "--models", str(MODELS), "-v", "--gpu", "0"],
                             env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
    log(f"device {dev} build {build}: serving shapes from {feed}")
    try:
        with open(feed) as jobs:
            for row in jobs:
                if not row.strip():
                    continue
                j = json.loads(row)
                image, out = Path(j["image"]).resolve(), Path(j["out"]).resolve()
                out.parent.mkdir(parents=True, exist_ok=True)
                res, seed, atlas = int(j.get("res", 1024)), int(j.get("seed", 42)), int(j.get("atlas", 4096))
                args = [str(image), str(out), "--res", str(res), "--atlas", str(atlas), "--seed", str(seed),
                        "--webp", "off", "--dump-bg"] + [str(x) for x in j.get("extra") or []]
                t0 = time.time()
                marks, stage_t, cur, rc = [], {}, None, None
                logp = out.with_suffix(".log")
                child.stdin.write("\t".join(args) + "\n")
                child.stdin.flush()
                with open(logp, "w") as f:
                    for ln in child.stdout:
                        t = time.time() - t0
                        f.write(f"{t:8.1f} {ln}")
                        f.flush()
                        m = re.match(r"\[(\d)/\d\]", ln)
                        if m:
                            if cur:
                                stage_t[cur] = round(t - marks[-1], 1)
                            cur = STAGES.get(m.group(1), m.group(1))
                            marks.append(t)
                            log(f"{t:6.0f}s {ln.strip()[:120]}")
                        m = re.match(r"\[trellis\] job done rc=(-?\d+)", ln)
                        if m:
                            rc = int(m.group(1))
                            break
                if rc is None:                                  # (the generator ended under the job)
                    rc = child.wait() or 1
                if cur and marks:
                    stage_t[cur] = round(time.time() - t0 - marks[-1], 1)
                if rc == 0 and out.exists() and not j.get("keep_inner"):
                    inner_wall(out, dev, logp, stage_t)
                t_all = time.time() - t0
                rep = {"image": str(image), "glb": str(out), "device": dev, "build": build, "res": res, "seed": seed,
                       "atlas": atlas, "extra": j.get("extra") or [], "rc": rc, "seconds": round(t_all, 1),
                       "stage_s": stage_t, "served": True, "log": str(logp), "time": time.ctime()}
                txt = logp.read_text()
                m = re.search(r"decimated postproc:.*F=(\d+)", txt) or re.search(r"decimate_qem_vk.*F \d+->(\d+)", txt)
                rep["faces"] = int(m.group(1)) if m else None
                out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
                log(f"rc {rc} in {t_all:.0f}s; stages {stage_t}")
                print(json.dumps({"id": j.get("id"), "rc": rc if out.exists() else (rc or 1),
                                  "seconds": round(t_all, 1)}), flush=True)
                if child.poll() is not None:
                    break
    finally:
        try:
            child.stdin.close()
        except OSError:
            pass
        try:
            child.wait(timeout=120)
        except subprocess.TimeoutExpired:
            child.kill()
        os.close(fd)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--serve":                # img3d.py --serve FEED [--build B] [--device D]
        build = argv[argv.index("--build") + 1] if "--build" in argv else (serve_build() or "rocm")
        return serve(argv[1], build, argv[argv.index("--device") + 1] if "--device" in argv else None)
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--res", type=int, default=1024, choices=(512, 1024, 1536))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--atlas", type=int, default=4096)
    ap.add_argument("--build", default="vulkan", choices=("vulkan", "rocm", SERVE_BUILD))
    ap.add_argument("--device", default=None, help="65, 05 or igpu (default: the line's station)")
    ap.add_argument("--keep-inner", action="store_true", help="skip the inner-wall clean-up")
    a = ap.parse_args(argv)
    dev = a.device
    if dev is None:
        st = os.environ.get("ASSETS_LINE_STATION", "")
        dev = st[4:] if st.startswith("card") else (st or None)
    if dev not in ("igpu",) and not (dev and re.fullmatch(r"[0-9a-f]{2}", dev)):
        raise SystemExit("no device: pass --device 65|05|igpu or run through the line (never the CPU)")
    image, out = Path(a.image).resolve(), Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    env, bindir = device_env(dev, a.build)
    cmd = [str(bindir / "trellis-cli"), str(image), str(out), "--models", str(MODELS), "--res", str(a.res),
           "--atlas", str(a.atlas), "--seed", str(a.seed), "--webp", "off", "--dump-bg", "-v", "--gpu", "0"] + extra
    fd = take_lock(dev)
    t0 = time.time()
    marks, stage_t, cur = [], {}, None
    logp = out.with_suffix(".log")
    log(f"device {dev} build {a.build} res {a.res}: {' '.join(cmd[1:])}")
    with open(logp, "w") as f:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        devname = None
        for ln in p.stdout:
            t = time.time() - t0
            f.write(f"{t:8.1f} {ln}")
            f.flush()
            m = re.match(r"\[(\d)/\d\]", ln)
            if m:
                if cur:
                    stage_t[cur] = round(t - marks[-1], 1)
                cur = STAGES.get(m.group(1), m.group(1))
                marks.append(t)
                log(f"{t:6.0f}s {ln.strip()[:120]}")
            if devname is None and "using " in ln and "MB)" in ln:
                devname = ln.strip()
            if ln.startswith("ggml_vulkan: 0 =") or "ROCm" in ln and "Device 0" in ln:
                log(ln.strip()[:160])
        rc = p.wait()
    t_all = time.time() - t0
    if cur and marks:
        stage_t[cur] = round(t_all - marks[-1], 1)
    if rc == 0 and out.exists() and not a.keep_inner:
        # the generator's surface is a hollow double wall: delete the inner wall here, once, for every model
        raw = out.with_name(out.stem + "_raw.glb")
        out.replace(raw)
        env2 = dict(os.environ)
        env2["HIP_VISIBLE_DEVICES"] = subprocess.run([str(HIP_INDEX), dev], capture_output=True, text=True,
                                                     check=True).stdout.strip()
        t1 = time.time()
        r2 = subprocess.run([TORCH_PY, "-I", str(Path(__file__).with_name("inner_wall.py")), str(raw), str(out)],
                            env=env2, capture_output=True, text=True)
        with open(logp, "a") as f:
            f.write(r2.stdout + r2.stderr)
        if r2.returncode != 0 or not out.exists():
            raw.replace(out)
            log(f"inner-wall step failed (rc {r2.returncode}); kept the raw mesh")
        else:
            raw.unlink()
            ln = [x for x in r2.stdout.splitlines() if x.startswith("INNER_WALL")]
            stage_t["inner_wall"] = round(time.time() - t1, 1)
            log(ln[-1] if ln else "inner wall removed")
    os.close(fd)
    t_all = time.time() - t0
    rep = {"image": str(image), "glb": str(out), "device": dev, "build": a.build, "res": a.res, "seed": a.seed,
           "atlas": a.atlas, "extra": extra, "rc": rc, "seconds": round(t_all, 1), "stage_s": stage_t,
           "backend": devname, "log": str(logp), "time": time.ctime()}
    txt = logp.read_text()
    m = re.search(r"decimated postproc:.*F=(\d+)", txt) or re.search(r"decimate_qem_vk.*F \d+->(\d+)", txt)
    rep["faces"] = int(m.group(1)) if m else None
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    log(f"rc {rc} in {t_all:.0f}s; stages {stage_t}")
    if rc != 0 or not out.exists():
        raise SystemExit(rc or 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
