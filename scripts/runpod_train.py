"""Unattended GPU training on RunPod: create pod -> upload -> train -> download -> terminate.

    python scripts/runpod_train.py --probe                 # create, ssh, nvidia-smi, terminate
    python scripts/runpod_train.py --steps 30000 --out artifacts/models/gpu1
    python scripts/runpod_train.py --script scripts/train_cleavage.py \
        --upload artifacts/fragments_small --script-args "--epochs 30 --hidden 256" \
        --out artifacts/models/cleavage_gpu1 --gpus "NVIDIA RTX A5000"

Safety: the pod is terminated in a ``finally`` block and on SIGTERM/SIGINT, and the whole run
(including upload) is capped by --max-hours. Nothing persists on RunPod afterwards: the pod has
no volume, so the uploaded training inputs die with it.

Needs RUNPOD_API_KEY in .env and an SSH key pair (--key; created if missing).
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import runpod
from dotenv import load_dotenv

GPUS = [
    "NVIDIA GeForce RTX 4090",
    "NVIDIA GeForce RTX 3090",
    "NVIDIA RTX A5000",
    "NVIDIA A40",
    "NVIDIA RTX A6000",
]
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
UPLOAD = [  # relative to the repo root; competition-derived -> never on a persistent volume
    "artifacts/library/peaks.npz",
    "artifacts/library/meta.parquet",
    "artifacts/library/structures.parquet",
    "artifacts/library/config.json",
    "artifacts/db/fp_morgan2_2048.npy",
    "artifacts/train/index.npz",
    "artifacts/train/info.json",
    "artifacts/train/struct_meta.parquet",
    "artifacts/train/struct_meta_pool.parquet",
    "artifacts/train_alladd/index.npz",  # --all-adducts index (build_train_data.py)
    "artifacts/train_alladd/info.json",
    "artifacts/train_alladd/struct_meta_pool.parquet",
    "artifacts/library_sim/peaks.npz",  # simulated COCONUT spectra (simulate_library.py)
    "artifacts/library_sim/meta.parquet",
    "artifacts/library_sim/structures.parquet",
    "artifacts/library_sim/config.json",
    "artifacts/train_sim/index.npz",
    "artifacts/train_sim/info.json",
    "artifacts/train_sim/struct_meta_pool.parquet",
]
REMOTE = "/workspace/casmi"
POLL_FAILURES = 10  # consecutive failed 60 s polls tolerated (network blips) before aborting
SALVAGE_SECONDS = 900  # keep retrying the final download this long before terminating


class NoDirectSSH(RuntimeError):
    """The pod runs but its host exposes no public TCP port; use another pod."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Pod:
    def __init__(self, key: Path, max_hours: float):
        self.key, self.deadline = key, time.time() + max_hours * 3600
        self.id, self.ip, self.port = None, None, None

    # ---- lifecycle
    def create(
        self,
        gpus: list[str],
        cloud: str,
        image: str,
        disk_gb: int,
        volume_id: str = "",
        data_center: str = "",
        min_vcpu: int = 8,
        min_mem_gb: int = 30,
        cpu: str = "",
    ) -> None:
        """``volume_id``: RunPod network volume mounted at /workspace (persistent; needs the
        volume's data center and the secure cloud)."""
        pub = (self.key.with_suffix(".pub")).read_text().strip()
        # pod guard (9 Dec): parallel runs are fine, duplicates of the same run are not
        name = f"casmi-train-{self.tag}" if getattr(self, "tag", "") else "casmi-train"
        dup = [p["id"] for p in runpod.get_pods() if p.get("name") == name]
        if dup:
            raise RuntimeError(f"pod {name} already exists ({', '.join(dup)}); refusing to create a duplicate")
        extra = {}
        if volume_id:
            extra = {"network_volume_id": volume_id, "volume_mount_path": "/workspace"}
        if data_center:
            extra["data_center_id"] = data_center
        # cpu: a CPU instance id (e.g. cpu5c-32-64): one attempt, no GPU (user, 2026-11-24:
        # CPU-only work such as building the depth-2 molstore on the network volume)
        # cpu may list several instance ids (comma-separated), tried in order like the GPU list
        for g in cpu.split(",") if cpu else gpus:
            try:
                pod = runpod.create_pod(
                    name=name,
                    image_name=image,
                    gpu_type_id=None if cpu else g,
                    **({"instance_id": g, "gpu_count": 0} if cpu else {}),
                    cloud_type=cloud,
                    ports="22/tcp",
                    container_disk_in_gb=disk_gb,
                    # the CPU path (REST v2) rejects these filters; the instance id fixes the size
                    **({} if cpu else {"min_vcpu_count": min_vcpu, "min_memory_in_gb": min_mem_gb}),
                    env={"PUBLIC_KEY": pub, "JUPYTER_DISABLE_AUTH": "false"},
                    **extra,
                )
            except Exception as e:  # out of stock etc.
                log(f"{g}: {str(e)[:200]}")
                continue
            self.id = pod["id"]
            cost = pod.get("cost", pod.get("costPerHr", "?"))
            log(f"created pod {self.id} on {g} ({cost} $/h)")
            return
        raise RuntimeError("no GPU available from the list")

    def terminate(self) -> None:
        if not self.id:
            return
        for _ in range(30):  # 5 min: outlast a network blip, the pod costs money meanwhile
            try:
                runpod.terminate_pod(self.id)
                log(f"terminated pod {self.id}")
                self.id = None
                return
            except Exception as e:
                log(f"terminate failed, retrying: {str(e)[:200]}")
                time.sleep(10)
        log(f"!!! could not terminate pod {self.id}; stop it in the RunPod console")

    def check_deadline(self) -> None:
        if time.time() > self.deadline:
            raise TimeoutError("max-hours reached")

    def wait_ssh(self, timeout_s: int = 900, no_port_s: int = 150) -> None:
        """Raises NoDirectSSH when the pod is running but its host exposes no public TCP port
        (some community hosts): the caller then tries another pod instead of waiting 15 min."""
        t0, up_since = time.time(), None
        while time.time() - t0 < timeout_s:
            self.check_deadline()
            pod = runpod.get_pod(self.id) or {}
            direct = (pod.get("ssh") or {}).get("direct") or {}
            if direct.get("host") and direct.get("port"):
                self.ip, self.port = direct["host"], int(direct["port"])
                if self.ssh("echo ok", check=False).returncode == 0:
                    log(f"ssh ready at {self.ip}:{self.port}")
                    return
            elif pod.get("runtime"):  # container is up, yet no public 22/tcp mapping
                up_since = up_since or time.time()
                if time.time() - up_since > no_port_s:
                    raise NoDirectSSH(f"pod {self.id} running without a public ssh port")
            time.sleep(15)
        raise TimeoutError("pod never became reachable over ssh")

    # ---- remote ops
    def _ssh_opts(self) -> list[str]:
        return [
            "-i",
            str(self.key),
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "ServerAliveInterval=30",
        ]

    def ssh(self, cmd: str, check: bool = True, capture: bool = True, timeout: int = 600):
        return subprocess.run(
            ["ssh", *self._ssh_opts(), "-p", str(self.port), f"root@{self.ip}", cmd],
            check=check,
            capture_output=capture,
            text=True,
            timeout=timeout,
        )

    has_rsync = True

    def _tar(self, src: list[str], dst: str, up: bool) -> None:
        """rsync stand-in when the pod has no rsync (apt hangs on some hosts): tar over ssh.
        Uploads keep the relative paths (like --relative); downloads copy a directory's
        contents (``src/``) or one file."""
        ssh = ["ssh", *self._ssh_opts(), "-p", str(self.port), f"root@{self.ip}"]
        tmo = int(max(60, self.deadline - time.time()))
        if up:
            tar = subprocess.Popen(["tar", "cf", "-", *src], stdout=subprocess.PIPE)
            r = subprocess.run(
                [
                    *ssh,
                    f"mkdir -p {dst} && tar xf - --no-same-owner --no-same-permissions -C {dst}",
                ],
                stdin=tar.stdout,
                timeout=tmo,
            )
            tar.wait()
            if r.returncode or tar.returncode:
                raise RuntimeError(f"tar upload failed ({r.returncode}, {tar.returncode})")
            return
        s0 = src[0]
        if s0.endswith("/"):
            Path(dst).mkdir(parents=True, exist_ok=True)
            remote = subprocess.Popen([*ssh, f"tar cf - -C {s0} ."], stdout=subprocess.PIPE)
            r = subprocess.run(["tar", "xf", "-", "-C", dst], stdin=remote.stdout, timeout=tmo)
            remote.wait()
            if r.returncode or remote.returncode:
                raise RuntimeError(f"tar download failed ({r.returncode}, {remote.returncode})")
        else:
            with open(dst, "wb") as f:
                subprocess.run([*ssh, f"cat {s0}"], stdout=f, timeout=tmo, check=True)

    def rsync(self, src: list[str], dst: str, up: bool = True, extra: list[str] = ()) -> None:
        self.check_deadline()
        if not self.has_rsync:
            return self._tar(src, dst, up)
        sh = "ssh " + " ".join(self._ssh_opts()) + f" -p {self.port}"
        host = f"root@{self.ip}:"
        # no owner/group: network volumes refuse chown and rsync would exit 23 after transferring
        args = [
            "rsync",
            "-rltz",
            "--no-owner",
            "--no-group",
            "--no-perms",
            "--partial",
            "--info=progress2",
            "-e",
            sh,
            *extra,
        ]
        # --timeout: abort after 180 s without I/O (a stalled upload once hung 3 h 20 min on a
        # paid pod, 2026-11-19); --partial lets the retry resume
        args.insert(1, "--timeout=180")
        args += [*src, host + dst] if up else [host + src[0], dst]
        n_try = 6  # network drops recover; a retry resumes from --partial, never from zero
        for attempt in range(1, n_try + 1):
            self.check_deadline()
            if attempt > 1:
                time.sleep(min(120, 15 * attempt))
            try:
                r = subprocess.run(args, timeout=int(max(60, self.deadline - time.time())))
            except subprocess.TimeoutExpired:
                r = subprocess.CompletedProcess(args, 255)
            if r.returncode == 23:  # partial transfer: attribute (chown/chmod) errors
                log("rsync: files transferred, some attributes not set (code 23)")
                return
            if r.returncode == 0:
                return
            log(f"rsync failed (code {r.returncode}), attempt {attempt}/{n_try}")
            if r.returncode == 11 and up:  # receiver write error: the 60 GB volume is full
                log(
                    "code 11 on upload usually means the shared volume is full: "
                    "python scripts/volume_ls.py lists it"
                )
        raise subprocess.CalledProcessError(r.returncode, args)


def main() -> None:
    load_dotenv(".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="create, ssh, nvidia-smi, terminate")
    ap.add_argument("--gpus", default=",".join(GPUS))
    ap.add_argument("--cpu", default="", help="CPU instance id instead of a GPU (cpu5c-32-64)")
    ap.add_argument("--cloud", default="COMMUNITY", choices=["COMMUNITY", "SECURE", "ALL"])
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--disk-gb", type=int, default=40)
    ap.add_argument("--min-vcpu", type=int, default=8, help="pod CPU minimum (stock filter)")
    ap.add_argument("--min-mem-gb", type=int, default=30, help="pod RAM minimum (stock filter)")
    ap.add_argument("--max-hours", type=float, default=3.0, help="hard cap for the whole run")
    ap.add_argument("--train-minutes", type=float, default=0, help="passed as --max-minutes")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out", default="artifacts/models/gpu1")
    ap.add_argument(
        "--train-args",
        default="",
        help='extra train_contrastive.py flags, e.g. "--n-hard 64 --lr 2e-4 --peak-dropout 0.1"',
    )
    ap.add_argument("--key", default=os.environ.get("CASMI_RUNPOD_KEY", "artifacts/runpod_key"))
    ap.add_argument(
        "--script",
        default="scripts/train_contrastive.py",
        help="training script; anything but train_contrastive.py is run as "
        "`python SCRIPT --out OUT SCRIPT_ARGS` with --upload inputs instead of the default set",
    )
    ap.add_argument("--extra-upload", nargs="*", default=[], help="files added to the upload list")
    ap.add_argument("--script-args", default="", help="flags for --script (non-contrastive)")
    ap.add_argument(
        "--keep", action="store_true", help="do NOT terminate the pod at the end (reuse it later)"
    )
    ap.add_argument(
        "--reuse-pod", default="", help="existing casmi-train pod id: skip creation and data upload"
    )
    ap.add_argument("--terminate-pod", default="", help="terminate this casmi-train pod and exit")
    ap.add_argument(
        "--volume-id",
        default=os.environ.get("CASMI_RUNPOD_VOLUME", ""),
        help="network volume id mounted at /workspace (persistent uploads; rsync then only syncs)",
    )
    ap.add_argument(
        "--data-center",
        default=os.environ.get("CASMI_RUNPOD_DC", ""),
        help="data center id (required with a volume; env CASMI_RUNPOD_DC)",
    )
    ap.add_argument(
        "--upload",
        nargs="*",
        default=None,
        help="files/dirs to upload instead of the contrastive training inputs",
    )
    args = ap.parse_args()

    load_dotenv(".env")
    runpod.api_key = os.environ["RUNPOD_API_KEY"]
    key = Path(args.key)
    if not key.exists():
        key.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key), "-C", "casmi-runpod"],
            check=True,
        )
    pod = Pod(key, args.max_hours)
    pod.tag = Path(args.out).parent.name if Path(args.out).suffix else Path(args.out).name

    def on_signal(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    if args.terminate_pod:
        info = runpod.get_pod(args.terminate_pod)
        if not info or not str(info.get("name", "")).startswith("casmi-train"):
            raise SystemExit(f"pod {args.terminate_pod} is not a casmi-train pod")
        pod.id = args.terminate_pod
        pod.terminate()
        return

    t0 = time.time()
    started = False  # salvage only makes sense once the remote job exists
    try:
        if args.reuse_pod:
            info = runpod.get_pod(args.reuse_pod)
            if not info or not str(info.get("name", "")).startswith("casmi-train"):
                raise RuntimeError(f"pod {args.reuse_pod} is not a casmi-train pod")
            pod.id = args.reuse_pod
            log(f"reusing pod {pod.id}")
            pod.wait_ssh()
        else:
            for attempt in range(3):  # some community hosts expose no public port: try another
                pod.create(
                    args.gpus.split(","),
                    args.cloud,
                    args.image,
                    args.disk_gb,
                    args.volume_id,
                    args.data_center,
                    args.min_vcpu,
                    args.min_mem_gb,
                    args.cpu,
                )
                try:
                    pod.wait_ssh()
                    break
                except NoDirectSSH as e:
                    log(f"{e}; terminating and trying another pod ({attempt + 1}/3)")
                    pod.terminate()
            else:
                raise RuntimeError("no pod with a public ssh port after 3 attempts")
        r = pod.ssh(
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; "
            "free -g | head -2; df -h /workspace | tail -1"
        )
        log("remote: " + " | ".join(r.stdout.split("\n")))
        if args.probe:
            return
        for attempt in range(2):  # the image ships without rsync; apt mirrors sometimes hang
            r = pod.ssh(
                "command -v rsync >/dev/null || (timeout 240 apt-get update -qq && "
                "timeout 240 apt-get install -y -qq rsync) >/dev/null 2>&1; command -v rsync",
                check=False,
            )
            if r.returncode == 0:
                break
            log(f"rsync install attempt {attempt + 1} failed")
        else:
            log("no rsync on the pod: transferring with tar over ssh")
            pod.has_rsync = False

        # code: tracked + untracked, minus data/artifacts/secrets
        files = subprocess.check_output(
            ["git", "ls-files", "-co", "--exclude-standard"], text=True
        ).split()
        files = [f for f in files if not f.startswith(("data/", "artifacts/", "kaggle/", "meta/"))]
        pod.ssh(f"mkdir -p {REMOTE}/artifacts/{{library,db,train}}")
        pod.rsync(files, f"{REMOTE}/", extra=["--relative"])
        log("code uploaded")
        uploads = args.upload if args.upload is not None else ([] if args.reuse_pod else UPLOAD)
        uploads = [u for u in [*uploads, *args.extra_upload] if Path(u).exists()]  # optional sets
        if uploads:
            pod.rsync(uploads, f"{REMOTE}/", extra=["--relative"])
            log(f"data uploaded ({time.time() - t0:.0f}s so far)")

        r = pod.ssh(
            f"cd {REMOTE} && pip install -q -e . python-dotenv 2>&1 | tail -3 && "
            "python -c 'import rdkit, torch; "
            "print(rdkit.__version__, torch.__version__, torch.cuda.is_available())'"
        )
        log("remote env: " + r.stdout.strip().replace("\n", " | "))

        train_minutes = args.train_minutes or max(10, (pod.deadline - time.time()) / 60 - 20)
        if args.script.endswith("train_contrastive.py"):
            train_cmd = (
                f"python scripts/train_contrastive.py "
                f"--steps {args.steps} --workers {args.workers} --batch {args.batch} "
                f"--eval-every {args.eval_every} --max-minutes {train_minutes:.0f} "
                f"--out {args.out} {args.train_args}"
            )
        else:
            train_cmd = f"python {args.script} --out {args.out} {args.script_args}"
        # per-pod log/pid names: REMOTE lives on the shared network volume, and two pods using
        # plain train.log/train.pid made one runner see the other's pid, declare its own job
        # STOPPED and terminate a pod mid-training (2026-11-16, cleavage v4)
        logname = f"train_{pod.id}.log"
        # pid file on the pod's local disk: a network-volume read error made `cat` fail and the
        # poll report STOPPED, so the runner terminated healthy jobs (8 Dec: v2 training and the
        # v3 table build, both at 15:07 UTC)
        pidname = f"/root/train_{pod.id}.pid"
        # trainers that take --out as a checkpoint file (model.pt) write next to it
        out_dir = str(Path(args.out).parent) if Path(args.out).suffix else args.out
        cmd = (
            # (cmd &) in a subshell: nothing keeps the ssh session's fds open, so ssh returns
            f"cd {REMOTE} && (setsid nohup {train_cmd} "
            f"> {logname} 2>&1 < /dev/null & echo $! > {pidname}) "
            "&& echo started"
        )
        pod.ssh(cmd)
        started = True
        log(f"training started (cap {train_minutes:.0f} min)")

        Path(out_dir).mkdir(parents=True, exist_ok=True)
        seen, failures, stops = 0, 0, 0
        while True:
            time.sleep(60)
            pod.check_deadline()
            try:
                r = pod.ssh(
                    f"cd {REMOTE} && grep -v Warning {logname}; "
                    # never `pgrep -f`: it matches the ssh shell that runs this very check
                    # always exit 0: a finished job must not look like a failed poll
                    f"kill -0 $(cat {pidname}) 2>/dev/null && echo RUNNING || echo STOPPED",
                    timeout=90,  # a dead pod costs 90 s per poll, not 10 min (TL3, 9 Dec)
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                # transient network trouble (ours or theirs) must not kill a finished run
                failures += 1
                log(f"poll failed ({failures}/{POLL_FAILURES}): {str(e)[:120]}")
                if failures >= POLL_FAILURES:
                    raise
                continue
            failures = 0
            lines = r.stdout.rstrip("\n").split("\n")
            running = lines and lines[-1] == "RUNNING"
            if any(ln.startswith("done in ") for ln in lines):
                running = False
            body = lines[:-1] if running else lines
            new = body[seen:]
            for ln in new:
                log("  " + ln[:300])
            seen = len(body)
            if not running and not any(ln.startswith("done in ") for ln in lines):
                stops += 1
                if stops < 2:  # confirm a stop on the next poll (transient read errors)
                    log("  job looks stopped; confirming on the next poll")
                    seen = len(lines[:-1]) if lines and lines[-1] in ("RUNNING", "STOPPED") else seen
                    continue
            else:
                stops = 0
            if not running:
                break
            if any(ln.lstrip().startswith(('{"step"', "epoch ", "eval step")) for ln in new):
                # pull every checkpoint as it appears: a lost pod then costs one eval interval
                try:
                    pod.rsync([f"{REMOTE}/{out_dir}/"], out_dir + "/", up=False)
                except Exception as e:
                    log(f"checkpoint pull failed: {str(e)[:120]}")
        pod.rsync([f"{REMOTE}/{out_dir}/"], out_dir + "/", up=False)
        pod.rsync([f"{REMOTE}/{logname}"], out_dir + "/train.log", up=False)
        log(f"downloaded to {args.out} ({time.time() - t0:.0f}s total)")
    except BaseException as e:
        log(f"aborting: {type(e).__name__}: {str(e)[:300]}")
        if isinstance(e, subprocess.CalledProcessError) and e.stderr:
            log("stderr: " + str(e.stderr)[-600:].replace("\n", " | "))
        if pod.ip and not args.probe and started:
            # salvage whatever checkpoint exists; keep trying through a network outage
            pod.deadline = time.time() + SALVAGE_SECONDS
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            while True:
                try:
                    stop = f"cd {REMOTE} && kill $(cat {pidname}) 2>/dev/null; sleep 2"
                    pod.ssh(stop, check=False)
                    pod.rsync([f"{REMOTE}/{out_dir}/"], out_dir + "/", up=False)
                    pod.rsync([f"{REMOTE}/{logname}"], out_dir + "/train.log", up=False)
                    log("salvaged partial output")
                    break
                except Exception as e2:
                    log(f"salvage attempt failed: {str(e2)[:160]}")
                    if time.time() > pod.deadline:
                        log("salvage gave up")
                        break
                    time.sleep(30)
        if not isinstance(e, Exception):
            raise
        sys.exit(1)
    finally:
        if args.keep and pod.id:
            log(
                f"!!! pod {pod.id} KEPT RUNNING (--keep): reuse with --reuse-pod {pod.id}, "
                f"terminate with --terminate-pod {pod.id}"
            )
        else:
            pod.terminate()


if __name__ == "__main__":
    main()
