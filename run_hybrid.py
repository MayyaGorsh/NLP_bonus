import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--join-pid", type=int)
    args = parser.parse_args()
    folder = Path("research/hybrid")
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "run.lock").open("a+b")
    if os.name == "nt":
        import msvcrt
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = Path("results/hybrid_status.json")

    def record(stage, **info):
        payload = dict(stage=stage, time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(), **info)
        temp = status.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")
        temp.replace(status)

    try:
        if args.join_pid:
            try:
                encoder = psutil.Process(args.join_pid)
                if not any(Path(s).name == "encode_extra.py" for s in encoder.cmdline()):
                    raise ValueError("Указан другой процесс")
                while encoder.is_running():
                    record("encoding", blocks=len(list(Path("research/xlmr_cache").glob("*.npz"))))
                    try:
                        encoder.wait(timeout=20)
                        break
                    except psutil.TimeoutExpired:
                        pass
            except psutil.NoSuchProcess:
                pass
        for stage, script in [("encoding", "encode_extra.py"), ("training", "train_hybrid.py"),
                              ("checking", "finish_hybrid.py"), ("packing", "pack_hybrid.py")]:
            while True:
                while psutil.virtual_memory().available < 1000 * 2**20:
                    record("waiting_for_memory", next_stage=stage)
                    time.sleep(20)
                record(stage)
                with (folder / "training.log").open("a", encoding="utf8") as log:
                    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                               TOKENIZERS_PARALLELISM="false", PYTHONIOENCODING="utf8")
                    task = subprocess.Popen([sys.executable, "-u", script], stdout=log, stderr=subprocess.STDOUT, env=env)
                    watch = psutil.Process(task.pid)
                    bad = 0
                    while task.poll() is None:
                        try:
                            processes = [watch] + watch.children(recursive=True)
                            ram = sum(p.memory_info().rss for p in processes if p.is_running())
                            bad = bad + 1 if ram > 1450 * 2**20 or psutil.virtual_memory().available < 320 * 2**20 else 0
                            if bad >= 2:
                                for p in reversed(processes):
                                    if p.is_running():
                                        p.terminate()
                                break
                        except psutil.NoSuchProcess:
                            pass
                        time.sleep(2)
                    code = task.wait()
                if bad >= 2:
                    record("waiting_for_memory", next_stage=stage)
                    time.sleep(30)
                    continue
                if code:
                    raise RuntimeError(f"{script} завершился с кодом {code}")
                break
        record("complete", archive="../detector-v2.zip")
    except Exception as error:
        record("error", error=str(error))
        raise
