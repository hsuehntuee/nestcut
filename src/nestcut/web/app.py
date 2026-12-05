"""Local web front end: upload DXF files (or pick a demo), watch the search, replay it,
download the result.

    nestcut-web                  # then open http://127.0.0.1:8765

Everything runs on this machine. Jobs are kept in the folder named by NESTCUT_JOBS_DIR
(default: nestcut-jobs in the system temp folder).
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import traceback
import webbrowser
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

from .. import demo
from ..cli import build_parser, nest_files

STATIC = Path(__file__).resolve().parent / "static"
JOBS_DIR = Path(os.environ.get("NESTCUT_JOBS_DIR") or Path(tempfile.gettempdir()) / "nestcut-jobs")
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
jobs: dict[str, dict] = {}
lock = threading.Lock()
EFFORT = {"quick": (8, 3.0), "normal": (16, 10.0), "thorough": (32, 30.0)}   # tries, seconds of refinement per run


# --------------------------------------------------------------------------- event streams
class RunStream:
    """Incrementally parsed <rec>.jsonl of one run."""

    def __init__(self, path):
        self.path, self.offset, self.events = path, 0, []
        self.adds = self.rms = 0
        self.cost = self.first_cost = None
        self.stage = "building"

    def update(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size <= self.offset:
            return
        with open(self.path, "rb") as fh:
            fh.seek(self.offset)
            chunk = fh.read(size - self.offset)
        nl = chunk.rfind(b"\n")
        if nl < 0:
            return
        self.offset += nl + 1
        for line in chunk[:nl].split(b"\n"):
            if not line.strip():
                continue
            ev = json.loads(line)
            self.events.append(ev)
            op = ev["op"]
            if op == "add":
                self.adds += 1
            elif op == "rm":
                self.rms += 1
            elif op == "clear":
                self.adds = self.rms = 0
            elif op == "cost":
                self.cost = ev["c"]
                if self.first_cost is None:
                    self.first_cost = ev["c"]
                self.stage = "refining" if ev.get("stage") == "refine" else "built"
            elif op == "final":
                self.cost, self.stage = ev["c"], "done"

    def summary(self, name):
        return {"name": name, "events": len(self.events), "placed": self.adds - self.rms, "moves": self.rms,
                "cost": self.cost, "first_cost": self.first_cost, "stage": self.stage}


def scan_runs(job):
    rec = Path(job["dir"]) / "rec"
    if not rec.is_dir():
        return
    for fn in sorted(rec.glob("*.jsonl")):
        name = fn.stem
        if name not in job["runs"]:
            job["runs"][name] = RunStream(str(fn))
        job["runs"][name].update()


# --------------------------------------------------------------------------- job runner
def run_job(job_id):
    job = jobs[job_id]
    log = job["log"]
    try:
        p = job["params"]
        argv = list(job["files"]) + ["-o", str(Path(job["dir"]) / "result"), "--record", str(Path(job["dir"]) / "rec"),
                                      "--height", str(p["height"]), "--tries", str(p["tries"]), "--time", str(p["time"]),
                                      "--min-gap", str(p["min_gap"]), "--share-value", str(p["share_value"]),
                                      "--margin", str(p["margin"]), "--copies", str(p["copies"]), "--rot", p["rot"],
                                      "--min-part", str(p["min_part"])]
        if p.get("width"):
            argv += ["--width", str(p["width"])]
        if p.get("flip"):
            argv.append("--flip")
        args = build_parser().parse_args(argv)
        job["state"] = "running"
        job["report"] = nest_files(job["files"], args, log=log.append)
        job["state"] = "done"
    except SystemExit as e:
        job["state"], job["error"] = "error", str(e)
        log.append(f"error: {e}")
    except Exception:
        job["state"], job["error"] = "error", traceback.format_exc()
        log.append(job["error"])


# --------------------------------------------------------------------------- routes
@app.get("/")
def index():
    return send_file(STATIC / "index.html", max_age=0)


@app.get("/api/examples")
def list_examples():
    return jsonify([{"name": n, "height": h} for n, (_, h) in demo.DEMOS.items()])


@app.post("/api/jobs")
def create_job():
    job_id = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    d = JOBS_DIR / job_id
    (d / "in").mkdir(parents=True, exist_ok=True)
    files = []
    example = request.form.get("example")
    if example:
        if example not in demo.DEMOS:
            return jsonify({"error": f"unknown example {example}"}), 400
        files.append(str(demo.write_demo(example, d / "in" / f"{example}.dxf")))
    for f in request.files.getlist("files"):
        if f.filename and f.filename.lower().endswith(".dxf"):
            path = d / "in" / os.path.basename(f.filename)
            f.save(path)
            files.append(str(path))
    if not files:
        return jsonify({"error": "no .dxf files"}), 400
    g = request.form.get

    def num(k, default, cast=float):
        v = g(k, "")
        return cast(v) if v not in ("", None) else default

    tries, seconds = EFFORT.get(g("effort", "normal"), EFFORT["normal"])
    params = {"height": num("height", 600.0), "width": num("width", None), "margin": num("margin", 0.0),
              "min_gap": num("min_gap", 0.3), "share_value": num("share_value", 6.0), "tries": num("tries", tries, int),
              "time": num("time", seconds), "copies": num("copies", 1, int), "min_part": num("min_part", 0.0),
              "rot": g("rot", "auto"), "flip": g("flip") == "on"}
    job = {"id": job_id, "dir": str(d), "files": files, "params": params, "state": "queued", "log": [], "runs": {},
           "report": None, "error": None, "started": time.time()}
    with lock:
        jobs[job_id] = job
    threading.Thread(target=run_job, args=(job_id,), daemon=True).start()
    return jsonify({"id": job_id})


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "no such job"}), 404
    scan_runs(job)
    rep = job["report"]
    end = rep and job["started"] + rep["seconds"]
    out = {"id": job_id, "state": job["state"], "log": job["log"], "params": job["params"], "error": job["error"],
           "seconds": round((end or time.time()) - job["started"], 1),
           "runs": [r.summary(n) for n, r in job["runs"].items()]}
    if rep:
        out["result"] = {
            "replay": rep["replay"], "parts": rep["parts"], "unplaced": rep["unplaced"], "seconds": rep["seconds"],
            "sheet_mm": rep["sheet_mm"], "sheets": [
                {"n": k + 1, "parts": s["parts"], "used": s["used_length_mm"], "fill": s["fill_ratio"],
                 "cut_before": s["cut_mm_separate"], "cut_after": s["cut_mm_nested"], "saved_pct": s["cut_saved_pct"],
                 "shared": s["shared_mm"], "ok": s["verify"]["ok"], "near_miss": s["verify"]["near_miss_mm"],
                 "dxf": os.path.basename(s["dxf"]), "png": os.path.basename(s["dxf"])[:-4] + ".png"}
                for k, s in enumerate(rep["sheets"])]}
    return jsonify(out)


@app.get("/api/jobs/<job_id>/events/<name>")
def job_events(job_id, name):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "no such job"}), 404
    scan_runs(job)
    run = job["runs"].get(name)
    if run is None:
        return jsonify({"events": [], "total": 0})
    start = int(request.args.get("from", 0))
    return jsonify({"events": run.events[start:], "total": len(run.events), "stage": run.stage})


@app.get("/api/jobs/<job_id>/file/<path:name>")
def job_file(job_id, name):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "no such job"}), 404
    return send_from_directory(job["dir"], name, as_attachment=name.endswith((".dxf", ".json")))


def main():
    port = int(os.environ.get("NESTCUT_PORT", "8765"))
    url = f"http://127.0.0.1:{port}"
    print(f"nestcut web UI on {url}  (jobs in {JOBS_DIR})")
    if os.environ.get("NESTCUT_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
