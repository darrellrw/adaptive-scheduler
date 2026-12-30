import os
import json
import math
import logging
import threading
from collections import Counter
from datetime import datetime

import requests

logger = logging.getLogger("worker_registry")

def normalize_file_path(file_path):
    if file_path is None:
        return None

    return os.path.normpath(str(file_path)).replace("\\", "/")

def normalize_input_codec(codec):
    if codec is None:
        return None

    value = str(codec).strip().lower()

    if not value or value == "unknown":
        return None

    aliases = {
        "libx264": "h264",
        "avc": "h264",
        "x264": "h264",
        "libx265": "hevc",
        "h265": "hevc",
        "x265": "hevc",
        "libsvtav1": "av1",
        "svtav1": "av1",
    }
    return aliases.get(value, value)

def extract_input_codec(benchmark):
    setting = benchmark.get("setting", {})
    codec = normalize_input_codec(setting.get("input_codec"))

    if codec is not None:
        return codec

    video_info = benchmark.get("video_info", {})

    if isinstance(video_info, dict):
        inner = video_info.get("video_info", video_info)

        if isinstance(inner, dict):
            return normalize_input_codec(inner.get("codec"))

    return None

def merge_summaries(summaries):
    entries = [
        (
            int(s["total_runs"]),
            float(s["average_encoding_fps"]),
            float(s["stddev_encoding_fps"]),
        )
        for s in summaries
        if int(s["total_runs"]) > 0
    ]

    total_runs = sum(n for n, _, _ in entries)

    if total_runs == 0:
        raise ValueError("No benchmark runs to merge.")

    mean = sum(n * m for n, m, _ in entries) / total_runs

    if total_runs > 1:
        m2 = sum((n - 1) * (sd ** 2) + n * ((m - mean) ** 2) for n, m, sd in entries)
        stddev = math.sqrt(m2 / (total_runs - 1))
    else:
        stddev = 0.0

    return {
        "average_encoding_fps": mean,
        "stddev_encoding_fps": stddev,
        "total_runs": total_runs,
        "total_files": len(entries),
    }

class WorkerProfile:
    def __init__(self, id, address, port):
        self.id = id
        self.address = address
        self.port = port
        self.benchmark = {}

    def add_benchmark(self, benchmark):
        setting = benchmark["setting"]
        input_codec = extract_input_codec(benchmark)

        if input_codec is not None:
            setting["input_codec"] = input_codec

        key = (
            normalize_file_path(setting.get("file_path")),
            setting["codec"],
            str(setting["preset"]),
            str(setting["crf"]),
        )
        self.benchmark[key] = benchmark

    def get_matching_benchmarks(self, codec, preset, crf, file_path = None, input_codec = None):
        setting = (codec, str(preset), str(crf))
        file_path = normalize_file_path(file_path)
        target_input = normalize_input_codec(input_codec)

        return {
            key: benchmark
            for key, benchmark in self.benchmark.items()
            if key[1:] == setting
            and (file_path is None or key[0] == file_path)
            and (target_input is None or extract_input_codec(benchmark) == target_input)
        }

    def get_benchmark(self, codec, preset, crf, file_path = None, input_codec = None):
        preset = str(preset)
        target_input = normalize_input_codec(input_codec)
        matches = self.get_matching_benchmarks(codec, preset, crf, file_path, input_codec = target_input)

        if not matches:
            parts = []
            if target_input is not None:
                parts.append(f"input_codec: {target_input}")
            parts.append(f"codec: {codec}, preset: {preset}, crf: {crf}")
            if file_path is not None:
                parts.append(f"file_path: {file_path}")
            raise ValueError(f"No benchmark found for {', '.join(parts)}")

        return {
            "setting": {
                "input_codec": target_input,
                "codec": codec,
                "preset": preset,
                "crf": crf,
                "file_paths": sorted(key[0] for key in matches if key[0] is not None),
            },
            "benchmark_summary": merge_summaries([b["benchmark_summary"] for b in matches.values()]),
        }

    def has_benchmark(self, codec, preset, crf, file_path = None, input_codec = None):
        return bool(self.get_matching_benchmarks(codec, preset, crf, file_path, input_codec = input_codec))

    def get_fps(self, codec, preset, crf, file_path = None, input_codec = None):
        return self.get_benchmark(codec, preset, crf, file_path, input_codec = input_codec)["benchmark_summary"]["average_encoding_fps"]

    def get_fps_stddev(self, codec, preset, crf, file_path = None, input_codec = None):
        return self.get_benchmark(codec, preset, crf, file_path, input_codec = input_codec)["benchmark_summary"]["stddev_encoding_fps"]

    def get_sample_count(self, codec, preset, crf, file_path = None, input_codec = None):
        return self.get_benchmark(codec, preset, crf, file_path, input_codec = input_codec)["benchmark_summary"]["total_runs"]

    def get_coefficient_of_variation(self, codec, preset, crf, file_path = None, input_codec = None):
        summary = self.get_benchmark(codec, preset, crf, file_path, input_codec = input_codec)["benchmark_summary"]
        avg_fps = summary["average_encoding_fps"]
        return summary["stddev_encoding_fps"] / avg_fps if avg_fps != 0 else float("inf")

    def get_estimated_time(self, codec, preset, crf, total_frames, file_path = None, input_codec = None):
        summary = self.get_benchmark(codec, preset, crf, file_path, input_codec = input_codec)["benchmark_summary"]
        planning_fps = summary["average_encoding_fps"] - summary["stddev_encoding_fps"]

        if planning_fps <= 0:
            return float("inf")

        return total_frames / planning_fps

    def list_benchmarks(self):
        return [
            {
                "file_path": file_path,
                "input_codec": extract_input_codec(benchmark),
                "codec": codec,
                "preset": preset,
                "crf": crf,
                "average_encoding_fps": benchmark["benchmark_summary"]["average_encoding_fps"],
                "stddev_encoding_fps": benchmark["benchmark_summary"]["stddev_encoding_fps"],
                "total_runs": benchmark["benchmark_summary"]["total_runs"],
            }
            for (file_path, codec, preset, crf), benchmark in sorted(self.benchmark.items(), key = lambda item: tuple(str(x) for x in item[0]))
        ]

    def list_merged_benchmarks(self):
        groups = sorted(
            {(extract_input_codec(benchmark), key[1], key[2], key[3]) for key, benchmark in self.benchmark.items()},
            key = lambda item: tuple("" if x is None else str(x) for x in item),
        )
        result = []

        for input_codec, codec, preset, crf in groups:
            if input_codec is None:
                matches = {
                    key: benchmark
                    for key, benchmark in self.benchmark.items()
                    if key[1:] == (codec, preset, crf) and extract_input_codec(benchmark) is None
                }
                summary = merge_summaries([b["benchmark_summary"] for b in matches.values()])
                file_paths = sorted(key[0] for key in matches if key[0] is not None)
            else:
                benchmark = self.get_benchmark(codec, preset, crf, input_codec = input_codec)
                summary = benchmark["benchmark_summary"]
                file_paths = benchmark["setting"]["file_paths"]

            result.append({
                "input_codec": input_codec,
                "codec": codec,
                "preset": preset,
                "crf": crf,
                "file_paths": file_paths,
                "total_files": summary["total_files"],
                "average_encoding_fps": summary["average_encoding_fps"],
                "stddev_encoding_fps": summary["stddev_encoding_fps"],
                "total_runs": summary["total_runs"],
            })

        return result

class WorkerConflictError(ValueError):
    def __init__(self, duplicates, existing):
        self.duplicates = duplicates
        self.existing = existing
        parts = []

        if duplicates:
            parts.append(f"duplicate IDs in request: {duplicates}")

        if existing:
            parts.append(f"IDs already registered: {existing}")

        super().__init__("; ".join(parts))

class WorkerRegistry:
    def __init__(self, storage_path = None):
        self.workers = {}
        self.saved_workers = {}
        self.saved_benchmarks = {}
        self.storage_path = storage_path
        self.lock = threading.RLock()

        if self.storage_path:
            self.load()

    def _attach_saved_benchmarks(self, worker):
        for benchmark in self.saved_benchmarks.get(worker.id, {}).values():
            worker.add_benchmark(benchmark)

    def _sync_worker_cache(self, worker):
        self.saved_workers[worker.id] = {
            "address": worker.address,
            "port": int(worker.port),
        }
        self.saved_benchmarks[worker.id] = dict(worker.benchmark)

    def save(self):
        if not self.storage_path:
            return

        with self.lock:
            worker_ids = sorted(set(self.saved_workers) | set(self.saved_benchmarks) | set(self.workers))
            payload = {
                "version": 1,
                "updated_at": datetime.now().isoformat(timespec = "seconds"),
                "workers": {},
            }

            for worker_id in worker_ids:
                if worker_id in self.workers:
                    worker = self.workers[worker_id]
                    meta = {"address": worker.address, "port": int(worker.port)}
                    benchmarks = list(worker.benchmark.values())
                else:
                    meta = self.saved_workers.get(worker_id, {})
                    benchmarks = list(self.saved_benchmarks.get(worker_id, {}).values())

                payload["workers"][worker_id] = {
                    "address": meta.get("address"),
                    "port": meta.get("port"),
                    "benchmarks": benchmarks,
                }

            target_path = os.path.abspath(self.storage_path)
            parent = os.path.dirname(target_path)

            if parent:
                os.makedirs(parent, exist_ok = True)

            temp_path = f"{target_path}.{os.getpid()}.{threading.get_ident()}.tmp"

            try:
                with open(temp_path, "w", encoding = "utf-8") as f:
                    json.dump(payload, f, indent = 2, default = str)

                os.replace(temp_path, target_path)
            except OSError as e:
                logger.error("Gagal menyimpan benchmark ke %s: %s", target_path, e)
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

    def load(self):
        if not self.storage_path or not os.path.isfile(self.storage_path):
            return 0

        try:
            with open(self.storage_path, "r", encoding = "utf-8") as f:
                payload = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning("Gagal membaca file benchmark %s: %s", self.storage_path, e)
            return 0

        workers_data = payload.get("workers", {})
        loaded_count = 0

        with self.lock:
            for worker_id, entry in workers_data.items():
                if entry.get("address") is not None and entry.get("port") is not None:
                    self.saved_workers[worker_id] = {
                        "address": entry["address"],
                        "port": int(entry["port"]),
                    }

                temp_profile = WorkerProfile(worker_id, entry.get("address", ""), entry.get("port", 0))

                for benchmark in entry.get("benchmarks", []):
                    try:
                        temp_profile.add_benchmark(benchmark)
                        loaded_count += 1
                    except (KeyError, TypeError, ValueError):
                        continue

                self.saved_benchmarks[worker_id] = dict(temp_profile.benchmark)

                if worker_id in self.workers:
                    self._attach_saved_benchmarks(self.workers[worker_id])

        logger.info("Loaded %d saved benchmark(s) for %d worker(s) from %s", loaded_count, len(workers_data), self.storage_path)
        return loaded_count

    def add_worker(self, id, address, port):
        with self.lock:
            if id in self.workers:
                raise ValueError(f"Worker with ID {id} already exists.")

            worker = WorkerProfile(id, address, port)
            self._attach_saved_benchmarks(worker)
            self.workers[id] = worker
            self._sync_worker_cache(worker)
            self.save()
            return worker

    def add_workers(self, items):
        ids = [item["id"] for item in items]
        duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)

        with self.lock:
            existing = sorted({i for i in ids if i in self.workers})

            if duplicates or existing:
                raise WorkerConflictError(duplicates, existing)

            added = []

            for item in items:
                worker = WorkerProfile(item["id"], item["address"], item["port"])
                self._attach_saved_benchmarks(worker)
                self.workers[worker.id] = worker
                self._sync_worker_cache(worker)
                added.append(worker)

            self.save()
            return added

    def update_worker(self, id, address, port):
        with self.lock:
            if id not in self.workers:
                raise ValueError(f"Worker with ID {id} does not exist.")

            worker = self.workers[id]
            worker.address = address
            worker.port = int(port)
            self._sync_worker_cache(worker)
            self.save()
            return worker

    def restore_workers(self, worker_ids = None):
        with self.lock:
            candidates = sorted(self.saved_workers) if worker_ids is None else list(worker_ids)
            restored = []
            already_registered = []
            missing = []

            for worker_id in candidates:
                if worker_id in self.workers:
                    already_registered.append(worker_id)
                    continue

                meta = self.saved_workers.get(worker_id)

                if not meta or not meta.get("address") or not meta.get("port"):
                    missing.append(worker_id)
                    continue

                worker = WorkerProfile(worker_id, meta["address"], meta["port"])
                self._attach_saved_benchmarks(worker)
                self.workers[worker_id] = worker
                restored.append(worker)

            return restored, already_registered, missing

    def clear_benchmarks(self, worker_id = None, codec = None, preset = None, crf = None, input_codec = None):
        preset_str = str(preset) if preset is not None else None
        crf_str = str(crf) if crf is not None else None
        target_input = normalize_input_codec(input_codec)

        if input_codec is not None and target_input is None:
            raise ValueError(f"Invalid input_codec: {input_codec!r}")

        def matches(key, benchmark):
            _, k_codec, k_preset, k_crf = key
            if target_input is not None and extract_input_codec(benchmark) != target_input:
                return False
            if codec is not None and k_codec != codec:
                return False
            if preset_str is not None and k_preset != preset_str:
                return False
            if crf_str is not None and k_crf != crf_str:
                return False
            return True

        removed = 0

        with self.lock:
            targets = [worker_id] if worker_id is not None else sorted(set(self.workers) | set(self.saved_benchmarks))

            for wid in targets:
                if wid in self.workers:
                    keys = [k for k, b in self.workers[wid].benchmark.items() if matches(k, b)]
                    for k in keys:
                        del self.workers[wid].benchmark[k]
                    removed += len(keys)
                    self.saved_benchmarks[wid] = dict(self.workers[wid].benchmark)
                elif wid in self.saved_benchmarks:
                    keys = [k for k, b in self.saved_benchmarks[wid].items() if matches(k, b)]
                    for k in keys:
                        del self.saved_benchmarks[wid][k]
                    removed += len(keys)

            self.save()

        return removed

    def list_saved_benchmarks(self, worker_id = None):
        with self.lock:
            targets = [worker_id] if worker_id is not None else sorted(set(self.saved_workers) | set(self.saved_benchmarks) | set(self.workers))
            result = {}

            for wid in targets:
                if wid in self.workers:
                    profile = self.workers[wid]
                    registered = True
                else:
                    meta = self.saved_workers.get(wid, {})
                    profile = WorkerProfile(wid, meta.get("address"), meta.get("port"))
                    for benchmark in self.saved_benchmarks.get(wid, {}).values():
                        profile.add_benchmark(benchmark)
                    registered = False

                result[wid] = {
                    "registered": registered,
                    "address": profile.address,
                    "port": profile.port,
                    "benchmarks": profile.list_benchmarks(),
                    "merged_benchmarks": profile.list_merged_benchmarks(),
                }

            return result

    def remove_worker(self, id):
        with self.lock:
            if id not in self.workers:
                raise ValueError(f"Worker with ID {id} does not exist.")

            worker = self.workers.pop(id)
            self._sync_worker_cache(worker)
            self.save()
            return worker

    def get_worker(self, id):
        with self.lock:
            if id not in self.workers:
                raise ValueError(f"Worker with ID {id} does not exist.")

            return self.workers[id]

    def list_workers(self):
        with self.lock:
            return list(self.workers.values())

    def benchmark_worker(self, id, video_path, codec = "libx264", preset = "fast", crf = 24, repeat = 3, delay = 1, timeout = None, print_info = False):
        if repeat < 3:
            raise ValueError("repeat must be at least 3 for benchmarking.")

        preset = str(preset)
        worker = self.get_worker(id)
        url = f"http://{worker.address}:{worker.port}/benchmark"
        response = requests.post(url, json = {
            "video_path": video_path,
            "codec": codec,
            "preset": preset,
            "crf": crf,
            "repeat": repeat,
            "delay": delay
        }, timeout = timeout)

        response.raise_for_status()
        benchmark_result = response.json()

        benchmark_result["setting"]["file_path"] = normalize_file_path(video_path)
        benchmark_result["setting"]["preset"] = preset
        input_codec = extract_input_codec(benchmark_result)
        if input_codec is not None:
            benchmark_result["setting"]["input_codec"] = input_codec

        with self.lock:
            worker.add_benchmark(benchmark_result)
            self._sync_worker_cache(worker)
            self.save()

        if print_info:
            print(f"\nBenchmarking completed for worker {id} with file: {video_path}, input_codec: {input_codec}, codec: {codec}, preset: {preset}, crf: {crf}")
            print(f"Average encoding FPS: {benchmark_result['benchmark_summary']['average_encoding_fps']} fps")
            print(f"Encoding FPS stddev: {benchmark_result['benchmark_summary']['stddev_encoding_fps']} fps")

            merged = worker.get_benchmark(codec, preset, crf, input_codec = input_codec)["benchmark_summary"]
            print(f"Merged over {merged['total_files']} file(s): {merged['average_encoding_fps']} ± {merged['stddev_encoding_fps']} fps ({merged['total_runs']} runs)")

        return benchmark_result

    def benchmark_worker_dummy(self, id, codec = "libx264", preset = "fast", crf = 24, avg_fps = 30.0, stddev_fps = 2.0, total_runs = 3, file_path = None, input_codec = None, print_info = False):
        preset = str(preset)
        worker = self.get_worker(id)
        dummy_benchmark = {
            "setting": {
                "input_codec": normalize_input_codec(input_codec),
                "codec": codec,
                "preset": preset,
                "crf": crf,
                "file_path": file_path,
            },
            "benchmark_summary": {
                "average_encoding_fps": avg_fps,
                "stddev_encoding_fps": stddev_fps,
                "total_runs": total_runs,
            }
        }

        if print_info:
            print(f"\nDummy Benchmarking completed for file: {file_path}, codec: {codec}, preset: {preset}, crf: {crf}")
            print(f"Average encoding FPS: {avg_fps} fps")
            print(f"Encoding FPS stddev: {stddev_fps} fps")

        with self.lock:
            worker.add_benchmark(dummy_benchmark)
            self._sync_worker_cache(worker)
            self.save()

        return dummy_benchmark