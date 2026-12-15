"""Recompute the published results locally with Python 3.10+. Optional image checks use Git and Pillow."""

import argparse
import csv
import io
import subprocess
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
CASES = ("t2i_c1", "edit_c1", "t2i_c8", "edit_c8")


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def percentile(values, quantile):
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lo = math.floor(index)
    hi = math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def aggregate(rows):
    count = sum(row["completed"] for row in rows)
    seconds = sum(row["duration"] for row in rows)
    latencies = [1000 * value for row in rows for value in row["request_latencies_s"]]
    assert len(latencies) == count
    return {
        "requests": count,
        "seconds": seconds,
        "images_per_second": count / seconds,
        "mean_ms": mean(latencies),
        "median_ms": percentile(latencies, 0.5),
        "p95_ms": percentile(latencies, 0.95),
        "peak_gib": max(row["measured_peak_gib"] for row in rows),
    }


def check_case(folder, case):
    result = read(folder / case / "result.json")
    window = read(folder / case / "window.json")
    with (ROOT / folder / case / "samples.csv").open(encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == window["samples"] > 0
    assert all(window["start"] <= float(s["unix_time"]) <= window["end"] for s in samples)
    assert abs(window["end"] - window["start"] - result["duration"]) < 1e-5
    peak = max(float(s["used_mib"]) for s in samples) / 1024
    assert peak == window["peak_gib"]
    result["measured_peak_gib"] = peak
    n = 20 if case.endswith("_c1") else 160
    assert result["completed"] == result["total_images"] == result["num_prompts"] == n
    assert result["failed"] == 0 and result["average_pixels_per_image"] == 1024**2
    assert result["max_concurrency"] == n // 20
    assert result["endpoint_type"].endswith("edits" if case.startswith("edit") else "generations")
    metrics = aggregate([result])
    assert abs(metrics["images_per_second"] - result["request_throughput"]) < 1e-6
    assert abs(metrics["mean_ms"] - result["mean_e2el_ms"]) < 0.01
    assert abs(metrics["p95_ms"] - result["p95_e2el_ms"]) < 0.01
    return result


def inspect_data(media_repo=None):
    config = read("experiment.json")
    inputs = read("inputs/requests.json")
    assert len(inputs) == 64
    groups = {}
    records = {}
    index = read("inputs/public-images.json")
    samples = {item["seed"]: item for item in index["samples"]}
    assert set(samples) == set(range(42, 58))

    def public_file(path):
        spec = index["commit"] + ":" + index["directory"] + "/" + path
        return subprocess.check_output(["git", "show", spec], cwd=media_repo)

    if media_repo:
        from PIL import Image

        assert digest(public_file(index["reference"])) == index["reference_sha256"]
        for seed, item in samples.items():
            request = json.loads(public_file(item["request"]))
            assert request["seed"] == seed
            del request["prompt"]
            assert request == inputs[f"serial-{seed - 42}"]["request"]
            raw = public_file(item["file"])
            assert digest(raw) == item["png_sha256"]
            with Image.open(io.BytesIO(raw)) as im:
                assert im.format == "PNG" and im.size == (1024, 1024) and im.mode == "RGBA"
                assert digest(im.tobytes()) == item["rgba_sha256"]
    rows_by_name = {}
    for run in config["runs"]:
        phase = run["experiment"]
        folder = Path("runs") / phase / run["run"]
        assert read(folder / "run.json") == run
        key = phase + "/" + run["run"]
        data = {case: check_case(folder, case) for case in CASES}
        overall = aggregate(data.values())
        assert overall["requests"] == run["completed"] == 360
        assert abs(overall["images_per_second"] - run["images_per_second"]) < 1e-9
        assert overall["peak_gib"] == run["peak_gib"]
        records[key] = {"all": overall, **{case: aggregate([data[case]]) for case in CASES}}
        group = groups.setdefault(phase + "/" + run["variant"], {case: [] for case in CASES})
        for case in CASES:
            group[case].append(data[case])
        quality = read(folder / "quality.json")
        assert len(quality) == 64 and {q["name"] for q in quality} == set(inputs)
        matches = {}
        for row in quality:
            req = inputs[row["name"]]
            assert req["kind"] == row["kind"] and req["request"]["seed"] == row["seed"]
            item = samples[row["seed"]]
            assert req["request"] == inputs[f"serial-{row['seed'] - 42}"]["request"]
            assert req["reference"] == (index["reference"] if row["kind"] == "edit" else None)
            assert req["public_request"] == item["request"] and row["file"] == item["file"]
            hashes = (row["png_sha256"], row["rgba_sha256"])
            assert (item["png_sha256"], item["rgba_sha256"]) == hashes
            matches[row["name"]] = hashes
        rows_by_name[key] = matches
    reference = rows_by_name["A/base-1"]
    comparisons = {}
    for key, result in rows_by_name.items():
        comparisons[key] = {
            "png_matches": sum(result[k][0] == reference[k][0] for k in inputs),
            "pixel_matches": sum(result[k][1] == reference[k][1] for k in inputs),
            "matches_serial": sum(result[k] == result["serial-" + str(inputs[k]["request"]["seed"] - 42)]
                                  for k in inputs if not k.startswith("serial-")),
        }
    totals = {}
    for key, data in groups.items():
        totals[key] = {"all": aggregate([row for case in CASES for row in data[case]]),
                       **{case: aggregate(data[case]) for case in CASES}}
    paired = {}
    for r in (1, 2):
        base = rows_by_name[f"C/base-{r}"]
        head = rows_by_name[f"C/head-{r}"]
        paired[f"round_{r}"] = {
            "paired": len(inputs),
            "png_matches": sum(base[k][0] == head[k][0] for k in inputs),
            "pixel_matches": sum(base[k][1] == head[k][1] for k in inputs),
        }
    return {"runs": records, "pooled": totals, "quality_vs_first_base": comparisons, "direct_pairs": paired}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split("  ", 1)
        assert digest((ROOT / filename).read_bytes()) == expected, filename
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-repo", type=Path, help="Git checkout containing the earlier public images")
    args = parser.parse_args()
    data = inspect_data(args.media_repo)
    expected = read("summary.json")
    assert data["quality_vs_first_base"] == expected["quality_vs_first_base"]
    assert data["direct_pairs"] == expected["direct_pairs"]
    for group in ("runs", "pooled"):
        for key, rows in data[group].items():
            for case, row in rows.items():
                for metric, value in row.items():
                    assert math.isclose(value, expected[group][key][case][metric], abs_tol=1e-7)
    for key, values in data["pooled"].items():
        print(key, values["all"])
    if args.media_repo:
        print("Verified the public reference, request fields, 16 PNGs and their decoded RGBA pixels")
    print("Direct base and head hash matches", data["direct_pairs"])
    print("PNG and RGBA hash matches against A/base-1")
    for key, values in data["quality_vs_first_base"].items():
        print(key, values)
