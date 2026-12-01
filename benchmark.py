#%%
import argparse
from itertools import product
from pathlib import Path
import torch
import torch.utils.benchmark as benchmark
from fastait.pct import pct
from fastait.tsr import tsr
from fastait.statistics import skewness, kurtosis
from fastait.ppt import ppt
from fastait.ae import mlp_ae, conv_ae
from tqdm import tqdm
from scipy import stats
from natsort import natsorted
import numpy as np
import pandas as pd

def test_benchmark_pct(images, n_components):
    return pct(images, n_components)

def test_benchmark_tsr(images, degree):
    tsr_res = tsr(images, degree=degree)
    return tsr_res.reconstruction(), tsr_res.first_derivative(), tsr_res.second_derivative()

def test_benchmark_skewness(images):
    return skewness(images)

def test_benchmark_kurtosis(images):
    return kurtosis(images)

def test_benchmark_ppt(images):
    return ppt(images)

def test_benchmark_mlp_ae(images):
    return mlp_ae(images)

def test_benchmark_conv_ae(images):
    return conv_ae(images)

def measure_method(method, images, args, label):
    return benchmark.Timer(
        stmt="method(images, *args)",
        globals={"method": method, "images": images, "args": args},
        num_threads=torch.get_num_threads(),
        label=label,
        sub_label=str(tuple(images.shape)),
        description=f"{images.device.type} {str(images.dtype).removeprefix('torch.')}",
    ).adaptive_autorange()

def run_benchmark(H, N, ndtypes, ndevices, methods, *, skipped_rows=None):
    results_all = []
    results_by_method = {m: [] for m in methods}
    autoencoder_input = (min(N), min(H), min(ndtypes, key=lambda dtype: torch.finfo(dtype).bits))
    total_iters = len(ndevices) * len(N) * len(H) * len(ndtypes)
    bar = tqdm(product(ndevices, N, H, ndtypes), total=total_iters)
    for d, n, h, t in bar:
        dtype_name = str(t).replace('torch.', '') 
        images = torch.randn(n, h, h, dtype=t, device=d)

        for label, (method, args) in methods.items():
            if method in (test_benchmark_mlp_ae, test_benchmark_conv_ae) and (n, h, t) != autoencoder_input:
                if skipped_rows is not None:
                    skipped_rows.add((label, str(tuple(images.shape)), dtype_name))
                continue
            method_images = images
            if method is test_benchmark_conv_ae:
                frame_count = n - n % 8
                if frame_count == 0:
                    continue
                method_images = images[:frame_count]
            bar.set_description(f"Testing {label} {tuple(method_images.shape)} {d} ({dtype_name})")

            torch.cuda.empty_cache()
            tmr = measure_method(method, method_images, args, label)

            results_all.append(tmr)
            results_by_method[label].append(tmr)

    for label, res in results_by_method.items():
        if res:
            benchmark.Compare(res).print()

    return results_all

def generate_csv_from_results(results, csv_path="benchmark_results.csv", *, skipped_rows=()):
    """
    Generate a single CSV with all benchmark results (all methods).
    Each row = (method, input_size, dtype), with one set of columns per device.
    Sorted by method, then input_size (natural order).
    """
    grouped = {
        (method, input_size, dtype): {"method": method, "input_size": input_size, "dtype": dtype}
        for method, input_size, dtype in skipped_rows
    }
    devices_seen = set()

    for t in results:
        method = t.label
        sub_label = t.sub_label
        device = t.description.split()[0]   # e.g. "cpu", "cuda"
        dtype = t.description.split()[1]
        devices_seen.add(device)

        times_s = np.array(t.times)
        n = len(times_s)
        mean_s = np.mean(times_s)
        # A confidence interval needs at least two measurements.
        ci = np.nan
        if n > 1:
            std_s = np.std(times_s, ddof=1)
            ci = stats.t.ppf(0.975, df=n-1) * std_s / np.sqrt(n)

        # Convert to ms
        mean_ms = mean_s * 1000
        ci_ms = ci * 1000

        key = (method, sub_label, dtype)
        if key not in grouped:
            grouped[key] = {"method": method, "input_size": sub_label, "dtype": dtype}

        grouped[key][f"{device}_mean_ms"] = round(mean_ms, 3)
        grouped[key][f"{device}_ci95_ms"] = round(ci_ms, 3)

    # Convert to DataFrame
    df = pd.DataFrame(grouped.values())

    # Ensure all device columns exist
    for device in devices_seen:
        for suffix in ["mean_ms", "ci95_ms"]:
            col = f"{device}_{suffix}"
            if col not in df.columns:
                df[col] = np.nan

    # Build ordered column list
    cols = ["method", "input_size", "dtype"]
    for device in sorted(devices_seen):  # keep devices in alphabetic order
        cols.extend([f"{device}_mean_ms", f"{device}_ci95_ms"])
    df = df.reindex(columns=cols)

    # Natural sort by method then input_size
    df = df.iloc[natsorted(df.index, key=lambda i: (df.loc[i, "method"], df.loc[i, "input_size"]))].reset_index(drop=True)

    # Save to CSV
    df.to_csv(csv_path, index=False)
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark thermographic post-processing methods on synthetic inputs.")
    parser.parse_args()

    # Benchmark parameters to vary
    H = [128, 256, 512]         # Image heights (and widths)
    N = [500, 1000, 2000]       # Number of images
    ndtypes = [torch.float32, torch.float64]
    ndevices = ["cpu"]
    if torch.cuda.is_available():
        ndevices.append("cuda")
    methods = {
        "Skewness": (test_benchmark_skewness, ()),
        "Kurtosis": (test_benchmark_kurtosis, ()),
        "PCT": (test_benchmark_pct, (50,)),
        "TSR": (test_benchmark_tsr, (5,)),
        "PPT": (test_benchmark_ppt, ()),
        "MLP AE": (test_benchmark_mlp_ae, ()),
        "Conv AE": (test_benchmark_conv_ae, ()),
    }

    # Fix torch rng
    torch.manual_seed(42)

    skipped_rows = set()
    results_all = run_benchmark(H, N, ndtypes, ndevices, methods, skipped_rows=skipped_rows)

    filename = Path(__file__).resolve().parent / "results" / "benchmark_results.csv"
    filename.parent.mkdir(parents=True, exist_ok=True)
    df_results = generate_csv_from_results(results_all, csv_path=filename, skipped_rows=skipped_rows)
    print(f"Benchmark results saved to {filename}")
