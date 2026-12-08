"""Compare read and write performance of the azure-sdk and pyrofile backends.

Uploads a random test blob (once), then times each read and write path on both
backends, verifying that every read matches the uploaded bytes and every write
reads back correctly.

Defaults to a local Azurite instance (start it with
``docker run -p 10000:10000 mcr.microsoft.com/azure-storage/azurite azurite-blob --blobHost 0.0.0.0``).
Point it at a real account with ``--connection-string`` or the
``AZURE_STORAGE_CONNECTION_STRING`` environment variable.

Usage:
    python adlfs/perf_scripts/pyrofile_impl.py --size-mb 64 --repeat 5

Results are also written to an auto-named ``results_*.txt`` file in the
``results`` folder next to this script
(override with ``--output``).
"""

import argparse
import os
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path

from adlfs import AzureBlobFileSystem
from adlfs.tests.constants import CONN_STR as AZURITE_CONN_STR

BACKENDS = ("azure-sdk", "pyrofile")
MB = 1024 * 1024
RESULTS_DIR = Path(__file__).parent / "results"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--connection-string",
        default=os.getenv("AZURE_STORAGE_CONNECTION_STRING", AZURITE_CONN_STR),
    )
    p.add_argument("--container", default="perf-pyrofile")
    p.add_argument("--size-mb", type=int, default=64, help="test blob size")
    p.add_argument(
        "--block-size-mb", type=int, default=50, help="read/write block size"
    )
    p.add_argument("--repeat", type=int, default=5, help="timed runs per case")
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument(
        "--cleanup", action="store_true", help="delete the test blobs afterwards"
    )
    p.add_argument(
        "--output",
        default=None,
        help="results file (default: auto-named file in perf_scripts/results)",
    )
    return p.parse_args()


def default_output_path(args):
    conc = args.max_concurrency or "default"
    name = f"results_size{args.size_mb}mb_conc{conc}_block{args.block_size_mb}mb"
    if os.getenv("PYROFILE_CACHE_BLOCK_SIZE"):
        name += f"_pyrocache{os.environ['PYROFILE_CACHE_BLOCK_SIZE']}"
    return RESULTS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.txt"


def make_fs(args, backend):
    # skip_instance_cache so each backend gets its own filesystem object
    return AzureBlobFileSystem(
        connection_string=args.connection_string,
        read_backend=backend,
        write_backend=backend,
        max_concurrency=args.max_concurrency,
        skip_instance_cache=True,
    )


def ensure_blob(fs, args, path):
    size = args.size_mb * MB
    if not fs.exists(args.container):
        fs.mkdir(args.container)
    if fs.exists(path) and fs.size(path) == size:
        print(f"Reusing existing blob {path} ({args.size_mb} MB)")
        return fs.cat_file(path)
    print(f"Uploading {args.size_mb} MB test blob to {path} ...")
    data = os.urandom(size)
    fs.pipe_file(path, data)
    return data


def write_path(args, fs):
    return f"{args.container}/perf_write_{args.size_mb}mb_{fs.write_backend}.bin"


def build_cases(args, path, data, local_path, verify_fs):
    block_size = args.block_size_mb * MB
    mid = len(data) // 2
    # for blobs smaller than mid + block_size the range read stops at EOF
    range_len = min(block_size, len(data) - mid)

    def cat_file_full(fs):
        return fs.cat_file(path)

    def cat_file_range(fs):
        return fs.cat_file(path, start=mid, end=mid + range_len)

    def read_sequential(fs):
        chunks = []
        with fs.open(path, "rb", block_size=block_size) as f:
            while chunk := f.read(block_size):
                chunks.append(chunk)
        return b"".join(chunks)

    def pipe_file(fs):
        fs.pipe_file(write_path(args, fs), data)

    def put_file(fs):
        fs.put_file(local_path, write_path(args, fs))

    def write_sequential(fs):
        view = memoryview(data)
        with fs.open(write_path(args, fs), "wb", block_size=block_size) as f:
            for i in range(0, len(data), block_size):
                f.write(view[i : i + block_size])

    def returns(expected):
        return lambda result, fs: result == expected

    def wrote_data(result, fs):
        return verify_fs.cat_file(write_path(args, fs)) == data

    # name -> (fn, check(result, fs) -> bool, bytes transferred per run)
    return {
        "cat_file (full)": (cat_file_full, returns(data), len(data)),
        "cat_file (1 block)": (
            cat_file_range,
            returns(data[mid : mid + range_len]),
            range_len,
        ),
        "read (sequential)": (read_sequential, returns(data), len(data)),
        "pipe_file": (pipe_file, wrote_data, len(data)),
        "put_file": (put_file, wrote_data, len(data)),
        "write (sequential)": (write_sequential, wrote_data, len(data)),
    }


def time_backends(filesystems, fn, check, repeat):
    """Warm up and verify each backend, then alternate timed runs between
    backends so network drift during a run affects both equally."""
    times, errors = {}, {}
    for backend, fs in filesystems.items():
        try:
            if not check(fn(fs), fs):
                raise AssertionError("data does not match the test blob")
            times[backend] = []
        except Exception as e:
            errors[backend] = e
    for _ in range(repeat):
        for backend in list(times):
            try:
                t0 = time.perf_counter()
                fn(filesystems[backend])
                times[backend].append(time.perf_counter() - t0)
            except Exception as e:
                errors[backend] = e
                del times[backend]
    return times, errors


def main():
    args = parse_args()
    path = f"{args.container}/perf_{args.size_mb}mb.bin"

    sdk_fs = make_fs(args, "azure-sdk")
    filesystems = {"azure-sdk": sdk_fs, "pyrofile": make_fs(args, "pyrofile")}
    data = ensure_blob(sdk_fs, args, path)

    # local copy of the test data for put_file
    fd, local_path = tempfile.mkstemp(suffix=".bin")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    cases = build_cases(args, path, data, local_path, verify_fs=sdk_fs)

    output = Path(args.output) if args.output else default_output_path(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_cases(args, cases, filesystems, output)
    finally:
        os.remove(local_path)

    print(f"\nResults saved to {output}")

    if args.cleanup:
        for p in [path] + [write_path(args, fs) for fs in filesystems.values()]:
            if sdk_fs.exists(p):
                sdk_fs.rm(p)
                print(f"Deleted {p}")


def run_cases(args, cases, filesystems, output):
    with open(output, "w", encoding="utf-8") as out:

        def log(line=""):
            print(line)
            out.write(line + "\n")
            out.flush()  # keep partial results if the run is interrupted

        pyro_env = {k: v for k, v in os.environ.items() if k.startswith("PYROFILE_")}
        log(f"run started {datetime.now():%Y-%m-%d %H:%M:%S}")
        log(f"pyrofile env: {pyro_env or 'defaults'}")
        log(
            f"blob={args.size_mb} MB  block={args.block_size_mb} MB  "
            f"repeat={args.repeat}  max_concurrency={args.max_concurrency}"
        )
        log()
        header = f"{'case':<28}{'backend':<11}{'median s':>10}{'min s':>9}{'MB/s':>9}{'vs sdk':>9}"
        log(header)
        log("-" * len(header))

        for name, (fn, check, nbytes) in cases.items():
            times, errors = time_backends(filesystems, fn, check, args.repeat)
            sdk_median = None
            for backend in filesystems:
                if backend in errors:
                    e = errors[backend]
                    log(f"{name:<28}{backend:<11}  FAILED: {type(e).__name__}: {e}")
                    continue
                median = statistics.median(times[backend])
                if backend == "azure-sdk":
                    sdk_median = median
                speedup = f"{sdk_median / median:.2f}x" if sdk_median else "-"
                log(
                    f"{name:<28}{backend:<11}{median:>10.3f}{min(times[backend]):>9.3f}"
                    f"{nbytes / MB / median:>9.1f}{speedup:>9}"
                )


if __name__ == "__main__":
    main()
