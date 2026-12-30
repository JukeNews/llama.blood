"""Synthetic Windows FP16 bridge regression. No model or Blood executable is needed."""
import ctypes
from ctypes import wintypes
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

BASE = "c30b40a51f154757046eafceb4009628faad1d57"
PIN = "0.0.28"  # Context only; this is an isolated C fixture.
HERE = pathlib.Path(__file__).resolve().parent

def require(value, message):
    if not value:
        raise RuntimeError(message)

def observe_native_windows():
    require(sys.platform == "win32" and struct.calcsize("P") == 8, "Expected Windows x64 Python")
    api = ctypes.WinDLL("kernel32.dll", use_last_error=True)
    api.GetCurrentProcess.restype = wintypes.HANDLE
    query = api.IsWow64Process2
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_ushort), ctypes.POINTER(ctypes.c_ushort)]
    query.restype = wintypes.BOOL
    proc, native = ctypes.c_ushort(), ctypes.c_ushort()
    require(query(api.GetCurrentProcess(), ctypes.byref(proc), ctypes.byref(native)), "Cannot observe process architecture")
    require((proc.value, native.value) == (0, 0x8664), "Not native Windows AMD64")
    require(os.environ.get("VSCMD_ARG_TGT_ARCH", "").lower() in ("x64", "amd64"), "Not x64 MSVC")
    print(json.dumps({"python": sys.version.split()[0], "process_machine": proc.value, "native_machine": native.value, "scope": "scalar FP16 and position-zero KV cache only", "blood_context": PIN}))

def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parent)

def run_check(test, source, work, expected, label):
    receipt = work / (label + "-" + test + ".json")
    proc = subprocess.run([sys.executable, str(HERE / test), str(source), "--expect-clean", "--receipt", str(receipt)], cwd=work)
    require(proc.returncode == expected and receipt.is_file(), "Expected completed numerical comparison")
    row = json.loads(receipt.read_text())
    print("OBSERVED", label, test, "exit", proc.returncode)
    return row

def main():
    observe_native_windows()
    require(subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], cwd=HERE.parent).returncode == 0, "Expected exact base ancestry")
    with tempfile.TemporaryDirectory() as d:
        work = pathlib.Path(d)
        for ref, label, exit_order, bad_count, kv_count in ((BASE, "original", 1, 1024, 48), ("HEAD", "fixed", 0, 0, 0)):
            src = work / (label + ".c")
            src.write_bytes(git("show", ref + ":src/win_bridge.c"))
            half = run_check("check_windows_fp16.py", src, work, exit_order, label)
            kv = run_check("check_windows_kvstore.py", src, work, exit_order, label)
            require(half["platform"] == "win32" and kv["platform"] == "win32", "Expected Windows receipts")
            require(half["pack_cases"] == 240472 and half["pack_exact_nonnan"] == 240273 and half["pack_nan_class_and_sign"] == 199 and half["unpack_cases"] == 65536, "Wrong FP16 fixture coverage")
            require(half["pack_mismatches"] == bad_count and half["unpack_mismatches"] == 0, "Unexpected FP16 comparison")
            require(kv["cache_writes_checked"] == 128 and kv["padding_positions_checked_both_buffers"] == 72 and kv["cache_mismatches"] == kv_count and kv["padding_mismatches"] == 0, "Unexpected KV comparison")
            if label == "fixed":
                require(half["normalized_observed_sha256"] == half["normalized_oracle_sha256"], "Normalized FP16 digest mismatch")
    print("PASS: exact original reproduces defect; fixed source passes native x64 synthetic oracle. No full bridge/build/inference or Blood compiler claim.")

if __name__ == "__main__":
    main()
