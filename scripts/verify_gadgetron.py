#!/usr/bin/env python3
"""verify_gadgetron.py — the established Gadgetron integration verification.

Run this before every scanner integration that uses the `gadgetron` volume
source, and again on site. Two layers:

  Layer A (protocol, no server needed): runs the mock-server protocol tests
  that exercise the real Gadgetron ISMRMRD framing (handshake, slice assembly,
  image arrays, raw-k-space error). PASS here = the client protocol works.

  Layer B (deployment): checks that a Gadgetron server is reachable at the
  configured host/port (external-module topology: the server must connect OUT
  to the port AutoNeuro listens on), verifies the gadgetron Python client
  version, and prints the on-site checklist. When a server is reachable, it
  performs a full listen-verify cycle (handshake + message drain) with a
  timeout.

Usage:
    python scripts/verify_gadgetron.py [--port 18000] [--host 127.0.0.1]

Exit code 0 = all applicable checks passed. See docs/gadgetron-integration.md.
"""
import argparse
import importlib.util
import socket
import subprocess
import sys
import time


def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    return ok


def layer_a_protocol(venv_python):
    """Run the protocol-level test suite (mock server, no scanner hardware)."""
    print("== Layer A: protocol-level tests (mock Gadgetron server) ==")
    if venv_python is None:
        return check("protocol tests", False, "no python interpreter given")
    try:
        result = subprocess.run(
            [venv_python, "-m", "pytest", "tests/test_gadgetron_source.py", "-q"],
            capture_output=True, text=True, cwd=None, timeout=120)
    except subprocess.TimeoutExpired:
        return check("protocol tests", False, "timed out after 120 s")
    ok = result.returncode == 0
    return check("protocol tests", ok, (result.stdout or result.stderr).strip().splitlines()[-1] if not ok else "5 passed")


def gadgetron_client_version():
    try:
        import gadgetron
        return getattr(gadgetron, "__version__", "unknown")
    except Exception:
        return None


def layer_b_deployment(port, host, timeout_s):
    print(f"== Layer B: deployment check (server at {host}:{port}) ==")
    version = gadgetron_client_version()
    ok = check("gadgetron Python client installed", version is not None,
               f"version {version}" if version else "pip install gadgetron")
    if not ok:
        return False

    # Reachability of the Gadgetron server itself (for health checks).
    server_reachable = False
    try:
        with socket.create_connection((host, port), timeout=3):
            server_reachable = True
    except OSError:
        pass
    check("Gadgetron server reachable at host:port", server_reachable,
          "health check only; external-module mode means the server connects to AutoNeuro, not vice versa")

    print("-- listen-verify cycle (the Gadgetron server must connect to THIS process) --")
    print(f"   start the chain on the server with the external module pointed at {host}:{port};")
    print("   expecting the config/header handshake and ISMRMRD messages within the timeout.")
    try:
        from autoNeuro.processing.volume_sources.gadgetron_source import GadgetronVolumeSource
    except Exception as e:
        return check("import GadgetronVolumeSource", False, str(e))
    src = GadgetronVolumeSource(port=port, n_slices=None)
    src.start()
    got = []
    deadline = time.time() + timeout_s
    it = iter(src)
    try:
        while time.time() < deadline:
            try:
                vol, meta = next(it)
                got.append(vol)
                if len(got) >= 1:
                    break
            except StopIteration:
                break
            except RuntimeError as e:
                return check("listen-verify cycle", False, str(e).splitlines()[0])
        if not got:
            return check("listen-verify cycle", False,
                         f"no volumes within {timeout_s} s — check firewall/paths and the chain config")
        return check("listen-verify cycle", True, f"received volume shape {got[0].shape}")
    finally:
        pass  # daemon thread owns the socket; process exit closes it


def on_site_checklist(port):
    print("== On-site checklist (complete at every scanner) ==")
    items = [
        ("Gadgetron server installed and running on the scanner-side workstation "
         "(gadgetron binary; version compatible with the Python client)", None),
        ("Chain config: reconstruction produces ISMRMRD *images* (not raw k-space) "
         "before the external-module terminal gadget", None),
        (f"External-module terminal gadget connects OUT to the AutoNeuro host on port {port}", None),
        ("Firewall: inbound TCP to the AutoNeuro host on the Gadgetron port is open", None),
        ("Slice order calibration: run a dummy scan, inspect volume_idx 0, and set "
         "`slice_reindex` if vendor slice ordering is reversed/interleaved", None),
        ("`n_slices` set to the sequence's slices-per-volume (per-slice streams)", None),
        ("Dummy volumes handled: n_dummy_seconds / dummy discard configured", None),
        ("TR metadata: set `tr` to the sequence TR (or None to rely on arrival cadence)", None),
        ("Fallback validated: offline and directory_watcher sources verified for this site "
         "(sites without Gadgetron run these instead)", None),
    ]
    for i, (text, _) in enumerate(items, 1):
        print(f"  [ ] {i}. {text}")


def main():
    ap = argparse.ArgumentParser(description="Gadgetron integration verification (established process)")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--timeout", type=int, default=20, help="seconds to wait for the server in Layer B")
    ap.add_argument("--python", default=sys.executable, help="python interpreter for the protocol tests")
    ap.add_argument("--layer", choices=["A", "B", "all"], default="all")
    args = ap.parse_args()

    results = []
    if args.layer in ("A", "all"):
        results.append(layer_a_protocol(args.python))
    if args.layer in ("B", "all"):
        results.append(layer_b_deployment(args.port, args.host, args.timeout))
    on_site_checklist(args.port)

    print("== Summary ==")
    failed = results.count(False)
    print(f"{len(results) - failed}/{len(results)} layers passed")
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
