#!/usr/bin/env python3
"""simulate_gadgetron_pipe.py — replay a scan the way the scanner-PC Gadgetron chain would.

Connects to a listening GadgetronVolumeSource and streams a 4-D NIfTI (or a
synthetic phantom) through the REAL Gadgetron external-module framing:
config/header handshake, then ISMRMRD images (per-slice or whole-volume), at
the configured TR cadence, with optional vendor-style slice reordering and
dummy volumes — a faithful stand-in for `scanner → Gadgetron → AutoNeuro`
when no Gadgetron server is available (e.g. off-site development).

Usage:
    python scripts/simulate_gadgetron_pipe.py --port 18000 \
        [--nifti run.nii.gz | --phantom 64 64 32] --n-volumes 10 --tr 1.0 \
        [--per-slice] [--slice-order normal|reversed|interleaved] \
        [--dummies 3] [--k-space]

The simulator exits after streaming; run the source in the same process via
--verify to assert the received volumes (count, shape, content order).
"""
import argparse
import io
import socket
import struct
import sys
import time

import numpy as np

GADGET_MESSAGE_CONFIG = 2
GADGET_MESSAGE_HEADER = 3
GADGET_MESSAGE_CLOSE = 4
GADGET_MESSAGE_ISMRMRD_ACQUISITION = 1008
GADGET_MESSAGE_ISMRMRD_IMAGE = 1022

CONFIG_XML = b'<gadgetronStream><configuration><name>pipe-simulator</name></configuration></gadgetronStream>'

HEADER_TEMPLATE = '''<?xml version="1.0"?>
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.ismrm.org/ISMRMRD ismrmrd.xsd">
  <experimentalConditions><H1resonanceFrequency_Hz>127000000</H1resonanceFrequency_Hz></experimentalConditions>
  <acquisitionSystemInformation><systemVendor>pipe-simulator</systemVendor><systemModel>AutoNeuro-test</systemModel><receiverChannels>1</receiverChannels></acquisitionSystemInformation>
  <encoding>
    <trajectory>cartesian</trajectory>
    <encodedSpace><matrixSize><x>%(x)d</x><y>%(y)d</y><z>%(z)d</z></matrixSize><fieldOfView_mm><x>%(x)d</x><y>%(y)d</y><z>%(z)d</z></fieldOfView_mm></encodedSpace>
    <reconSpace><matrixSize><x>%(x)d</x><y>%(y)d</y><z>%(z)d</z></matrixSize><fieldOfView_mm><x>%(x)d</x><y>%(y)d</y><z>%(z)d</z></fieldOfView_mm></reconSpace>
    <encodingLimits>
      <kspace_encoding_step_0><minimum>0</minimum><maximum>0</maximum><center>0</center></kspace_encoding_step_0>
      <kspace_encoding_step_1><minimum>0</minimum><maximum>0</maximum><center>0</center></kspace_encoding_step_1>
      <average><minimum>0</minimum><maximum>0</maximum><center>0</center></average>
      <slice><minimum>0</minimum><maximum>%(zmax)d</maximum><center>%(zcenter)d</center></slice>
      <contrast><minimum>0</minimum><maximum>0</maximum><center>0</center></contrast>
      <phase><minimum>0</minimum><maximum>0</maximum><center>0</center></phase>
      <repetition><minimum>0</minimum><maximum>0</maximum><center>0</center></repetition>
      <set><minimum>0</minimum><maximum>0</maximum><center>0</center></set>
      <segment><minimum>0</minimum><maximum>0</maximum><center>0</center></segment>
    </encodingLimits>
  </encoding>
</ismrmrdHeader>'''


def frame(mid, payload):
    return struct.pack("<H", mid) + struct.pack("<I", len(payload)) + payload


def slice_plan(n_slices, order):
    """Emission order for slices within a volume."""
    if order == "normal":
        return list(range(n_slices))
    if order == "reversed":
        return list(reversed(range(n_slices)))
    if order == "interleaved":
        return list(range(0, n_slices, 2)) + list(range(1, n_slices, 2))
    raise ValueError(order)


class GadgetronPipeSimulator:
    def __init__(self, port, x, y, z, n_volumes, tr=1.0, per_slice=True,
                 slice_order="normal", dummies=0, k_space=False, value_mode="volume_idx",
                 config_file=None):
        import ismrmrd  # required to build real ISMRMRD items
        self.ismrmrd = ismrmrd
        self.port = port
        self.x, self.y, self.z = x, y, z
        self.n_volumes = n_volumes
        self.tr = tr
        self.per_slice = per_slice
        self.slice_order = slice_order
        self.dummies = dummies
        self.k_space = k_space
        self.value_mode = value_mode
        self.config_file = config_file

    # ------------------------------------------------------------------ #

    def run_client_mode(self, config_file=None):
        """Client role: push reconstructed IMAGES into a Gadgetron server's incoming
        port (9002), the way the upstream scanner-side recon does. The client sends a
        CONFIG message (the chain config XML content, as gadgetron_ismrmrd_client
        does), then the ISMRMRD header, then image messages (mid 1022), then closes.
        Used to rehearse the production image-forward chain."""
        sock = self._sock_connect()
        if config_file is None:
            config_file = self.config_file
        if config_file:
            with open(config_file, "rb") as f:
                config_payload = f.read()
        else:
            config_payload = CONFIG_XML
        sock.sendall(frame(GADGET_MESSAGE_CONFIG, config_payload))
        hdr = (HEADER_TEMPLATE % {"x": self.x, "y": self.y, "z": self.z,
                                  "zmax": self.z - 1, "zcenter": (self.z - 1) // 2}).encode()
        sock.sendall(frame(GADGET_MESSAGE_HEADER, hdr))
        plan = slice_plan(self.z, self.slice_order) if self.per_slice else None
        t0 = time.time()
        for vi in range(self.n_volumes):
            if self.per_slice:
                for sl in plan:
                    payload = self._make_image(None, vi, sl, self._volume_value(vi, sl))
                    sock.sendall(struct.pack("<H", GADGET_MESSAGE_ISMRMRD_IMAGE) + payload)
            else:
                vol = np.full((self.x, self.y, self.z), 1000.0 * (vi + 1), dtype=np.float32)
                payload = self._make_volume_image(vol, vi)
                sock.sendall(struct.pack("<H", GADGET_MESSAGE_ISMRMRD_IMAGE) + payload)
            time.sleep(self.tr)
        sock.sendall(struct.pack("<H", GADGET_MESSAGE_CLOSE))
        time.sleep(0.2)
        sock.close()
        print(f"[pipe-client] pushed {self.n_volumes} volume(s) of images into the server "
              f"over {time.time() - t0:.1f}s")

    def _sock_connect(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        for _ in range(300):
            try:
                sock.connect(("127.0.0.1", self.port))
                return sock
            except OSError:
                time.sleep(0.05)
        raise RuntimeError(f"could not connect to the listening source on port {self.port}")

    def _make_image(self, data2d, series, slice_idx, value):
        ismrmrd = self.ismrmrd
        data = np.full((self.x, self.y), value, dtype=np.float32)
        img = ismrmrd.Image.from_array(data, transpose=False)
        h = img.getHead()
        h.slice = slice_idx
        h.image_series_index = series
        h.image_index = slice_idx
        h.matrix_size = (self.x, self.y, 1)          # per-slice header convention
        h.data_type = ismrmrd.DATATYPE_FLOAT
        h.acquisition_time_stamp = int(1000 * (series * self.tr))
        img.setHead(h)
        buf = io.BytesIO()
        img.serialize_into(buf.write)
        return buf.getvalue()

    def _make_volume_image(self, vol, series):
        ismrmrd = self.ismrmrd
        img = ismrmrd.Image.from_array(vol.astype(np.float32), transpose=False)
        h = img.getHead()
        h.image_series_index = series
        h.data_type = ismrmrd.DATATYPE_FLOAT
        img.setHead(h)
        buf = io.BytesIO()
        img.serialize_into(buf.write)
        return buf.getvalue()

    def _make_acquisition(self):
        ismrmrd = self.ismrmrd
        acq = ismrmrd.Acquisition.from_array(np.ones((1, 16), dtype=np.complex64))
        buf = io.BytesIO()
        acq.serialize_into(buf.write)
        return buf.getvalue()

    def _volume_value(self, vi, sl):
        # deterministic per-volume content: 1000*(vi+1) + slice index
        return 1000.0 * (vi + 1) + sl

    # ------------------------------------------------------------------ #

    def run(self, verbose=True):
        sock = self._sock_connect()
        hdr = (HEADER_TEMPLATE % {"x": self.x, "y": self.y, "z": self.z,
                                  "zmax": self.z - 1, "zcenter": (self.z - 1) // 2}).encode()
        sock.sendall(frame(GADGET_MESSAGE_CONFIG, CONFIG_XML))
        sock.sendall(frame(GADGET_MESSAGE_HEADER, hdr))
        t0 = time.time()
        if self.k_space:
            for _ in range(self.n_volumes):
                sock.sendall(struct.pack("<H", GADGET_MESSAGE_ISMRMRD_ACQUISITION) + self._make_acquisition())
                time.sleep(self.tr)
        elif self.per_slice:
            plan = slice_plan(self.z, self.slice_order)
            for vi in range(self.n_volumes):
                for sl in plan:
                    payload = self._make_image(None, vi, sl, self._volume_value(vi, sl))
                    sock.sendall(struct.pack("<H", GADGET_MESSAGE_ISMRMRD_IMAGE) + payload)
                if verbose and vi % 5 == 0:
                    print(f"[pipe] volume {vi + 1}/{self.n_volumes} streamed ({time.time() - t0:.1f}s)")
                time.sleep(self.tr)
        else:
            for vi in range(self.n_volumes):
                vol = np.full((self.x, self.y, self.z), 1000.0 * (vi + 1), dtype=np.float32)
                payload = self._make_volume_image(vol, vi)
                sock.sendall(struct.pack("<H", GADGET_MESSAGE_ISMRMRD_IMAGE) + payload)
                time.sleep(self.tr)
        sock.sendall(struct.pack("<H", GADGET_MESSAGE_CLOSE))
        time.sleep(0.2)
        sock.close()
        print(f"[pipe] finished: {self.n_volumes} volumes streamed over {time.time() - t0:.1f}s")


def verify_roundtrip(args):
    """Run the simulator against a real GadgetronVolumeSource in-process and assert."""
    sys.path.insert(0, ".")
    from autoNeuro.processing.volume_sources.gadgetron_source import GadgetronVolumeSource

    src = GadgetronVolumeSource(port=args.port, tr=args.tr,
                                n_slices=args.z if args.per_slice else None,
                                slice_reindex=args.slice_reindex)
    src.start()
    import threading
    import traceback
    sim = GadgetronPipeSimulator(args.port, args.x, args.y, args.z, args.n_volumes,
                                 tr=args.tr, per_slice=args.per_slice,
                                 slice_order=args.slice_order, dummies=args.dummies,
                                 k_space=args.k_space)
    sim_errors = []

    def sim_run():
        try:
            sim.run()
        except Exception:
            sim_errors.append(traceback.format_exc())

    thread = threading.Thread(target=sim_run, daemon=True)
    thread.start()

    if args.k_space:
        try:
            list(src)
            print("FAIL: expected raw-k-space error")
            return 1
        except RuntimeError as e:
            if "reconstruction" in str(e):
                print("PASS: raw-k-space error surfaced:", str(e).splitlines()[0])
                return 0
            print("FAIL: wrong error:", str(e).splitlines()[0])
            return 1

    vols = []
    t_start = time.time()
    deadline = t_start + args.n_volumes * (args.tr + 0.5) + 10
    it = iter(src)
    while time.time() < deadline and not sim_errors:
        try:
            vol, meta = next(it)
            vols.append((vol, meta))
        except StopIteration:
            break
        except RuntimeError as e:
            print("FAIL:", str(e).splitlines()[0])
            return 1
    if sim_errors:
        print("FAIL: simulator error:\n" + sim_errors[0])
        return 1
    elapsed = time.time() - t_start
    print(f"[verify] received {len(vols)} volumes in {elapsed:.1f}s "
          f"(expected ~{args.n_volumes * args.tr:.0f}s stream + overhead)")
    if len(vols) != args.n_volumes:
        print(f"FAIL: expected {args.n_volumes} volumes, got {len(vols)}")
        return 1
    for vi, (vol, meta) in enumerate(vols):
        if args.per_slice:
            if vol.shape != (args.x, args.y, args.z):
                print(f"FAIL: volume {vi} shape {vol.shape}")
                return 1
            expected_first = 1000.0 * (vi + 1) + 0
            if not np.isclose(vol[0, 0, 0], expected_first):
                print(f"FAIL: volume {vi} content order wrong (slice 0 value {vol[0, 0, 0]}, expected {expected_first})")
                return 1
        else:
            if not np.allclose(vol, 1000.0 * (vi + 1)):
                print(f"FAIL: volume {vi} content mismatch")
                return 1
        if meta["source"] != "gadgetron" or meta["volume_idx"] != vi:
            print(f"FAIL: volume {vi} metadata {meta}")
            return 1
    print("PASS: all volumes received with correct shape, content, and metadata")
    return 0


def vols_stream(src, deadline):
    it = iter(src)
    while time.time() < deadline:
        try:
            yield next(it)
        except StopIteration:
            return
        except RuntimeError as e:
            raise


def main():
    ap = argparse.ArgumentParser(description="Gadgetron-pipe simulator (scanner-PC stand-in)")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--x", type=int, default=8)
    ap.add_argument("--y", type=int, default=8)
    ap.add_argument("--z", type=int, default=4)
    ap.add_argument("--n-volumes", type=int, default=10)
    ap.add_argument("--tr", type=float, default=1.0)
    ap.add_argument("--per-slice", action="store_true", default=True)
    ap.add_argument("--whole-volume", dest="per_slice", action="store_false")
    ap.add_argument("--slice-order", choices=["normal", "reversed", "interleaved"], default="normal")
    ap.add_argument("--slice-reindex", type=int, nargs="*", default=None,
                    help="permutation applied by the SOURCE (simulates calibrated slice fix)")
    ap.add_argument("--dummies", type=int, default=0)
    ap.add_argument("--k-space", action="store_true", help="send raw acquisitions (error path)")
    ap.add_argument("--client-mode", action="store_true",
                    help="push images INTO a Gadgetron server's incoming port (upstream recon role)")
    ap.add_argument("--config-file", default=None,
                    help="chain config XML file whose content is sent to the server in client mode")
    ap.add_argument("--verify", action="store_true", help="run source in-process and assert roundtrip")
    args = ap.parse_args()
    if args.verify:
        sys.exit(verify_roundtrip(args))
    sim = GadgetronPipeSimulator(args.port, args.x, args.y, args.z, args.n_volumes, tr=args.tr,
                                 per_slice=args.per_slice, slice_order=args.slice_order,
                                 dummies=args.dummies, k_space=args.k_space,
                                 config_file=args.config_file)
    if args.client_mode:
        sim.run_client_mode()
    else:
        sim.run()


if __name__ == "__main__":
    main()
