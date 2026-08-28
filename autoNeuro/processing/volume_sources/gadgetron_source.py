"""GadgetronVolumeSource — online acquisition via a Gadgetron server (ISMRMRD).

The acquisition seam is site-agnostic: this is ONE volume source among the
registry entries (offline / directory_watcher / bids_replay / nitorch /
gadgetron). Sites that do not run Gadgetron use a different source (e.g. the
directory watcher for DICOM/NIfTI drop folders); nothing else in the loop
depends on Gadgetron.

When Gadgetron IS used, this source implements the Gadgetron-4 "external
Python module" topology: the Gadgetron server (on the scanner-side
workstation) connects OUT to the listening socket opened here, performs the
XML config + ISMRMRD-header handshake, and then streams reconstructed
ISMRMRD messages (images or image arrays). The `gadgetron` Python client
package does the protocol framing; we only interpret items.

Volume assembly is header-ordered, not arrival-ordered: 2-D image slices are
grouped by their ISMRMRD header `slice` index within each `image_series_index`,
so interleaved or out-of-order delivery is handled correctly. 3-D image
messages and image-array (batch) messages are emitted as complete volumes.
Raw k-space (Acquisition) messages raise a clear error: the Gadgetron chain
must include reconstruction that produces images.

Verification: tests/test_gadgetron_source.py runs the source against a mock
server that speaks the real protocol framing (uint16 message id + uint32
length + payload; config/header handshake). The repeatable end-to-end
procedure against a real Gadgetron installation is documented in
docs/gadgetron-integration.md and scripted in scripts/verify_gadgetron.py.
"""
import socket
import threading
import traceback

import numpy as np


class GadgetronVolumeSource:
    """Stream reconstructed volumes from a Gadgetron server (external-listener mode).

    Parameters
    ----------
    port : int
        TCP port to listen on (the Gadgetron chain's external module connects
        here). 0 binds an ephemeral port; the chosen port is exposed as
        ``.port`` after ``start()``.
    tr : float, optional
        Repetition time in seconds (metadata only; volume cadence is driven by
        the scanner).
    n_slices : int, optional
        Expected slices per volume. Defaults to the ISMRMRD header's
        ``matrix_size[2]`` when omitted.
    slice_reindex : sequence, optional
        Permutation applied to the assembled slice axis (e.g. to correct
        vendor slice ordering). Applied after header ordering.
    start : bool
        Bind and accept immediately on construction (default False; call
        ``start()`` explicitly, or iterate).
    """

    name = "gadgetron"

    def __init__(self, port=18000, tr=None, n_slices=None, slice_reindex=None, start=False):
        try:
            import gadgetron  # noqa: F401  (protocol client; optional dependency)
            import ismrmrd  # noqa: F401  (item types; comes with gadgetron)
        except ImportError as e:  # pragma: no cover - depends on optional dep
            raise ImportError(
                "GadgetronVolumeSource requires the Gadgetron Python client "
                "(pip install gadgetron). Use the offline / directory_watcher / "
                "bids_replay / nitorch sources otherwise.") from e
        self.port = int(port)
        self.tr = tr
        self.n_slices = n_slices
        self.slice_reindex = slice_reindex
        self._started = False
        self._volumes = {}          # image_series_index -> {slice_idx: (data, head)}
        self._volume_counter = 0
        self._queue = []            # list-based FIFO with a condition variable
        self._cond = threading.Condition()
        self._thread = None
        if start:
            self.start()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self):
        """Bind the listening socket (synchronous; exposes ``.port``) and spawn the
        accept/stream thread (idempotent)."""
        if self._started:
            return self
        self._started = True
        self._bind()  # binds now so .port is known and bind errors surface immediately
        self._thread = threading.Thread(target=self._listener_loop, daemon=True, name="gadgetron-listener")
        self._thread.start()
        return self

    def _post(self, message):
        with self._cond:
            self._queue.append(message)
            self._cond.notify_all()

    def _bind(self):
        """Bind, listen; the accept happens in the listener thread.

        Binds dual-stack (IPv6 with V6ONLY=0) so that peers resolving
        "localhost" to ::1 — as Gadgetron's connector does — can connect;
        falls back to IPv4 where IPv6 is unavailable.
        """
        try:
            sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("::", self.port))
            sock.listen(1)
        except OSError:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", self.port))
            sock.listen(1)
        self._sock = sock
        self.port = int(sock.getsockname()[1])  # expose the actual (possibly ephemeral) port

    def _accept(self):
        """Accept one Gadgetron connection; return a client Connection."""
        from gadgetron.external.connection import Connection
        client, _ = self._sock.accept()
        return Connection(client)

    def _listener_loop(self):
        try:
            conn = self._accept()
        except Exception as e:  # accept failure must not hang the consumer
            self._post(("error", f"GadgetronVolumeSource could not accept on port {self.port}: {e}"))
            self._post(("done",))
            return
        try:
            for item in conn:
                try:
                    self._handle_item(item)
                except Exception as e:
                    self._post(("error", f"{e}\n{traceback.format_exc()}"))
                    return
        except Exception as e:
            self._post(("error", f"Gadgetron stream failed: {e!r}\n{traceback.format_exc()}"))
        finally:
            try:
                conn.socket.close()  # sends the protocol close message before closing
            except Exception:
                pass
            self._flush_pending()
            self._post(("done",))

    # ------------------------------------------------------------------ #
    # Item interpretation
    # ------------------------------------------------------------------ #

    def _handle_item(self, item):
        import ismrmrd
        if isinstance(item, ismrmrd.Image):
            self._handle_image(item)
        elif item.__class__.__name__ == "ImageArray":
            self._handle_image_array(item)
        elif isinstance(item, ismrmrd.Acquisition):
            raise RuntimeError(
                "Received raw k-space ISMRMRD acquisitions from Gadgetron. The Gadgetron "
                "chain must include reconstruction producing images (e.g. a generic "
                "recon + image-finish gadget) or image arrays; see docs/gadgetron-integration.md.")
        # Waveform / recon-data / bucket / text messages: ignored for the volume stream.

    def _normalize_image_data(self, data):
        """Map the client-side ISMRMRD image layout onto spatial axes.

        The gadgetron client delivers images as [cha, z, x, y] for per-slice
        messages (z == 1) and as [cha, x, y, z] for whole-volume messages;
        content is C-ordered, so no transpose is needed. Returns a 2-D (x, y)
        slice or a 3-D (x, y, z) volume.
        """
        data = np.asarray(data)
        if np.iscomplexobj(data):
            data = np.abs(data)
        if data.ndim == 4:
            if data.shape[1] == 1:
                return np.asarray(data[0, 0])          # per-slice: [cha, z=1, x, y]
            return np.asarray(data[0])                 # whole volume: [cha, x, y, z]
        if data.ndim == 3:
            return np.asarray(data)
        if data.ndim == 2:
            return np.asarray(data)
        while data.ndim > 2 and data.shape[0] == 1:    # conservative leading-singleton squeeze
            data = data[0]
        return np.asarray(data)

    def _handle_image(self, img):
        head = img.getHead()
        data = self._normalize_image_data(img.data)
        series = int(head.image_series_index)
        if data.ndim == 3:
            # full volume in one message
            vol = self._reorder(data)
            self._emit(vol, head, series)
            return
        # 2-D slice: assemble by header order
        slices = self._volumes.setdefault(series, {})
        slices[int(head.slice)] = (data, head)
        if len(slices) >= self._slices_per_volume(head):
            vol = self._assemble(slices)
            self._volumes.pop(series, None)
            self._emit(vol, head, series)

    def _handle_image_array(self, arr):
        data = np.asarray(arr.data)
        if np.iscomplexobj(data):
            data = np.abs(data)
        headers = np.asarray(arr.headers, dtype=object)
        if headers.ndim != 1:
            raise RuntimeError(
                "ImageArray batches with per-slice header grids are not yet supported; "
                "configure the Gadgetron chain to send per-volume image arrays "
                "([x, y, z, n_volumes] data with one header per volume).")
        if data.ndim == 4 and data.shape[3] == len(headers):
            for i, h in enumerate(headers.flat):
                self._emit(self._reorder(data[..., i]), h, int(h.image_series_index))
        elif data.ndim == 3 and len(headers) == 1:
            h = headers.flat[0]
            self._emit(self._reorder(data), h, int(h.image_series_index))
        else:
            raise RuntimeError(
                f"ImageArray shape mismatch: data {data.shape} vs {len(headers)} headers.")

    def _slices_per_volume(self, head):
        if self.n_slices is not None:
            return int(self.n_slices)
        m = getattr(head, "matrix_size", None)
        if m is not None and int(m[2]) > 1:
            return int(m[2])
        return 1

    def _reorder(self, vol):
        vol = np.asarray(vol)
        if self.slice_reindex is not None:
            reidx = np.asarray(self.slice_reindex, dtype=int)
            if len(reidx) == vol.shape[-1]:
                vol = vol[..., reidx]
        return vol

    def _assemble(self, slices):
        order = sorted(slices.keys())
        stacked = np.stack([slices[k][0] for k in order], axis=-1)
        return self._reorder(stacked)

    def _emit(self, vol, head, series):
        vol = np.asarray(vol, float)
        self._volume_counter += 1
        meta = {
            "source": "gadgetron",
            "tr": self.tr,
            "volume_idx": self._volume_counter - 1,
            "image_series_index": series,
            "acquisition_time_stamp_ms": int(getattr(head, "acquisition_time_stamp", 0)),
            "matrix_size": list(vol.shape),
            "field_of_view_mm": [float(x) for x in getattr(head, "field_of_view", [0.0, 0.0, 0.0])],
        }
        self._post(("volume", vol, meta))

    def _flush_pending(self):
        for series in list(self._volumes):
            slices = self._volumes.pop(series)
            if slices:
                head = slices[sorted(slices.keys())[0]][1]
                self._emit(self._assemble(slices), head, series)

    # ------------------------------------------------------------------ #
    # VolumeSource protocol
    # ------------------------------------------------------------------ #

    def __iter__(self):
        if not self._started:
            self.start()
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                message = self._queue.pop(0)
            kind = message[0]
            if kind == "volume":
                yield message[1], message[2]
            elif kind == "error":
                raise RuntimeError(message[1])
            elif kind == "done":
                return
