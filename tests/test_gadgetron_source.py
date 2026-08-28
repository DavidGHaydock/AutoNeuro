"""Protocol-level tests for GadgetronVolumeSource.

These tests run the source against a mock server that speaks the REAL Gadgetron
external-module framing (uint16 message id + uint32 length + payload, with the
config/header handshake), so they exercise the actual gadgetron Python client
protocol — not a re-implementation. Skipped when the optional `gadgetron`
client is not installed.
"""
import io
import socket
import struct
import threading
import time

import numpy as np
import pytest

gadgetron = pytest.importorskip("gadgetron")
ismrmrd = pytest.importorskip("ismrmrd")

from autoNeuro.processing.volume_sources.gadgetron_source import GadgetronVolumeSource
from autoNeuro.processing.volume_sources import VOLUME_SOURCE_REGISTRY, get_volume_source

CONFIG_XML = b"<gadgetronStream><configuration><name>mock</name></configuration></gadgetronStream>"
HEADER_XML = b'''<?xml version="1.0"?>
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.ismrm.org/ISMRMRD ismrmrd.xsd">
  <experimentalConditions><H1resonanceFrequency_Hz>127000000</H1resonanceFrequency_Hz></experimentalConditions>
  <acquisitionSystemInformation><systemVendor>mock</systemVendor><systemModel>mock</systemModel><receiverChannels>1</receiverChannels></acquisitionSystemInformation>
  <encoding>
    <trajectory>cartesian</trajectory>
    <encodedSpace><matrixSize><x>4</x><y>4</y><z>3</z></matrixSize><fieldOfView_mm><x>4</x><y>4</y><z>3</z></fieldOfView_mm></encodedSpace>
    <reconSpace><matrixSize><x>4</x><y>4</y><z>3</z></matrixSize><fieldOfView_mm><x>4</x><y>4</y><z>3</z></fieldOfView_mm></reconSpace>
    <encodingLimits>
      <kspace_encoding_step_0><minimum>0</minimum><maximum>0</maximum><center>0</center></kspace_encoding_step_0>
      <kspace_encoding_step_1><minimum>0</minimum><maximum>0</maximum><center>0</center></kspace_encoding_step_1>
      <average><minimum>0</minimum><maximum>0</maximum><center>0</center></average>
      <slice><minimum>0</minimum><maximum>2</maximum><center>1</center></slice>
      <contrast><minimum>0</minimum><maximum>0</maximum><center>0</center></contrast>
      <phase><minimum>0</minimum><maximum>0</maximum><center>0</center></phase>
      <repetition><minimum>0</minimum><maximum>0</maximum><center>0</center></repetition>
      <set><minimum>0</minimum><maximum>0</maximum><center>0</center></set>
      <segment><minimum>0</minimum><maximum>0</maximum><center>0</center></segment>
    </encodingLimits>
  </encoding>
</ismrmrdHeader>'''

GADGET_MESSAGE_CONFIG = 2
GADGET_MESSAGE_HEADER = 3
GADGET_MESSAGE_CLOSE = 4
GADGET_MESSAGE_ISMRMRD_ACQUISITION = 1008
GADGET_MESSAGE_ISMRMRD_IMAGE = 1022


def _frame(mid, payload):
    return struct.pack("<H", mid) + struct.pack("<I", len(payload)) + payload


def make_slice_image(series, slice_idx, value, matrix=(4, 4, 1)):
    """A 2-D ISMRMRD slice image whose pixels encode (series, slice) for assembly
    checks. Per-slice images carry matrix_size z=1 (the ISMRMRD convention for
    slice streams); the source assembles slices using the configured n_slices."""
    data = np.full((matrix[0], matrix[1]), value, dtype=np.float32)
    img = ismrmrd.Image.from_array(data, transpose=False)
    head = img.getHead()
    head.slice = slice_idx
    head.image_series_index = series
    head.image_index = slice_idx
    head.matrix_size = matrix
    head.data_type = ismrmrd.DATATYPE_FLOAT
    head.acquisition_time_stamp = 1000 * series + slice_idx
    img.setHead(head)  # getHead() returns a copy; write it back
    return img


def serialize_image(img):
    buf = io.BytesIO()
    img.serialize_into(buf.write)
    return buf.getvalue()


class MockGadgetronServer(threading.Thread):
    """Speaks the real Gadgetron external-module framing to one client."""

    def __init__(self, port, messages):
        super().__init__(daemon=True)
        self.port = port
        self.messages = messages          # list of (mid, payload-bytes)
        self.sent = []
        self.ready = threading.Event()

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        for _ in range(200):  # retry while the client binds
            try:
                sock.connect(("127.0.0.1", self.port))
                break
            except OSError:
                time.sleep(0.01)
        else:
            raise RuntimeError("mock could not connect to the source port")
        self.ready.set()
        # config/header handshake: uint16 mid + uint32 length + bytes
        sock.sendall(_frame(GADGET_MESSAGE_CONFIG, CONFIG_XML))
        sock.sendall(_frame(GADGET_MESSAGE_HEADER, HEADER_XML))
        # item messages are self-delimiting: uint16 mid + serialized payload (no length)
        for mid, payload in self.messages:
            sock.sendall(struct.pack("<H", mid) + payload)
            self.sent.append(mid)
        sock.sendall(struct.pack("<H", GADGET_MESSAGE_CLOSE))
        time.sleep(0.1)
        sock.close()


def _start_mock(source, messages):
    mock = MockGadgetronServer(source.port, messages)
    mock.start()
    mock.ready.wait(timeout=5)
    return mock


def test_out_of_order_slices_assembled_by_header():
    src = GadgetronVolumeSource(port=0, tr=1.0, n_slices=3)
    src.start()
    assert src.port > 0  # ephemeral port exposed after bind
    # two series; slices arrive interleaved and out of order
    messages = []
    for k in [2, 0, 1]:                      # series 0, value = slice index
        messages.append((GADGET_MESSAGE_ISMRMRD_IMAGE, serialize_image(make_slice_image(0, k, k))))
    for k in [1, 2, 0]:                      # series 1, value = 10 + slice index
        messages.append((GADGET_MESSAGE_ISMRMRD_IMAGE, serialize_image(make_slice_image(1, k, 10 + k))))
    _start_mock(src, messages)

    vols = [(v, m) for v, m in src]
    assert len(vols) == 2
    v0, m0 = vols[0]
    v1, m1 = vols[1]
    assert v0.shape == (4, 4, 3) and v1.shape == (4, 4, 3)
    assert np.all(v0[0, 0, :] == [0, 1, 2])       # header-ordered, not arrival-ordered
    assert np.all(v1[0, 0, :] == [10, 11, 12])
    assert m0["source"] == "gadgetron" and m0["tr"] == 1.0
    assert m0["volume_idx"] == 0 and m1["volume_idx"] == 1
    assert m0["matrix_size"] == [4, 4, 3]


def test_three_d_image_message_passes_through():
    src = GadgetronVolumeSource(port=0)
    src.start()
    vol = np.arange(4 * 4 * 3, dtype=np.float32).reshape(4, 4, 3)
    img = ismrmrd.Image.from_array(vol, transpose=False)
    head = img.getHead()
    head.image_series_index = 7
    head.data_type = ismrmrd.DATATYPE_FLOAT
    img.setHead(head)
    _start_mock(src, [(GADGET_MESSAGE_ISMRMRD_IMAGE, serialize_image(img))])
    vols = list(src)
    assert len(vols) == 1
    assert np.allclose(vols[0][0], vol)
    assert vols[0][1]["image_series_index"] == 7


def test_image_array_batch_yields_volumes():
    src = GadgetronVolumeSource(port=0)
    src.start()
    data = np.zeros((4, 4, 3, 2), dtype=np.complex64)
    data[..., 0] = 1.0
    data[..., 1] = 2.0
    headers = np.empty(2, dtype=object)
    for i in range(2):
        img = ismrmrd.Image.from_array(np.abs(data[..., i]).astype(np.float32), transpose=False)
        headers[i] = img.getHead()
        headers[i].image_series_index = i
    from gadgetron.types.image_array import ImageArray
    buf = io.BytesIO()
    from gadgetron.types.image_array import write_image_array
    write_image_array(buf, ImageArray(data=data, headers=headers, meta=[]))
    # write_image_array embeds the 2-byte message id; strip it (the mock adds its own)
    _start_mock(src, [(1024, buf.getvalue()[2:])])
    vols = [(v, m) for v, m in src]
    assert len(vols) == 2
    assert np.allclose(vols[0][0], 1.0) and np.allclose(vols[1][0], 2.0)


def test_raw_kspace_acquisition_raises_actionable_error():
    src = GadgetronVolumeSource(port=0)
    src.start()
    acq = ismrmrd.Acquisition.from_array(np.ones((1, 16), dtype=np.complex64))
    buf = io.BytesIO()
    acq.serialize_into(buf.write)
    _start_mock(src, [(GADGET_MESSAGE_ISMRMRD_ACQUISITION, buf.getvalue())])
    with pytest.raises(RuntimeError, match="reconstruction"):
        list(src)


def test_registry_entry_and_config_selection():
    assert VOLUME_SOURCE_REGISTRY["gadgetron"] is GadgetronVolumeSource
    src = get_volume_source("gadgetron", port=0)
    assert isinstance(src, GadgetronVolumeSource)
