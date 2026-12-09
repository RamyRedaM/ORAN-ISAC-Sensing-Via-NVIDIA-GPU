"""E3 client shared-memory offsets, checked against a fake /e3_ran_buffers file."""
import os
import struct

import numpy as np

from droneisac import e3_client as C


def test_telemetry_ids_and_rows(tmp_path, monkeypatch):
    assert C.telemetry_ids(["iq_samples"]) == [1] and C.telemetry_ids(["srs_iq_samples"]) == [44]
    assert "iq_samples" not in C.SRS_STREAMS and "iq_samples" in C.FH_STREAMS
    fh, pusch, hest, n_fh, srs = 4 * 6, 8, 16, 3, 12
    hdr = [0x010100, fh, pusch, hest, n_fh, 4, 0, 0, 0, srs, 0, 0, 0, 0, 0, 0, 0, 0] + [0] * 32
    body = bytearray(2 * (fh + pusch + hest + srs))
    fh_rows = np.arange(2 * fh // 2, dtype=np.int16)                 # both FH halves
    body[:2 * fh] = fh_rows.tobytes()
    srs_base = 2 * (fh + pusch + hest)
    body[srs_base + srs:srs_base + srs + 8] = np.array([7, 8, 9, 10], np.int16).tobytes()   # half 1, offset 0
    name = f"droneisac_test_{os.getpid()}"
    path = f"/dev/shm/{name}"
    with open(path, "wb") as f:
        f.write(struct.pack("<18I32I", *hdr) + bytes(body))
    try:
        v = C.SharedMemoryView("/" + name, wait_s=1)
        assert v.fh_iq_row(0, 1).tolist() == [3, 4, 5]
        assert v.fh_iq_row(1, 0).tolist() == [12, 13, 14]
        assert v.srs_iq_row(1, 0, 8).tolist() == [7, 8, 9, 10]
        v.close()
    finally:
        os.remove(path)
