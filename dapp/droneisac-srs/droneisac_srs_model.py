"""Triton Python backend model ``isac_srs``: this system's multi-UE SRS sensing inside NVIDIA's dApp.

A drop-in for the model of NVIDIA Aerial ISAC SDK's ``isac-dapp-002``: the same model name, the
same inputs (``channel_data``, ``n_rx_srs``, ``timestamp_tai_ns``, ``ue_params``, ``ue_toa_us``)
and the same outputs (``status``, ``meta``, ``rd_map``, ``track_frames``, ``more_*``), so the
dApp's C++ E3 handler, ZMQ publisher and web visualizer run unchanged. The sensing is
``droneisac.dapp_core.SrsDappCore``: per-chain alignment, clutter band, spatial null and CFAR
batched over UEs on the GPU, then joint multi-UE association and tracking.

The model's parameters are the ``application.isac_srs`` block of the app config, as NVIDIA's
deploy script writes them: ``site_file`` (network.json with an ``imsi`` per UE), ``ue_map_file``,
``cpi_slots``, ``slot_rate_hz``, ``carrier_hz``, ``scs_hz``, ``max_maps_per_response``.
"""
import json

import numpy as np
import triton_python_backend_utils as pb_utils

from droneisac.dapp_core import SrsDappCore
from droneisac.srs_multistatic import MultiUeConfig
from droneisac.srs_sensing import SrsDetectionConfig

INPUTS = ("channel_data", "n_rx_srs", "timestamp_tai_ns", "ue_params", "ue_toa_us")


class TritonPythonModel:
    def initialize(self, args):
        cfg = json.loads(json.loads(args["model_config"])["parameters"]["config"]["string_value"])
        cpi = int(cfg.get("cpi_slots", 128))
        hop = int(round(float(cfg.get("snapshot_interval_s", 0.32)) * float(cfg.get("slot_rate_hz", 400.0))))
        self.core = SrsDappCore(
            cfg.get("site_file"), ue_map=cfg.get("ue_map_file"),
            cfg=MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=cpi, hop_slots=hop)),
            slot_rate_hz=float(cfg.get("slot_rate_hz", 400.0)), carrier_hz=float(cfg.get("carrier_hz", 3.625e9)),
            scs_hz=float(cfg.get("scs_hz", 30e3)), max_maps_per_response=int(cfg.get("max_maps_per_response", 4)),
            device=cfg.get("device", "auto"), threaded=bool(cfg.get("threaded", True)))
        pb_utils.Logger.log_info(f"[droneisac] isac_srs ready: CPI {cpi} slots, hop {hop}, "
                                 f"site {'yes' if cfg.get('site_file') else 'no (maps only)'}")

    def execute(self, requests):
        responses = []
        for request in requests:
            arg = {n: pb_utils.get_input_tensor_by_name(request, n).as_numpy() for n in INPUTS}
            try:
                self.core.ingest(arg["channel_data"].reshape(-1), int(arg["n_rx_srs"].item()),
                                 int(arg["timestamp_tai_ns"].item()), arg["ue_params"].reshape(-1, 12),
                                 arg["ue_toa_us"].reshape(-1))
            except Exception as e:                       # one bad slot must not stop the dApp
                pb_utils.Logger.log_error(f"[droneisac] slot dropped: {e}")
                self.core.n_dropped += 1
                responses.append(self._respond(1))
                continue
            results = self.core.take_results()
            if not results:
                responses.append(self._respond(2))
                continue
            (meta, power), more = results[0], results[1:]
            tensors = [pb_utils.Tensor("meta", meta), pb_utils.Tensor("rd_map", power.reshape(-1))]
            if more:
                tensors += [pb_utils.Tensor("more_meta", np.concatenate([m for m, _ in more])),
                            pb_utils.Tensor("more_rd_map", np.concatenate([p.reshape(-1) for _, p in more])),
                            pb_utils.Tensor("more_sizes", np.array([[m.size, p.size] for m, p in more], np.int64))]
            responses.append(self._respond(0, *tensors))
        return responses

    def _respond(self, code, *tensors):
        st = self.core.status()
        st[0] = code
        out = [pb_utils.Tensor("status", st), *tensors]
        frames = self.core.take_frames()
        if frames is not None:
            out.append(pb_utils.Tensor("track_frames", frames))
        return pb_utils.InferenceResponse(output_tensors=out)

    def finalize(self):
        self.core.close()
        if self.core.latency_ms:
            lat = np.asarray(self.core.latency_ms)
            pb_utils.Logger.log_info(f"[droneisac] CPI latency p50 {np.median(lat):.1f} ms, p99 {np.percentile(lat, 99):.1f} ms, "
                                     f"dropped {self.core.n_dropped}")
