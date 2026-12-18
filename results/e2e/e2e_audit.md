# End-to-end audit, v0.14.0

Fresh synthetic scenes (seed 23), uplink captures 4.8 s, downlink runs 3.0 s. **11 PASS, 1 WARN, 0 FAIL, 1 SKIP.**

| Chain | What runs end to end | Result | Pass rule | Seconds |
|---|---|---|---|---|
| E1 | Downlink sensing, three sites (radar chain to classified multistatic tracks) | WARN | every target tracked at least 80 % of frames, RMSE at most 10 m, false tracks at most 0.2 per frame, at most one class wrong | 143.0 |
| E2 | 3GPP sensing architecture (AF request to NEF exposure) | PASS | exposure rules hold for both AFs; every target tracked at least 80 %, RMSE at most 10 m, false tracks at most 0.2, at most one class wrong | 149.1 |
| E3 | Uplink SRS through the dApp core (capture to NDJSON track frames) | PASS | targets tracked at least 80 % (3 m gate, as the SDK), false tracks at most 0.3 per frame | 10.6 |
| E4 | Live O-RAN path through NVIDIA's E3 agent | PASS | no slot dropped, IQ and UE parameters bit exact, same maps and tracks as offline | 24.2 |
| E5 | O-RAN 7.2x fronthaul into the dApp (U-plane packets, BFP) | PASS | tracking through the fronthaul within 5 points of the direct path, false tracks within 0.1 | 36.3 |
| E6 | NVIDIA Triton deployment of the dApp | PASS | no error response; same number of maps as offline; every track frame equal to offline | 7.7 |
| E7 | Camera fusion inside the dApp (off, label, fused) | PASS | label mode names tracks without moving them; fused mode tracks at least as well as radio only (2 points), no extra false tracks | 21.3 |
| E8 | Drone height and class through the dApp (elevation mode, uplink classifier) | PASS | defaults with elevation mode: the 8 m quadcopter tracked at least 60 % of frames, height RMSE under 3 m (gate A5), classed drone in most frames, false tracks at most 0.3 per frame | 35.4 |
| E9 | Rotor micro-Doppler from per-symbol uplink samples | PASS | rotors flagged on at least 90 % of drones (3 rotor speeds x 3 phases) and on no pedestrian, car, robot or bird, 40 dB per sample; rotor rate within 10 % on at least 80 % (multi-rotor dictionary fit, v0.14.0) | 70.5 |
| E10 | Drone NeuralMTI release path (plan, SDK world, model card, hash check) | PASS | plan writes valid SDK worlds; the card carries the checkpoint hash; a wrong checkpoint is refused | 1.8 |
| E12 | 3GPP sensing service with security (TS 23.137 procedures, TR 33.777) | PASS | forged token refused; mid-session modify applied; every report sealed; nothing exposed in the exclusion zone or outside the area; reporting interval met; results deleted after the retention time | 35.2 |
| E13 | Uplink sensing from PUSCH channel estimates through NVIDIA's E3 agent (Tier 5) | PASS | through the agent: no slot dropped, H estimates bit exact, same detections as offline; targets tracked at least 80 % (3 m gate), false tracks at most 0.3 per frame | 27.8 |
| E11 | Measured dataset nvidia/aerial-isac-srs-iq through the dApp | SKIP | needs the dataset (--dataset DIR); not reachable from the build environment | 0.0 |
