# TR 38.765 drone-sensing profile and scorecard (v0.12.0)

The system was scored with the Release 20 drone-sensing evaluation of 3GPP TR 38.765: gNB monostatic sensing
of small UAVs in the UMa-AV scenario. With single-CPI detections it meets 4 of the 6 objectives: position
errors of 0.27 m horizontal and 0.18 m vertical and a radial-velocity error of 0.38 m/s at the 90th percentile,
and 1.1 % type-2 false alarms. It misses 14.0 % of the UAVs (objective 5 %) and raises a false alarm in 2 of 10
target-free drops (objective 5 %). Every figure is from simulation; run `python scripts/tr38765_scorecard.py`.

## Scorecard (seed 0, 20 drops with 300 UAVs, 10 target-free drops)

| Metric (TR 38.765) | Objective | Single CPI, radial velocity | Tracked over 6 CPIs, 3-D velocity |
|---|---|---|---|
| Missed detection | 5 % | 14.0 % (not met) | 13.7 % (not met) |
| False alarm, type 1 (target-free drops with any detection) | 5 % | 20.0 % (not met; 2 of 10 drops) | 0.0 % (met) |
| False alarm, type 2 (detections not associated with a UAV) | 5 % | 1.1 % (met) | 0.4 % (met) |
| Horizontal position error, 90th percentile | 10 m | 0.27 m (met) | 5.63 m (met) |
| Vertical position error, 90th percentile | 10 m | 0.18 m (met) | 3.04 m (met) |
| Velocity error, 90th percentile | 5 m/s | 0.38 m/s radial (met) | 25.0 m/s 3-D (not met) |

Association: Hungarian assignment on 3-D distance with a 20 m gate (TR 38.765 asks companies to report their
method). Results: `results/tr38765/scorecard.json` and `.md`. Audit check C49.

What the numbers say:
* **Misses** are mostly UAVs whose radial speed is under about 1.5 m/s (slow, hovering or crossing the beam):
  they fall in the clutter notch, and only the clutter-map change detector can find them, which needs a
  strong echo. A few are weak (RCS model 1 draws below -12 dBsm at 200 to 270 m).
* **Type-1 false alarms** in single-CPI mode are foliage echoes whose angle error puts them above the 20 m
  foliage height limit; tracking removes them (0 %).
* **Tracked 3-D velocity** is poor because one monostatic site measures only radial velocity; the cross-range
  part comes from 6 position updates in 0.6 s. A second site (bistatic or multistatic, Tier 6 item 6.4)
  measures it directly.

## Profile (TR 38.765 Annex A) and how it is implemented

| Parameter | TR 38.765 | Here |
|---|---|---|
| Scenario | UMa-AV, hexagonal 7 sites, 3 sectors | Centre site only (UAVs are dropped in the centre site), sectors at 30, 150, 270 degrees |
| Inter-site distance, gNB height | 500 m, 25 m | Same; drop region = the centre site's hexagon (circumradius 288.7 m), split into the three sectors |
| Carrier, bandwidth, SCS | 4 or 4.9 GHz, 100 MHz, 30 kHz | 4 GHz, 273 PRB at 30 kHz |
| Max power, noise figure, isolation | 52 or 37 dBm, 5 dB, 65 or 80 dB | 52 dBm, 5 dB, 80 dB |
| UAV | 0.3 x 0.4 x 0.2 m, RCS model 1 | One scattering point, RCS drawn per drop: -12.81 dBsm mean, 3.74 dB log-normal spread |
| UAVs per sector, heights, speeds | 5, uniform 25 to 300 m, 0 to 180 km/h horizontal | Same, random heading, no vertical speed |
| Minimum distances | 10 m gNB-UAV and UAV-UAV | Same |
| Target channel | TR 38.901 Table 7.9.3-2 (UMa-AV) | LOS probability, path loss and shadow fading per leg from TR 36.777 Annex B (`isac_channel.py`), shared by the two legs of the monostatic path |
| Reference signal | DL NR reference signals | Comb-2 DL reference signal, one occasion per slot, 128 occasions (64 ms CPI) |

**Deviations, stated:**
1. **Antenna array.** Configuration A is 8 x 8 x 2 elements at (0.5, 0.8) wavelength on 4 x 8 ports. The
   simulator uses 8 x 4 digital ports of one polarisation at 0.5 wavelength in both directions, so elevation
   stays unambiguous, with the 2-element vertical sub-array folded into an 11 dBi element gain.
2. **Channel.** Only the large-scale part of the Rel-19 target channel is implemented (LOS state, path loss,
   shadow fading, RCS). There are no clause 7.5 clusters and rays, and the background is the simulator's
   deterministic clutter and wind-blown foliage, not the Rel-19 stochastic background channel.
3. **Single site by default, no interference.** The six surrounding sites are not simulated by default (TR 38.765
   assumes no inter-site interference, so they only matter for the drop region). Since v0.14.1
   `Profile(neighbor_sites=3 or 6)` adds the sector of each neighbouring site that faces the centre cell, and
   `fusion="hard"` or `"hybrid"` fuses them (section "Fusion across sites" below).
4. **Clutter map learned before the drop.** Five target-free CPIs run before each drop, standing for the
   clutter map a deployed site learns continuously. Without it, UAVs present from the first CPI are learned
   as background and the change detector cannot find hovering ones.
5. **Three sectors of one site.** A UAV is seen by its own sector and weakly by the others through the back
   lobe, where a planar array cannot tell front from back. Detections sharing range and Doppler (modulo one
   Doppler interval) are one target; the strongest received power wins. A detection with no usable Doppler
   is kept only above the foliage (20 m; the simulator's trees reach 12 m, the profile's UAVs fly at 25 m or
   more).

## Sources

* [3GPP TR 38.765, Study on Integrated Sensing And Communication (ISAC) for NR (Release 20)](https://www.3gpp.org/DynaReport/38765.htm): metrics, objectives, measurement levels, Annex A; this profile was implemented from draft V0.3.0 (Feb. 2026)
* [3GPP TR 38.901 V19, clause 7.9, ISAC channel model](https://www.3gpp.org/DynaReport/38901.htm) and [R1-2508618, evaluation assumptions for ISAC](https://www.eurecom.edu/publication/8495/download/comsys-publi-8495.pdf): small-UAV RCS components (-12.81 dBsm, 0 dB, 3.74 dB)
* [Survey of the Rel-19 ISAC channel model](https://arxiv.org/pdf/2512.03506): bistatic RCS term max(sigma_M - 3 sin(beta/2), forward scattering)
* [Cellular-connected UAV coverage with 3GPP models](https://arxiv.org/pdf/2105.13717): TR 36.777 UMa-AV path loss

## Fusion across sites (v0.14.1, Tier 6 item 6.4)

The misses above are mostly UAVs crossing the centre site's beam: almost no radial speed, so they sit in its clutter
notch. A neighbouring site sees the same UAV from another angle, with radial speed. With the three neighbouring sites
at 30, 150 and 270 degrees (500 m away, each with the sector facing the centre cell), on seed 0 with 20 drops (300
UAVs) and 10 target-free drops (`python scripts/site_fusion_study.py`, `results/site_fusion/site_fusion.json`):

| Metric | Centre site alone | Hard union of all sites | Hybrid fusion |
|---|---|---|---|
| Missed detection, single CPI | 15.0 % | 1.3 % | **2.0 % (met)** |
| False alarm type 1, single CPI | 30 % | 60 % | 30 % |
| False alarm type 2, single CPI | 2.2 % | 4.0 % | 1.9 % |
| Missed detection, tracked | 12.7 % | 0.3 % | 1.0 % |
| False alarm type 1 / type 2, tracked | 0 % / 1.1 % | 0 % / 2.2 % | 0 % / 0.9 % |

Hybrid fusion: the centre site's detections stand alone; a neighbour's detection, or a weak candidate of any site (a
second CFAR level at 1e-3, never mixed into the strong detections), is declared when two sites support it within 30 m
with a summed SNR of 14 dB or more, or when one neighbour sees it at 25 dB or more. Neighbour detections count only
inside the centre cell (plus 30 m). The thresholds were tuned on the last CPI of 20 drops and 12 target-free drops of
seeds 0 and 1, so the seed-0 table shares its first 10 drops with the tuning set; seed 2, which tuning never saw, is
the held-out check (`results/site_fusion/site_fusion_seed2.json`): missed detection 16.0 % -> 2.3 % single CPI and
14.7 % -> 2.0 % tracked, type-2 false alarm 4.6 % -> 4.0 %, tracked type-1 0 % -> 0 %, but single-CPI type-1 false
alarm 30 % -> 40 % (one more of 10 target-free drops), which tracking removes. The centre-site column differs from the v0.12.0 scorecard above (15.0 % against 14.0 %)
because the neighbour links draw from the same random stream. Tracked 3-D velocity stays at about 23 m/s at the 90th
percentile in this release.

## 3-D velocity from several sites (v0.15.0)

`Profile(velocity="sites")` gives each fused measurement the radial speed of every site that sees the same drone
(nearest detection within 15 m) and updates the track with each as a scalar, gated on its own innovation. Three
directions fix all three velocity components. Held-out seed 2, hybrid fusion, 3 neighbour sites, 300 UAVs, tracked, 90th
percentile: velocity 23.3 -> 0.76 m/s (objective 5), horizontal 5.3 -> 0.52 m, vertical 3.2 -> 0.39 m; missed detection
2.0 % and false alarms unchanged. All six objectives are then met by tracks; the single-CPI type-1 false alarm is not.
Reproduce: `python scripts/site_fusion_study.py --neighbors 3 --drops 20 --empty 10 --seed 2 --velocity sites`.
The default stays `velocity="legacy"`.
