# Compliance with ETSI ISG ISAC reports (v0.12.0)

This matrix maps the system to ETSI GR ISC 003 (system and RAN architectures, February 2026) and ETSI GR ISC 002
(channel modelling, measurements and evaluation methodology, August 2025), clause by clause, as far as the
public text of each report goes. GR ISC 004 (security, privacy, trustworthiness, sustainability) is covered by
the security row of GR ISC 003 and by `droneisac/sensing_security.py`. Status: **met** (the system does what the
clause describes), **partly** (some of it, the gap stated), **not met** (in scope, not done), **n/a** (outside
the scope of a drone-sensing system on gNBs). GR reports are informative; none of this is a certification.

## ETSI GR ISC 003: system and RAN architectures

| Clause | Topic | Status | How the system meets it, or the gap |
|---|---|---|---|
| 4.1 | Sensing modes | partly | TRP monostatic and TRP-TRP bistatic (downlink, `channel.py`), UE-TRP bistatic and multistatic (uplink SRS, `srs_multistatic.py`); no TRP-UE, UE-UE or UE monostatic modes |
| 4.2 | Integration levels | met | Tight integration: the sensing signal is the NR downlink reference signal or the uplink SRS on the communication carrier |
| 4.3 | Terminology (sensing function not a sensing entity) | met | `SenFC` / `SenFP` / `SensingFunction` are separate from the gNB `SensingEntity` |
| 5.0 | Reference model: producer, consumers, input data providers, request and response | met | AF (consumer) to NEF to SenF (producer); gNBs as input data providers; JSON request and response on a measured bus |
| 5.1 | Considerations (complexity, request content, payload reduction, exposure, control and processing split, mobility, multi-operator) | partly | Control and processing split (SenF-C, SenF-P), payload reduction (detections, not IQ; Level C and D sizes), exposure rules; no multi-operator sensing, no charging, sensing entities do not move |
| 5.2.1 | Sensing function in the core (control and analytics separated) | met | SenF-C (control) and SenF-P (processing, analytics) are separate classes with their own messages |
| 5.2.2 | Service request: result types, periodicity, quality of sensing (accuracy, confidence, false positive and negative rates, latency, refresh) | met | `SensingRequest` / `SensingQoS`: position and velocity accuracy, missed-detection and false-alarm limits, reporting interval, time window; results carry detection, position, kinematics, class, confidence and tracks |
| 5.2.3 | Input data provider registration and selection by capability | met | `SiteCapability` per gNB (accuracy, missed detection, false alarm, load); `SensingFunction` selects by coverage, capability and resources and states why a site is excluded |
| 5.2.4 | Sensing data plane decoupling providers from consumers | partly | In-process message bus with a wire format; no messaging framework or sensing gateway |
| 5.2.5 | Selection, conditional reporting, task states (idle, active, paused, terminated), utilisation score | partly | Selection, modify and release with Sensing Measurement ID and versions; no paused state, no utilisation score |
| 5.2.6 | Results exposure (trusted direct, untrusted through an authenticated gateway, data storage) | met | Trusted AF direct, untrusted through the NEF with area filtering and coarsening; token authorisation; result store with retention limit |
| 5.2.7 to 5.2.10 | Charging, disaggregation, UE-centric sensing, mobile entity discovery | n/a | Not in the public text available to this review; outside the drone-sensing scope |
| 6.1 | RAN architecture and interfaces | partly | O-RAN dApp over E3 on the DU, O-RAN 7.2x fronthaul input, Triton deployment; no RAN3 sensing interface messages |
| 6.2 | Lower layers (sensing signal design, interference) | partly | Comb reference-signal sensing, BFP fronthaul, self-interference isolation modelled; no sensing-specific signal design or interference management |
| (GR ISC 004) | Security, privacy, trustworthiness | partly | Request authorisation (HMAC-signed tokens, scope, area), sealed SenE-to-SenF reports (AES-256-GCM with replay protection), exclusion zones, retention; no key management, no sustainability metrics |

## ETSI GR ISC 002: channel modelling, measurements and evaluation methodology

| Clause | Topic | Status | How the system meets it, or the gap |
|---|---|---|---|
| 4.3.1 | Gaps of TR 38.901 for sensing (sensing LOS/NLOS, large-scale parameters, target clusters, RCS) | partly | `isac_channel.py`: per-leg LOS probability, path loss and shadow fading (UMa-AV), RCS model 1; no target clusters and rays |
| 5.1 | Use cases, scenarios, frequency bands | met | Drone detection and tracking; UMa-AV TR 38.765 profile at 4 GHz; band study n41, n77, n78, FR3, FR2 (`scripts/band_study.py`) |
| 5.2 | RCS modelling (dependencies, fading, multi-point targets) | met | Two models: 3GPP RCS model 1 (`isac_channel.py`) and a physical multi-part library with material reflectivity, rotors and aspect fluctuation (`targets.py`) |
| 5.3 | Micro-Doppler modelling, link-level evaluation, mode classification | met | Rotor, wing and limb motion in the channel (`targets.py`, `micro_motion.py`), micro-Doppler features and classifiers, rotor flag from per-symbol samples |
| 5.4 | Micro-deformation (breathing, vibration) | n/a | Not a drone-sensing need |
| 5.5 | Rain attenuation | not met | Not modelled; relevant above 6 GHz (FR3 and FR2 bands of the band study) |

## Related 3GPP alignment (Tier 4)

| Item | Where | Status |
|---|---|---|
| TR 38.765 evaluation profile and metrics | `droneisac/tr38765.py`, `scripts/tr38765_scorecard.py`, `docs/TR38765_PROFILE.md` | met, with stated deviations |
| TR 38.901 Rel-19 ISAC target channel (large scale) | `droneisac/isac_channel.py` | partly (no small-scale target channel, no stochastic background) |
| TR 38.765 measurement levels C and D, quantisation per TS 23.032 / TS 38.455 / TS 38.133 units | `droneisac/measurement_levels.py` | met |
| TS 23.137 procedures (request content, gNB selection, modify, Sensing Measurement ID, fulfilment) | `droneisac/sensing_service.py` | met for the procedures listed; message formats are this project's, not the Stage 3 encodings |
| TR 33.777 security and privacy | `droneisac/sensing_security.py` | partly (no key management or Stage 3 security procedures) |

Sources: [ETSI GR ISC 003](https://etsi.org/deliver/etsi_gr/ISC/001_099/003/01.01.01_60/gr_isc003v010101p.pdf),
[ETSI GR ISC 002](https://standards.iteh.ai/catalog/standards/etsi/d2e142f5-8359-4909-ab93-e6fdf135988c/etsi-gr-isc-002-v1-1-1-2025-08),
[ETSI GR ISC 004](https://etsi.org/deliver/etsi_gr/ISC/001_099/004/01.01.01_60/gr_isc004v010101p.pdf).
