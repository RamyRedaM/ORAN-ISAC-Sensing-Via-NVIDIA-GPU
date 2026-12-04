"""Generate the HLD / LLD schematics of docs/HLD.md and docs/LLD.md.

    python docs/diagrams/src/diagrams.py            # writes docs/diagrams/*.png

Every link carries its identifier (L1 to L12, as in the LLD interface catalogue),
the interface and the protocol. Style: see schematic.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from schematic import Canvas, use  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
FOOT = "DroneISAC  |  vendor-agnostic O-RAN ISAC reference design  |  github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU"


# =============================================================================== HLD logical architecture
def hld_logical():
    c = Canvas(1800, 1010, "ISAC System Architecture Overview",
               "Sensing Entity at every gNB site, 3GPP TS 23.137 sensing functions in the core")
    # targets and clutter
    c.drone(95, 330)
    c.text(95, 380, "UAV target", fs=13, ha="center")
    c.building(55, 500, 80, 90)
    c.text(95, 610, "static clutter", fs=13, ha="center")
    # radios
    c.box("aru", 330, 240, 150, 90, "Access RU", sub="Tx + Rx, n78", label="gNB site", label_pos="top")
    c.antenna("aru", beams=("tx", "rx"), beam_len=135)
    c.box("sru", 330, 470, 150, 90, "Sensing RU", sub="Rx only, 8 × 4")
    c.antenna("sru", beams=("rx",), beam_len=135)
    c.box("sw", 590, 330, 180, 120, "Fronthaul switch", sub="25/100 GbE, PTP T-BC\nport mirroring")
    c.box("gm", 590, 575, 180, 70, "GNSS + PTP GM", sub="PRTC", style="tim")
    c.box("du", 890, 150, 170, 80, "DU", sub="gNB L1 / L2")
    c.box("e3", 890, 258, 220, 62, "E3 agent / dApp", sub="on DU host (optional)", style="nv", fs=14, sub_fs=11)
    c.box("gpu", 890, 360, 220, 130, "Edge GPU", sub="sensing processor\nStage 1: periodogram\nStage 2: detection",
          style="gpu")
    c.box("cu", 1120, 150, 120, 80, "CU", style="oos")
    c.box("cn", 1300, 150, 300, 80, "5G Core", sub="AMF, UPF, ...", style="oos")
    c.box("senfc", 1300, 300, 200, 95, "SenF-C", sub="authorize, select gNBs,\nlink and beam plan", style="core")
    c.box("senfp", 1300, 455, 200, 95, "SenF-P", sub="fusion, tracking,\nclassification", style="core")
    c.box("nef", 1570, 300, 160, 80, "NEF", sub="exposure", style="core")
    c.box("aft", 1570, 455, 160, 80, "Trusted AF", sub="C-UAS, public safety", style="ext")
    c.box("afu", 1570, 600, 160, 80, "Untrusted AF", sub="third-party service", style="ext")
    # fronthaul and timing
    c.wire([(480, 285), (535, 285), (535, 365), (590, 365)], "L1  O-RAN 7.2x\nCUS-plane, eCPRI", at=(535, 300),
           lab_dx=6, lab_ha="left", arrow="both", fs=11.5)
    c.wire([(480, 515), (535, 515), (535, 415), (590, 415)], "L2  7.2x UL U-plane\nBFP 12 bit",
           at=(538, 472), lab_dx=6, lab_ha="left", arrow="end", fs=11.5)
    c.wire([(680, 330), (680, 190), (890, 190)], "L3  O-RAN 7.2x", at=(785, 190), arrow="both")
    c.wire([(770, 420), (890, 420)], "L4  mirror\neCPRI", at=(830, 445), arrow="end", fs=11.5)
    c.wire([(680, 575), (680, 450)], "L5  PTP G.8275.1\n+ SyncE", kind="sync", at=(688, 535), lab_ha="left", fs=11.5)
    c.wire([(1060, 190), (1120, 190)], "F1", kind="opt", dashed=True, arrow="both", at=(1090, 170))
    c.wire([(1240, 190), (1300, 190)], "NG", kind="opt", dashed=True, arrow="both", at=(1270, 170))
    c.wire([(975, 230), (975, 258)], kind="opt", dashed=True, arrow="end")
    c.wire([(1000, 320), (1000, 360)], "L12  E3, SRS IQ", kind="gpu", dashed=True, at=(1010, 340),
           lab_ha="left", fs=11.5)
    c.text(985, 244, "E3 shared memory", fs=10.5, color="muted")
    # sensing control and reports
    c.wire([(1400, 300), (1400, 230)], "L7  sensing operation\nconfiguration via AMF", kind="ctrl", at=(1408, 265),
           lab_ha="left", fs=11.5)
    c.wire([(1300, 335), (1215, 335), (1215, 395), (1110, 395)], "L8  beam /\ndwell plan", kind="ctrl",
           at=(1208, 362), lab_ha="right", fs=11.5)
    c.wire([(1110, 455), (1215, 455), (1215, 505), (1300, 505)], "L9  sensing\nreports", kind="data",
           at=(1208, 482), lab_ha="right", fs=11.5)
    c.wire([(1400, 395), (1400, 455)], "internal", kind="ctrl", arrow="both", at=(1408, 425), lab_ha="left")
    c.wire([(1500, 340), (1570, 340)], "SEN1", kind="ctrl", arrow="both", at=(1535, 322))
    c.wire([(1500, 495), (1570, 495)], "SEN3", kind="ctrl", arrow="both", at=(1535, 477))
    c.wire([(1730, 340), (1765, 340), (1765, 640), (1730, 640)], "N33", kind="ctrl", arrow="both", at=(1765, 490))
    # notes, parameters, legend
    y = c.bullets(60, 730, [
        (0, "Edge GPU (real time, one 64 ms CPI per link):"),
        (1, "Sync on direct path, clutter map, MTI, range / Doppler / beam FFT"),
        (1, "CA-CFAR, rotor and hover detectors, DoA"),
        (0, "SenF-P (10 Hz results): multistatic fusion, tracking, classification"),
        (0, "Only detections leave the site: about 0.2 Mbit/s per link instead of Gbit/s of IQ"),
    ], fs=15.5, dy=33)
    c.legend(60, 930, [("data", "user / sensing data", False), ("ctrl", "control / service", False),
                          ("sync", "time and frequency", False), ("opt", "standard RAN (out of scope)", True)], horizontal=True,
             step=235, fs=12)
    c.table(1080, 715, [230, 420], [
        ["Parameter", "Value"],
        ["Band", "n78 3.5 GHz (n41, n77, FR3, FR2 roadmap)"],
        ["Bandwidth, SCS", "100 MHz, 30 kHz"],
        ["Sensing signal", "Comb-2 RS, 1 symbol per slot"],
        ["CPI", "128 slots (64 ms)"],
        ["Sensing RU array", "8 × 4, receive only"],
        ["Range, velocity", "1.5 m resolution, ±42.8 m/s"],
    ], row_h=34, fs=13)
    c.footer(FOOT)
    return c


# =============================================================================== LLD site hardware
def lld_site():
    c = Canvas(2170, 1060, "Sensing Site: Hardware and Interfaces",
               "One gNB site, physical view. Link IDs match the LLD interface catalogue")
    c.drone(80, 300)
    c.text(80, 350, "UAV", fs=13, ha="center")
    c.building(40, 470, 80, 90)
    c.group(250, 130, 300, 560, "Antenna mast")
    c.box("aru", 310, 200, 210, 100, "Access RU", sub="O-RAN 7.2x, n78 100 MHz\nTx + Rx, 4T4R to 64T64R", sub_fs=10.5)
    c.antenna("aru", beams=("tx", "rx"), beam_len=120)
    c.box("sru", 310, 455, 210, 130, "Sensing RU", sub="O-RAN 7.2x, Tx disabled\n32 Rx elements (8 × 4)\n2 to 3 m below access RU", sub_fs=10.5)
    c.antenna("sru", beams=("rx",), beam_len=120)
    c.group(600, 130, 640, 790, "Site cabinet")
    c.box("sw", 640, 300, 210, 150, "Fronthaul switch", sub="25 / 100 GbE\nPTP T-BC, SyncE\nport mirroring")
    c.box("gm", 640, 600, 210, 90, "GNSS receiver", sub="PTP grandmaster (PRTC)", style="tim")
    c.gnss(745, 770)
    c.wire([(745, 770), (745, 690)], "GNSS RF, L1/L5", kind="sync", at=(755, 730), lab_ha="left", fs=11.5)
    c.box("du", 940, 180, 270, 100, "DU server", sub="gNB L1 / L2\nGPU L1 or any O-RAN DU")
    c.group(920, 330, 300, 430, "Edge sensing server")
    c.box("nic", 945, 370, 250, 80, "SmartNIC", sub="ConnectX-7 / BlueField-3", style="gpu")
    c.box("gpu", 945, 520, 250, 140, "NVIDIA GPU", sub="Stage 1 + Stage 2\nmin: DGX Spark (GB10)\nrecommended: GH200", style="gpu")
    c.wire([(1070, 450), (1070, 520)], "PCIe Gen5\nGPUDirect RDMA", kind="gpu", arrow="both", at=(1078, 485),
           lab_ha="left", fs=11)
    c.text(945, 720, "Ubuntu 24.04, CUDA 12 / 13, CuPy, DOCA", fs=11.5, color="muted")
    c.group(1290, 130, 230, 790, "Core / regional DC")
    c.box("cn", 1310, 180, 190, 100, "CU / 5G Core", sub="AMF, UPF", style="oos")
    c.box("senfc", 1310, 390, 190, 100, "SenF-C", sub="sensing control", style="core")
    c.box("senfp", 1310, 560, 190, 100, "SenF-P", sub="fusion and tracking", style="core")
    c.box("af", 1310, 790, 190, 80, "NEF / AF", sub="exposure", style="ext")
    # links
    c.wire([(520, 250), (580, 250), (580, 340), (640, 340)], "L1", at=(580, 295), arrow="both")
    c.wire([(520, 525), (580, 525), (580, 410), (640, 410)], "L2", at=(580, 470))
    c.wire([(745, 300), (745, 230), (940, 230)], "L3  100 GbE", at=(850, 230), arrow="both")
    c.wire([(850, 410), (945, 410)], "L4", at=(895, 410))
    c.wire([(745, 600), (745, 450)], "L5", kind="sync", at=(745, 525))
    c.wire([(1210, 230), (1310, 230)], "L6", kind="opt", dashed=True, arrow="both", at=(1260, 230))
    c.wire([(1405, 390), (1405, 280)], "L7", kind="ctrl", at=(1405, 335))
    c.wire([(1310, 440), (1255, 440), (1255, 560), (1195, 560)], "L8", kind="ctrl", at=(1255, 500))
    c.wire([(1195, 610), (1310, 610)], "L9", at=(1255, 610))
    c.wire([(1405, 660), (1405, 790)], "L10", kind="ctrl", arrow="both", at=(1405, 725))
    c.wire([(1150, 280), (1150, 370)], "L12  E3 (opt.)", kind="gpu", dashed=True, at=(1158, 325), lab_ha="left",
           fs=11.5)
    c.table(1555, 130, [58, 315, 222], [
        ["Link", "Interface / protocol", "Medium, rate"],
        ["L1", "O-RAN 7.2x CUS + M-plane, eCPRI", "25 GbE, 10-100 Gbit/s"],
        ["L2", "7.2x UL U-plane, C/M-plane, Tx off", "25 GbE, ~2.6 Gbit/s"],
        ["L3", "O-RAN 7.2x aggregated", "100 GbE"],
        ["L4", "Port mirror of L2, eCPRI", "100 GbE to SmartNIC"],
        ["L5", "PTP ITU-T G.8275.1 + SyncE", "T-BC class C, < 50 ns"],
        ["L6", "F1 (DU-CU), NG (CU-5GC)", "IP backhaul"],
        ["L7", "Sensing config, TS 23.137 via AMF", "event driven, kbit/s"],
        ["L8", "Beam / dwell plan, JSON", "IP, ~20 kbit/s"],
        ["L9", "Sensing data reports, JSON", "IP, ~0.2 Mbit/s per link"],
        ["L10", "SEN1, N33, SEN3 exposure", "~0.15 Mbit/s per session"],
        ["L11", "Inter-site: common GNSS/PTP time", "no data"],
        ["L12", "E3 shared memory, SRS IQ (opt.)", "~1 Gbit/s per cell"],
    ], row_h=44, fs=12, head_fs=13.5)
    c.bullets(1555, 735, [
        (0, "Sensing RU: Tx-Rx isolation 95 dB or more"),
        (0, "12-bit BFP on sensing streams (9 bit fails bistatic)"),
        (0, "Bistatic links: < 50 ns before direct-path correction"),
        (0, "Raw IQ stays on site; only reports cross L9"),
    ], fs=14, dy=31)
    c.legend(40, 975, [("data", "user / sensing data", False), ("ctrl", "control / service", False),
                       ("sync", "time and frequency", False), ("gpu", "GPU / NVIDIA Aerial path", True),
                       ("opt", "standard RAN (out of scope)", True)], horizontal=True, step=250)
    c.footer(FOOT)
    return c


# =============================================================================== HLD system context
def hld_context():
    c = Canvas(1800, 700, "System Context", "Who talks to whom, over which interface")
    c.drone(120, 300)
    c.text(120, 352, "UAV target\n(no UE on board)", fs=13, ha="center")
    c.group(300, 150, 560, 380, "gNB site = Sensing Entity (SenE)")
    c.box("aru", 375, 195, 215, 90, "Access RU + DU/CU", sub="normal 5G service")
    c.antenna("aru", beams=("tx",), beam_len=90)
    c.box("sru", 380, 395, 190, 90, "Sensing RU", sub="receive only")
    c.antenna("sru", beams=("rx",), beam_len=90)
    c.box("gpu", 640, 395, 190, 90, "Edge GPU", sub="Stage 1 + 2", style="gpu")
    c.box("senf", 960, 270, 230, 110, "SenF-C + SenF-P", sub="3GPP TS 23.137\ncontrol, fusion, tracking", style="core")
    c.box("nef", 1290, 160, 170, 80, "NEF", sub="exposure", style="core")
    c.box("aft", 1560, 300, 200, 80, "Trusted AF", sub="C-UAS, public safety", style="ext")
    c.box("afu", 1560, 160, 200, 80, "Untrusted AF", sub="third-party service", style="ext")
    c.box("ue", 640, 195, 190, 90, "UEs", sub="phones, CPE, FWA", style="ext")
    c.wire([(590, 240), (675, 240)], "Uu", kind="opt", arrow="both", at=(632, 222))
    c.wire([(150, 285), (275, 240)], "downlink + sensing RS", kind="air", dashed=True, arrow="start", at=(190, 232),
           fs=11.5)
    c.wire([(150, 315), (275, 440)], "echo", kind="air", dashed=True, arrow="end", at=(212, 395), fs=11.5)
    c.wire([(570, 440), (640, 440)], "L4", at=(605, 422), fs=11.5)
    c.wire([(830, 440), (900, 440), (900, 350), (960, 350)], "L9  reports", at=(905, 400), lab_ha="left", fs=11.5)
    c.wire([(1075, 270), (1075, 125), (475, 125), (475, 195)], "L7  sensing operation configuration (via AMF)",
           kind="ctrl", at=(775, 125))
    c.wire([(1190, 300), (1240, 300), (1240, 200), (1290, 200)], "SEN1", kind="ctrl", arrow="both", at=(1240, 250))
    c.wire([(1460, 200), (1560, 200)], "N33", kind="ctrl", arrow="both", at=(1510, 182))
    c.wire([(1190, 340), (1560, 340)], "SEN3", kind="ctrl", arrow="both", at=(1380, 322))
    c.legend(40, 620, [("air", "radio path", True), ("data", "sensing data", False), ("ctrl", "control / service", False),
                       ("opt", "normal 5G service", False)], horizontal=True, step=240)
    c.footer(FOOT)
    return c


# =============================================================================== HLD deployment
def hld_deployment():
    c = Canvas(1800, 1010, "Multistatic Deployment View",
               "Site C illuminates; the sensing RUs of sites A, B and C receive; common GNSS/PTP time")
    dx, dy = 900, 170
    c.drone(dx, dy, s=30)
    c.text(dx + 42, dy, "UAV", fs=14, weight="bold")
    sites = [("A", 110), ("C", 690), ("B", 1270)]
    for name, x in sites:
        c.group(x, 300, 420, 360, f"Site {name}" + ("  (illuminator)" if name == "C" else ""))
        c.box(f"s{name}", x + 230, 340, 170, 90, "Sensing RU", sub="Rx only, 8 × 4")
        c.box(f"g{name}", x + 230, 480, 170, 90, "Edge GPU", sub="Stage 1 + 2", style="gpu")
        c.box(f"t{name}", x + 20, 480, 160, 90, "PTP T-BC", sub="GNSS, G.8275.1", style="tim", fs=14)
        c.wire([(x + 315, 430), (x + 315, 480)], "L4", at=(x + 323, 455), lab_ha="left", fs=11.5)
        c.wire([(x + 180, 525), (x + 230, 525)], "L5", kind="sync", at=(x + 205, 507), fs=11.5)
    c.box("aruC", 710, 340, 170, 90, "Access RU", sub="DL + sensing RS")
    # radio paths
    c.wire([(795, 340), (dx - 12, dy + 22)], "illumination", kind="air", dashed=True, at=(820, 265), lab_ha="right",
           fs=12)
    c.wire([(dx + 10, dy + 25), (1005, 340)], "monostatic\necho", kind="air", dashed=True, at=(985, 265),
           lab_ha="left", fs=12)
    c.wire([(dx - 25, dy + 10), (425, 340)], "bistatic echo", kind="air", dashed=True, at=(600, 240), fs=12)
    c.wire([(dx + 25, dy + 10), (1585, 340)], "bistatic echo", kind="air", dashed=True, at=(1240, 240), fs=12)
    c.wire([(710, 385), (510, 385)], "direct path (LoS)\nsync reference", kind="air", dashed=True, at=(605, 385),
           fs=11)
    c.text(1290, 630, "direct path from C used the same way", fs=10.5, color="air", ha="left")
    # transport
    c.box("senfc", 520, 820, 280, 85, "SenF-C", sub="link, beam and dwell plan", style="core")
    c.box("senfp", 1000, 820, 280, 85, "SenF-P", sub="fusion and tracking", style="core")
    for name, x in sites:
        c.wire([(x + 365, 570), (x + 365, 720)], kind="data", arrow="none")
        c.wire([(x + 265, 720 + 40), (x + 265, 570)], kind="ctrl", arrow="end")
    c.wire([(1635, 720), (1140, 720), (1140, 820)], "L9  sensing data reports (IP backhaul)", kind="data",
           at=(1400, 702), fs=12)
    c.wire([(475, 720), (1140, 720)], kind="data", arrow="none")
    c.wire([(660, 820), (660, 760), (375, 760)], kind="ctrl", arrow="none")
    c.wire([(660, 760), (1535, 760)], "L8  beam / dwell plan", kind="ctrl", arrow="none", at=(860, 778), fs=12)
    c.wire([(800, 862), (1000, 862)], "internal", kind="ctrl", arrow="both", at=(900, 844))
    c.legend(40, 955, [("air", "radio path (n78)", True), ("data", "sensing data", False),
                       ("ctrl", "control", False), ("sync", "time", False)], horizontal=True, step=240)
    c.footer(FOOT)
    return c


# =============================================================================== HLD NVIDIA Aerial interoperability
def hld_nvidia():
    c = Canvas(1800, 860, "Data Sources and NVIDIA Aerial Interoperability",
               "All sources feed the same sensing chains and the same KPIs")
    rows = [("fh", "O-RAN 7.2x fronthaul tap", "sensing RU, any vendor", "ran", 170),
            ("sim", "DroneISAC simulator", "targets, clutter, impairments", "gpu", 300),
            ("trace", "E3 replay trace (.trace)", "aerial-isac-srs-iq dataset\nor exported simulation", "nv", 440),
            ("e3", "NVIDIA Aerial E3 agent", "live SRS IQ from cuPHY", "nv", 590)]
    for k, t, s, st, y in rows:
        c.box(k, 60, y, 270, 95, t, sub=s, style=st, fs=15)
    c.box("dl", 700, 210, 330, 110, "Downlink chain (M1, M2)", sub="processing.periodogram\nprocessing.spatial_detect",
          style="gpu")
    c.box("ul", 700, 500, 330, 110, "Uplink SRS chain (M3)", sub="srs_sensing.detect_cpis\nband stop, null, CFAR, DoA",
          style="gpu")
    c.box("fus", 1180, 210, 260, 110, "SenF-P", sub="fusion and tracking", style="core")
    c.box("met", 1180, 500, 260, 110, "metrics", sub="score_tracks, score_detections\nSDK-aligned KPIs", style="core")
    c.box("sdk", 1520, 500, 240, 110, "aerial-isac-sdk", sub="detect-measured, track\n(reference baseline)",
          style="nv")
    c.wire([(330, 217), (560, 217), (560, 240), (700, 240)], "L4  7.2x eCPRI U-plane", at=(445, 199), fs=12)
    c.wire([(330, 347), (560, 347), (560, 290), (700, 290)], "CuPy / NumPy arrays", at=(445, 329), fs=12)
    c.wire([(200, 395), (200, 440)], "e3trace.write_trace  (E3RT v1.2)", kind="gpu", at=(210, 418), lab_ha="left",
           fs=12)
    c.wire([(330, 487), (560, 487), (560, 530), (700, 530)], "E3Trace.read_csi (file)", kind="gpu", at=(445, 469),
           fs=12)
    c.wire([(330, 637), (560, 637), (560, 580), (700, 580)], "L12  E3 shared memory", kind="gpu", dashed=True,
           at=(445, 619), fs=12)
    c.wire([(1030, 265), (1180, 265)], "L9  reports (JSON)", at=(1105, 247), fs=12)
    c.wire([(1030, 555), (1180, 555)], "detections", at=(1105, 537), fs=12)
    c.wire([(1310, 320), (1310, 500)], "tracks", at=(1318, 410), lab_ha="left", fs=12)
    c.wire([(1520, 555), (1440, 555)], "same\nKPIs", kind="gpu", dashed=True, at=(1480, 520), fs=11.5)
    c.wire([(60, 487), (30, 487), (30, 760), (1640, 760), (1640, 610)], "same trace files (CC BY 4.0 dataset)",
           kind="gpu", dashed=True, at=(1000, 760), fs=12)
    c.legend(40, 810, [("data", "sensing data", False), ("gpu", "NVIDIA Aerial format / tool", False),
                       ("ctrl", "control", False)], horizontal=True, step=300)
    c.footer(FOOT)
    return c


# =============================================================================== LLD downlink GPU pipeline
def lld_gpu():
    c = Canvas(1900, 760, "Downlink GPU Pipeline (per link, per 64 ms CPI)",
               "Array shapes on the wires, CUDA library per stage in the boxes")
    top = [("in", "Ingest", "SmartNIC to GPU\nDOCA GPUNetIO"), ("bfp", "BFP decode + LS", "elementwise kernel"),
           ("sync", "Bistatic sync", "timing ±800 ns, CFO"), ("cm", "Clutter map", "per Tx beam"),
           ("mti", "MTI / band stop", "+ Hann windows")]
    bot = [("rfft", "Range IFFT", "cuFFT batched C2C"), ("dfft", "Doppler FFT", "cuFFT batched"),
           ("bfft", "Beam FFT 8 × 4", "cuFFT 2D"), ("det", "CFAR + rotor + hover", "cupyx ndimage"),
           ("doa", "DoA + merge", "parabolic refine")]
    x0, w, gap = 110, 230, 125
    for i, (k, t, s) in enumerate(top):
        c.box(k, x0 + i * (w + gap), 180, w, 95, t, sub=s, style="ran" if i == 0 else "gpu", fs=15)
    for i, (k, t, s) in enumerate(bot):
        c.box(k, x0 + (4 - i) * (w + gap), 400, w, 95, t, sub=s, style="gpu", fs=15)
    lab_top = ["eCPRI 7.2x\nU-plane", "32×128×1638\ncomplex64", "aligned H", "H − clutter"]
    for i, lab in enumerate(lab_top):
        xa = x0 + i * (w + gap) + w
        c.wire([(xa, 227), (xa + gap, 227)], lab, at=(xa + gap / 2, 197), fs=11)
    xr = x0 + 4 * (w + gap) + w
    c.wire([(xr - w / 2, 275), (xr - w / 2, 400)], "windowed H", at=(xr - w / 2 + 8, 338), lab_ha="left", fs=11)
    lab_bot = ["32×128×1640", "32×128×1640", "beams ×\nDoppler × range"]
    for i, lab in enumerate(lab_bot):
        xa = x0 + (4 - i) * (w + gap)
        c.wire([(xa, 447), (xa - gap, 447)], lab, at=(xa - gap / 2, 417), fs=11)
    xb = x0 + w
    c.wire([(x0 + (w + gap), 447), (xb, 447)], "detections", at=(xb + gap / 2, 425), fs=11)
    c.box("rep", 110, 590, 230, 80, "Sensing data report", sub="to SenF-P", style="core", fs=15)
    c.wire([(225, 495), (225, 590)], "L9  JSON, ~0.2 Mbit/s", at=(233, 543), lab_ha="left", fs=11.5)
    c.table(560, 560, [330, 330, 330], [
        ["Budget", "CPU reference", "GPU target"],
        ["Time per link and CPI", "about 0.9 s", "< 20 ms (3 links per GPU)"],
        ["Input rate (L4)", "~2.6 Gbit/s per sensing RU", "GPUDirect RDMA, zero copy"],
        ["Optimisation backlog", "n/a", "CUDA Graphs, 1 stream per link"],
    ], row_h=36, fs=13)
    c.footer(FOOT)
    return c


# =============================================================================== LLD uplink SRS pipeline
def lld_srs():
    c = Canvas(2020, 640, "Uplink SRS Pipeline (mode M3)", "UE-transmitted SRS heard by an ordinary gNB array")
    st = [("tr", "E3 slot record", "header + UE metrics\nIQ 4 × 6 × 3276 fp16", "nv"),
          ("ls", "Despread SRS", "TS 38.211 ZC, comb 2", "gpu"),
          ("al", "Direct-path align", "TA + phase,\nper receive chain", "gpu"),
          ("bs", "Doppler band stop", "±0.78 Hz", "gpu"),
          ("sn", "Spatial null", "rank 1", "gpu"),
          ("rd", "Range-Doppler", "delay IFFT, Doppler FFT", "gpu"),
          ("cf", "CA-CFAR + DoA", "Pfa 1e-10, grouping", "gpu")]
    x0, w, gap = 40, 200, 88
    for i, (k, t, s, sty) in enumerate(st):
        c.box(k, x0 + i * (w + gap), 200, w, 105, t, sub=s, style=sty, fs=14.5, sub_fs=11)
    labs = ["E3RT v1.2\nor E3", "A × slots\n× 1632", "aligned", "− static\nband", "nulled", "power\nmap"]
    for i, lab in enumerate(labs):
        xa = x0 + i * (w + gap) + w
        c.wire([(xa, 252), (xa + gap, 252)], lab, at=(xa + gap / 2, 222), fs=11)
    c.box("out", x0 + 6 * (w + gap), 420, w, 80, "Detections", sub="excess path, rate, azimuth", style="core", fs=14.5,
          sub_fs=11)
    c.wire([(x0 + 6 * (w + gap) + w / 2, 305), (x0 + 6 * (w + gap) + w / 2, 420)])
    c.table(40, 430, [380, 260, 260], [
        ["Setting (synthetic, 0.1 Hz/√s drift)", "Detection probability", "False alarms per CPI"],
        ["B  mean removal", "1.00", "10.6"],
        ["C  band stop + null (SDK setting)", "1.00", "10.3"],
        ["D  C + per-chain alignment", "1.00", "0.0"],
    ], row_h=34, fs=13)
    c.footer(FOOT)
    return c


if __name__ == "__main__":
    files = {"hld_context": "hld-system-context", "hld_logical": "hld-logical-architecture",
             "hld_deployment": "hld-deployment", "hld_nvidia": "hld-nvidia-integration",
             "lld_site": "lld-site-hardware", "lld_gpu": "lld-gpu-pipeline", "lld_srs": "lld-srs-pipeline"}
    for theme, suffix in (("light", ""), ("dark", "-dark")):
        use(theme)
        for name in sys.argv[1:] or files:
            globals()[name]().save(OUT / f"{files[name]}{suffix}.png")
            print("wrote", files[name] + suffix)
