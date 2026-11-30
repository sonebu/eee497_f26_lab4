# Lab 4: the direction of the target, live.
#
#   python live_aoa.py scan                  the tones each dongle sees, and the beacon's B
#   python live_aoa.py live --beacon-hz B    the live window
#   python live_aoa.py live --replay FILE    the same, from a recording, with no dongles
#
#   --dongles 0,1      rtl_sdr device indices, dongle 0 first
#   --gain 30          a lower dongle gain, if scan shows clip above 0.1 %
#   --rtl-sdr PATH     where rtl_sdr (rtl_sdr.exe) is, if it is not found
#
# live calls snapshot() from aoa_student.py on every frame (5 a second), and
# angle_spectrum() on the last K snapshots.

import argparse
import importlib.util
import sys
import time

import numpy as np

import lab4_config as cfg
import rtl_stream

THETA = np.linspace(-90, 90, 361)      # the angles handed to angle_spectrum(), degrees
K = 10                                  # snapshots in one angle spectrum


def open_dongles(args):
    dongles = [rtl_stream.Dongle(d, args.gain) for d in args.dongles]
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5:
        if all(d.count > d.fs for d in dongles):
            return dongles
        time.sleep(0.1)
    for d in dongles:
        if d.count <= d.fs:
            print(f"dongle {d.device}: no samples. rtl_sdr said:", *d.log, sep="\n    ")
    for d in dongles:
        d.stop()
    sys.exit(1)


def scan(args):
    dongles = open_dongles(args)
    n = cfg.FS_RX // 4
    f = np.fft.fftfreq(n, 1 / cfg.FS_RX)
    near = np.abs(f - cfg.BEACON_RX_HZ) < 40_000
    print(f"Tones within 40 kHz of {cfg.BEACON_RX_HZ} Hz, strongest first. Ctrl-C to stop.\n")
    try:
        while True:
            time.sleep(1)
            for d in dongles:
                x = d.get(d.count - n, n)
                p = np.abs(np.fft.fft(x * np.hanning(n))) ** 2
                db = 10 * np.log10(p / np.median(p))
                tones = []                       # up to 4 peaks over 20 dB, 300 Hz apart
                for k in np.argsort(np.where(near, db, 0))[::-1]:
                    if db[k] < 20 or len(tones) == 4:
                        break
                    if all(abs(f[k] - hz) > 300 for hz, _ in tones):
                        tones.append((rtl_stream.tone_peak(x, cfg.FS_RX, f[k], 150)[0], db[k]))
                print(f"dongle {d.device}: " + "   ".join(f"{hz:8.0f} Hz {lvl:3.0f} dB" for hz, lvl in tones)
                      + f"   clip {100 * d.clipped / d.received:.3f} %")
                pairs = [(lo, hi) for lo, _ in tones for hi, _ in tones if 0.5 < (hi - lo) / cfg.GAP_HZ < 1.5]
                if pairs:
                    lo, hi = pairs[0]
                    print(f"    beacon B = {lo:.0f} Hz, target {hi - lo:.0f} Hz above it")
            print()
    except KeyboardInterrupt:
        pass
    finally:
        for d in dongles:
            d.stop()


def angle_from_step(step_rad, frame):
    """Lecture 8: neighbours d apart see a phase step 2 pi (d / lambda) sin(theta)."""
    s = step_rad * frame.wavelength_m / (2 * np.pi * frame.spacing_m)
    return np.degrees(np.arcsin(np.clip(s, -1, 1)))


def live(args):
    import matplotlib.pyplot as plt

    sol = load(args.solution)
    dongles = open_dongles(args)
    trackers = [rtl_stream.ChirpTracker(d, args.beacon_hz) for d in dongles]

    fig, (ax_f, ax_t, ax_p) = plt.subplots(3, 1, figsize=(9, 9), constrained_layout=True)
    spec = [ax_f.plot([], [], lw=0.8, label=f"dongle {d.device}")[0] for d in dongles]
    ax_f.set(xlim=(-1.5, cfg.GAP_HZ / 1e3 + 1.5), ylim=(-10, 90), xlabel="kHz from the beacon", ylabel="dB over median")
    ax_f.legend(loc="upper right", fontsize=8)
    dots, = ax_t.plot([], [], ".", ms=3, label="from the phase step")
    line, = ax_t.plot([], [], "-", color="C3", label="angle spectrum peak")
    ax_t.set(xlim=(0, 60), ylim=(-90, 90), xlabel="seconds", ylabel="angle, deg")
    ax_t.legend(loc="upper right", fontsize=8)
    curve, = ax_p.plot([], [])
    mark = ax_p.axvline(0, color="C3")
    ax_p.set(xlim=(-90, 90), ylim=(-30, 1), ylabel="angle spectrum, dB",
             xlabel="degrees from the beacon's direction (positive toward dongle 1)")

    snaps, steps, peaks = [], [], []     # the last K snapshots; (seconds, angle) of every frame
    t0 = t_last = time.monotonic()
    try:
        while plt.fignum_exists(fig.number):
            for tr in trackers:
                tr.step()
            new = rtl_stream.frames(trackers)
            for fr in new:
                t_last = time.monotonic()
                # ---------------- your two functions are called here ----------------
                # snapshot(): one complex number per dongle, from this frame.
                s = np.asarray(sol.snapshot(fr))
                # The phase of dongle 1 against dongle 0, turned into an angle (the dots).
                steps.append((fr.t - t0, angle_from_step(np.angle(s[1] * np.conj(s[0])), fr)))
                # angle_spectrum(): on the last K snapshots, one value per angle in THETA.
                snaps = (snaps + [s])[-K:]
                if len(snaps) < K:
                    continue
                p = np.asarray(sol.angle_spectrum(np.array(snaps), THETA, fr), float)
                # Its peak is the angle (the line, and the marker in the bottom plot).
                # ---------------------------------------------------------------------
                peaks.append((fr.t - t0, THETA[np.argmax(p)]))
                curve.set_data(THETA, 10 * np.log10(p / p.max()))
                mark.set_xdata([peaks[-1][1]] * 2)
                ax_p.set_title(f"peak {peaks[-1][1]:+.0f} deg")
            if new:
                fr = new[-1]
                for m, x in enumerate(fr.blocks):
                    f = np.fft.fftshift(np.fft.fftfreq(len(x), 1 / fr.fs)) - fr.beacon_hz[m]
                    p = np.fft.fftshift(np.abs(np.fft.fft(x * np.hanning(len(x)))) ** 2)
                    keep = (f > -1500) & (f < cfg.GAP_HZ + 1500)
                    spec[m].set_data(f[keep] / 1e3, 10 * np.log10(p[keep] / np.median(p)))
                if steps:
                    dots.set_data(*zip(*steps[-300:]))       # the last 60 s
                if peaks:
                    line.set_data(*zip(*peaks[-300:]))
                now = fr.t - t0
                ax_t.set_xlim(max(0, now - 60), max(60, now))
                ax_f.set_title("receiving")
            elif time.monotonic() - t_last > 3:          # no frames: say why
                ax_f.set_title(" | ".join(f"dongle {d.device}: " + (tr.status if d.alive() else "stopped")
                                          for d, tr in zip(dongles, trackers)))
            plt.pause(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for d in dongles:
            d.stop()


def load(path):
    """aoa_student.py, or another file with the same two functions (--solution)."""
    spec = importlib.util.spec_from_file_location("solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "live"])
    ap.add_argument("--beacon-hz", type=float, default=cfg.BEACON_RX_HZ, help="the B that scan prints")
    ap.add_argument("--dongles", default="0,1")
    ap.add_argument("--gain", type=float, default=cfg.RTL_GAIN_DB)
    ap.add_argument("--rtl-sdr", help="path of rtl_sdr (rtl_sdr.exe)")
    ap.add_argument("--replay", help="a recording (.npz) in place of the dongles")
    ap.add_argument("--solution", default="aoa_student.py")
    args = ap.parse_args()
    args.dongles = args.dongles.split(",")
    if args.rtl_sdr:
        cfg.RTL_SDR = args.rtl_sdr
    if args.replay:
        cfg.REPLAY = args.replay
        if args.beacon_hz == cfg.BEACON_RX_HZ:          # not given: the recording has it
            args.beacon_hz = float(np.mean(np.load(args.replay)["beacon_hz"]))
    if args.mode == "scan":
        scan(args)
    else:
        live(args)


if __name__ == "__main__":
    main()
