# Live samples from the dongles, cut into blocks that start at the same moment
# on every dongle. live_aoa.py uses it; you do not have to change it.
#
# Dongle        One rtl_sdr process per dongle. Its output is read through a
#               pipe into a ring buffer. Every sample has a running index.
# ChirpTracker  Every PERIOD_S the beacon sends a short chirp, then its tone.
#               A matched filter (Lecture 7) finds the chirp on one dongle:
#               first anywhere in half a second, then only near the place
#               where the next one is due. A block starts BLOCK_DELAY_S after
#               each chirp.
# frames()      The dongles do not share a clock or a start time, so index 1000
#               is a different moment on each of them. The same chirp is paired
#               across dongles by the time it reached the laptop (good to a few
#               ms, against 200 ms between chirps).
#
# Samples lost on USB make the gap between two chirps shorter than the period.
# The block before such a gap is not used.

import collections
import os
import subprocess
import sys
import threading
import time

import numpy as np

import lab4_config as cfg


def tone_peak(x, fs, center_hz, half_hz):
    """Frequency of the strongest tone within +-half_hz of center_hz (Hann and
    the three-bin parabola of Lecture 6), and its level in dB over the median bin."""
    p = np.abs(np.fft.fft(x * np.hanning(len(x)))) ** 2
    f = np.fft.fftfreq(len(x), 1 / fs)
    band = np.flatnonzero(np.abs(f - center_hz) < half_hz)
    k = band[np.argmax(p[band])]
    a, b, c = np.log(p[[k - 1, k, (k + 1) % len(x)]])
    shift = 0.5 * (a - c) / (a - 2 * b + c)
    return f[k] + shift * fs / len(x), 10 * np.log10(p[k] / np.median(p))


class Dongle:
    def __init__(self, device, gain_db):
        self.device = device
        self.fs = cfg.FS_RX
        self.n_ring = 4 * self.fs                       # the last 4 s
        self.ring = np.zeros(2 * self.n_ring, np.uint8)  # I, Q, I, Q, ... as rtl_sdr writes them
        self.count = 0                                   # samples received so far
        self.t_first = float("inf")                      # laptop time of sample 0
        self.clipped = self.received = 0
        self.log = collections.deque(maxlen=20)          # what rtl_sdr prints
        cmd = [cfg.RTL_SDR, "-d", device, "-f", str(cfg.RTL_CENTER_HZ),
               "-s", str(self.fs), "-g", str(gain_db), "-"]
        if cfg.REPLAY:                                  # a recording, played by play_iq.py
            here = os.path.dirname(os.path.abspath(__file__))
            cmd = [sys.executable, os.path.join(here, "play_iq.py"), cfg.REPLAY, device]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        except OSError as e:
            raise SystemExit(f"could not start {cfg.RTL_SDR} ({e}). Give its path with --rtl-sdr.")
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=lambda: [self.log.append(line.decode(errors="replace").strip())
                                         for line in self.proc.stderr], daemon=True).start()

    def _read(self):
        text_mode = os.name == "nt" and not cfg.REPLAY
        cr = odd = b""
        while True:
            chunk = os.read(self.proc.stdout.fileno(), 1 << 16)
            if not chunk:
                return
            t = time.monotonic()
            if text_mode:
                # rtl_sdr.exe leaves its output in text mode, so Windows writes every
                # byte 10 as the two bytes 13, 10. Take the 13s out again. A 10
                # without its 13 means this rtl_sdr.exe writes binary after all.
                chunk, cr = cr + chunk, b""
                if chunk.count(b"\n") > chunk.count(b"\r\n"):
                    text_mode = False
                else:
                    if chunk.endswith(b"\r"):
                        chunk, cr = chunk[:-1], b"\r"
                    chunk = chunk.replace(b"\r\n", b"\n")
            chunk, odd = odd + chunk, b""
            if len(chunk) % 2:                          # keep I and Q together
                chunk, odd = chunk[:-1], chunk[-1:]
            self._push(np.frombuffer(chunk, np.uint8), t)

    def _push(self, a, t):
        i = 2 * (self.count % self.n_ring)
        k = min(len(a), len(self.ring) - i)
        self.ring[i:i + k] = a[:k]
        self.ring[:len(a) - k] = a[k:]
        self.clipped += np.count_nonzero((a == 0) | (a == 255))
        self.received += len(a)
        self.count += len(a) // 2
        self.t_first = min(self.t_first, t - self.count / self.fs)   # data arrives late, never early

    def get(self, start, n):
        """n complex samples from index start, or None if they are not in the ring."""
        if start < self.count - self.n_ring + self.fs // 4 or start < 0 or start + n > self.count:
            return None
        i = 2 * (start % self.n_ring)
        raw = np.take(self.ring, np.arange(i, i + 2 * n), mode="wrap").astype(np.float32) - 127.5
        return (raw[0::2] + 1j * raw[1::2]) / 127.5

    def alive(self):
        return self.proc.poll() is None

    def stop(self):
        self.proc.terminate()


class ChirpTracker:
    def __init__(self, dongle, beacon_hz):
        self.d = dongle
        self.fs = dongle.fs
        self.beacon_hz = float(beacon_hz)
        self.period = cfg.PERIOD_S * self.fs            # samples between chirps, measured below
        self.intervals = collections.deque(maxlen=10)
        t = np.arange(int(cfg.CHIRP_S * self.fs)) / self.fs
        self.chirp = np.exp(2j * np.pi * (-cfg.CHIRP_HALF_BW * t + 0.5 * cfg.CHIRP_RATE * t * t))
        self.last = None                                # index of the last chirp
        self.found = False                              # was it found, or only guessed
        self.misses = 0
        self.tried = -self.fs
        self.ready = collections.deque(maxlen=20)       # (laptop time, block, beacon_hz)
        self.status = "searching for the beacon"

    def find(self, x):
        """The matched filter: where the chirp is in x, and how far its peak stands over the median."""
        x = x * np.exp(-2j * np.pi * self.beacon_hz * np.arange(len(x)) / self.fs)   # beacon to 0 Hz
        X = np.fft.fft(x)
        X[np.abs(np.fft.fftfreq(len(x), 1 / self.fs)) < cfg.GAP_HZ + 2000] = 0       # both tones out
        r = np.abs(np.fft.ifft(X * np.conj(np.fft.fft(self.chirp, len(x)))))
        r = r[:len(x) - len(self.chirp)]                # past here the circular correlation wraps
        k = int(np.argmax(r))
        return k, r[k] / np.median(r)

    def step(self):
        if self.last is None:
            self._search()
        else:
            self._track()

    def _search(self):
        n = int(2.5 * self.period)
        if self.d.count - self.tried < self.fs // 2 or self.d.count < n:
            return
        self.tried = self.d.count
        start = self.d.count - n
        x = self.d.get(start, n)
        f, level = tone_peak(x, self.fs, self.beacon_hz, 0.4 * cfg.GAP_HZ)
        if level < 15:
            self.status = f"no beacon tone within {0.4 * cfg.GAP_HZ:.0f} Hz of {self.beacon_hz:.0f} Hz"
            return
        self.beacon_hz = f
        k, height = self.find(x)
        if height < 8:
            self.status = f"beacon at {f:.0f} Hz but no chirp"
            return
        self.last, self.found, self.misses, self.status = start + k, True, 0, "locked"

    def _track(self):
        win = int(0.005 * self.fs)
        while self.last is not None:
            due = self.last + int(round(self.period))
            if due + win + len(self.chirp) > self.d.count:
                return                                  # not received yet
            x = self.d.get(due - win, 2 * win + len(self.chirp))
            if x is None:
                self.last, self.status = None, "fell behind the stream, searching"
                return
            k, height = self.find(x)
            if height < 8:
                self.misses += 1
                self.last, self.found = due, False      # a guess; look again one period later
                if self.misses >= 3:
                    self.last, self.status = None, "lost the chirp, searching"
                continue
            p = due - win + k
            interval = p - self.last
            if self.found and abs(interval - self.period) < (3 if len(self.intervals) >= 5 else 50):
                self.intervals.append(interval)
                self.period = float(np.median(self.intervals))
                if len(self.intervals) > 5:
                    self._cut(self.last)                # nothing was lost between the two chirps
            self.last, self.found, self.misses = p, True, 0

    def _cut(self, chirp_index):
        start = chirp_index + int(cfg.BLOCK_DELAY_S * self.fs)
        x = self.d.get(start, cfg.BLOCK_N)
        if x is None:
            return
        f, level = tone_peak(x, self.fs, self.beacon_hz, 300)
        if level > 15:
            self.beacon_hz = f
        self.ready.append((self.d.t_first + start / self.fs, x, self.beacon_hz))


class Frame:
    """What snapshot() receives: one block per dongle, all starting at the same moment."""

    def __init__(self, heads):
        self.t = heads[0][0]
        self.blocks = [h[1] for h in heads]
        self.beacon_hz = np.array([h[2] for h in heads])
        self.fs = cfg.FS_RX
        self.gap_hz = cfg.GAP_HZ
        self.spacing_m = cfg.SPACING_M
        self.wavelength_m = cfg.C / (cfg.RTL_CENTER_HZ + np.mean(self.beacon_hz) + cfg.GAP_HZ)


def frames(trackers):
    """New frames: the same chirp on every dongle, paired by laptop time."""
    out = []
    while all(tr.ready for tr in trackers):
        times = [tr.ready[0][0] for tr in trackers]
        if max(times) - min(times) < 0.4 * cfg.PERIOD_S:
            out.append(Frame([tr.ready.popleft() for tr in trackers]))
        else:
            trackers[int(np.argmin(times))].ready.popleft()   # its partner was lost
    return out
