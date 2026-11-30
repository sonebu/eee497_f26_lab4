# Plays one dongle of a recording, the way rtl_sdr would: raw bytes I, Q, I, Q, ...
# to its output, at the real sample rate. live_aoa.py --replay FILE starts one of
# these per dongle in place of rtl_sdr, so everything after it is the same.
#
#   python play_iq.py FILE.npz DONGLE

import sys
import time

import numpy as np

import lab4_config as cfg

raw = np.load(sys.argv[1])["raw" + sys.argv[2]]      # uint8, I and Q interleaved
chunk = 32_768                                         # bytes per write, as rtl_sdr
t0 = time.monotonic()
for i in range(0, len(raw) - chunk + 1, chunk):
    while (i + chunk) / 2 > (time.monotonic() - t0) * cfg.FS_RX:
        time.sleep(0.002)                              # not faster than the dongle would be
    sys.stdout.buffer.write(raw[i:i + chunk].tobytes())
    sys.stdout.buffer.flush()
