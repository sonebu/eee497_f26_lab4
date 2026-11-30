# Settings for live_aoa.py and rtl_stream.py.

import os
import shutil

C = 299_792_458.0

RTL_CENTER_HZ = 868_000_000   # the dongles tune here
FS_RX = 1_024_000             # samples per second
RTL_GAIN_DB = 40.0            # lower it with --gain if scan shows clip above 0.1 %

BEACON_RX_HZ = 150_000        # the beacon lands near here, at baseband; scan measures it
GAP_HZ = 3_000                # the target is about this far above the beacon

PERIOD_S = 0.2                # every PERIOD_S the beacon sends a chirp, then its steady tone
CHIRP_S = 0.002               # the chirp lasts this long
CHIRP_HALF_BW = 100_000       # and sweeps from -100 kHz to +100 kHz around the beacon
CHIRP_RATE = 2 * CHIRP_HALF_BW / CHIRP_S

BLOCK_DELAY_S = 0.003         # a block starts this long after its chirp starts
BLOCK_N = 131_072             # and is this many samples long (128 ms)

SPACING_M = 0.17              # distance between the two antennas

# The rtl_sdr program. --rtl-sdr PATH overrides this.
RTL_SDR = "/usr/bin/rtl_sdr" if os.path.exists("/usr/bin/rtl_sdr") else (shutil.which("rtl_sdr") or "rtl_sdr")

REPLAY = None                 # a recording to play in place of the dongles (--replay FILE)
