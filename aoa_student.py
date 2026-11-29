# Lab 4: the two functions you write. live_aoa.py calls them about five times a second.
#
# The dongles do not share an oscillator, so the phase of one tone on one dongle
# says nothing about where the transmitter is. Both tones, the beacon's and the
# target's, pass through the same oscillator inside one dongle. This is the
# Lab 4 part of Lecture 8. print() works in here, if you want to look at a frame.

import numpy as np


def snapshot(frame):
    """One complex number per dongle, from one frame.

    The streaming code has already cut one block per dongle, and every block starts
    at the same moment of the beacon's transmission.

    frame.blocks[m]     complex samples of dongle m, 0.128 s at frame.fs
    frame.fs            sample rate, Hz
    frame.beacon_hz[m]  where the beacon tone is on dongle m, Hz, within a few Hz
    frame.gap_hz        the target tone is roughly this far above the beacon, Hz
                        (it can be a few hundred Hz off)
    frame.spacing_m     distance between the two antennas, m
    frame.wavelength_m  wavelength of the target tone, m

    Return a complex array, one number per dongle. The phase difference between
    these numbers has to be the one that the direction of the target alone would
    cause. Each dongle's own oscillator phase must not be in it.

    The live window turns the phase of dongle 1 relative to dongle 0 into an angle,
    and plots it as dots.
    """
    raise NotImplementedError("snapshot() is not written yet")


def angle_spectrum(snapshots, theta_deg, frame):
    """The Capon angle spectrum of Lecture 8.

    snapshots   K x M complex array: the last K outputs of snapshot(), M dongles
    theta_deg   the angles to evaluate, degrees, positive toward dongle 1
    frame       the latest frame, for frame.spacing_m and frame.wavelength_m

    Return a real array, one value per angle in theta_deg (power, not dB). Its peak
    is the angle of the target. The live window plots it in dB and marks the peak.
    """
    raise NotImplementedError("angle_spectrum() is not written yet")
