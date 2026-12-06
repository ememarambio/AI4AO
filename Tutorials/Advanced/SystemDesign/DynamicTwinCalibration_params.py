#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared parameter file for DynamicTwinCalibration.ipynb: an ALPAO-style drifting
deformable mirror and stochastic fractional-delay AO bench demonstrating:

1. O(1)-IF-per-epoch time-varying DM physics (DMEpochSchedule, scaling cleanly
   to a 16x16 ALPAO-class actuator grid), 1st-order actuator settling
   (DMSettlingFilter), C^1 Catmull-Rom fractional delays (DifferentiableDelayLine),
   and stationary AR(1) stochastic latency (MeanRevertingDelay).
2. Path A (DynamicTwinCalibrator.fit_stream_variational): chunked variational
   ELBO calibration on unsettled turbulence-free streams.
3. Path B (ProbeLagAccumulator + DynamicTwinCalibrator.step_online): streaming
   lag-resolved probe demodulation under closed-loop turbulence with online
   reconstruction-matrix R_k hot-swaps.
"""

# %% WFS and telescope parameters (modulated Pyramid WFS)
WFSParams = dict(
    {
        "Nres": 16,
        "sampling": 2.0,
        "D": 1.5,
        "Wavelength": 635e-9,
        "Modulation": 3.0,
        "centralObstruction": 0.2,
        "useNoise": False,
        "Nphotons": [5.0, 6.0],
        "RON": [1.0, 2.0],
    }
)

# %% Frame preprocessing parameters (FramePreprocess, Ideas/27 layout)
PreprocessParams = dict(
    {
        "subtractReference": True,
        "extractPad": 2,
        "centerNoise": 0.0,
        "pupilSizeNoise": 0.0,
        "binFactor": 1,
    }
)

# %% Atmosphere parameters (windSpeedVector lives here per Ideas/27)
AtmosParams = dict(
    {
        "windSpeedVector": [2.0, 8.0],
        "r0": [0.10, 0.18],
        "L0": [20.0, 30.0],
        "Nphases": 8,
        "Layers": [3, 5],
        "f_slope": 11.0 / 6.0,
        "Scintillation": False,
    }
)

# %% Closed-loop parameters (1 kHz AO loop -> 10-30 s thermal drift epochs)
LoopParams = dict(
    {
        "loopFrequency": 1000.0,
        "delayFrames": 1,
        "levelOfCorrection": [0.0, 1.0],
        "loopGain": [0.3, 0.45],
        "loopLeak": [0.98, 0.995],
    }
)

# %% Deformable mirror parameters (compact grid for fast CPU tutorial execution)
DMParams = dict(
    {
        "Nactuator": 5,
        "Nmodes": 8,
        "moffatParam": 2.0,
        "signedAmplitude": 1e-5,
        "MechCoupling": 0.30,
        "FlipLeftRight": False,
        "FlipTopBottom": False,
    }
)

# %% Dynamic calibration & drift-scenario budgets
DynamicCalibParams = dict(
    {
        # Part 1: ALPAO-class 16x16 DM memory/scaling benchmark
        "alpao_Nres": 48,
        "alpao_Nactuator": 16,
        "alpao_epochs": 4,
        "alpao_epoch_times_s": [5.0, 15.0, 25.0, 35.0],
        "alpao_rotations_deg": [0.0, 1.5, 3.5, 6.0],
        # Part 2: Path A unsettled variational calibration stream
        "D_max": 6,
        "tau_max": 4.0,
        "true_mu_tau": 1.6,
        "true_sigma_tau": 0.25,
        "true_alpha": 0.75,
        "true_beta": 0.70,
        "true_shiftX_frac_D": 0.04,
        "variational_frames": 120,
        "variational_epochs": 2,
        "variational_rotations_deg": [0.0, 3.0],
        "variational_chunk_size": 30,
        "variational_iters": 120,
        # Part 3: Path B turbulent closed-loop demodulation & online R_k refresh
        "probe_L_max": 4,
        "probe_std": 0.08,
        "online_batch": 8,
        "online_epochs": 3,
        "online_probe_steps": 100,
        "online_eval_steps": 40,
        "online_rotations_deg": [2.0, 5.0, 8.0],
        "online_mech_deltas": [0.03, 0.07, 0.10],
        "online_true_tau": 1.2,
        "online_iters": 70,
    }
)
