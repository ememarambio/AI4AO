#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared parameter file for DynamicTwinCalibration.ipynb: an ALPAO-class drifting
deformable mirror, continuous-time ZOH actuator dynamics, CACAO preemption delay,
sCMOS rolling-shutter PyramidWFS, and online TemporalPOLReconstructor benchmark:

1. O(1)-IF-per-epoch time-varying DM physics (DMEpochSchedule with physical-time
   C^1 Hermite trajectories, dynamic tau_rise slots, and 1st-order tangent IF
   interpolation on a 16x16 ALPAO-class grid), continuous-time ZOH actuator ODEs
   (MarkovZOHActuatorEngine), causal CACAO latest-frame-wins latency
   (DropStaleRTCDelay), and dual-half sCMOS rolling-shutter readout (PyramidWFS).
2. Path A (DynamicTwinCalibrator.fit_stream_variational): Split-Graph Adjoint
   Chunked variational ELBO smoothing with tridiagonal Markov Gaussian posteriors
   (m, s, r) on unsettled turbulence-free streams.
3. Path B (ProbeLagAccumulator + DynamicTwinCalibrator.step_online): streaming
   full-modal SVD-IV probe demodulation under closed-loop wind + vibration
   turbulence with online Small-Gain TemporalPOLReconstructor refresh and
   CACAO LTI matrix export.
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

# %% Deformable mirror parameters (compact grid for fast CPU/MPS tutorial execution)
DMParams = dict(
    {
        "Nactuator": 5,
        "Nmodes": 6,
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
        # Part 1: ALPAO-class 16x16 DM & sCMOS rolling-shutter benchmark
        "alpao_Nres": 48,
        "alpao_Nactuator": 16,
        "alpao_epochs": 4,
        "alpao_epoch_times_s": [0.0, 5.0, 25.0, 45.0],
        "alpao_rotations_deg": [0.0, 1.0, 3.5, 6.0],
        "alpao_tau_rise_frames": [0.40, 0.50, 0.65, 0.80],
        "rolling_shutter_skew": 0.40,
        "subexposure_nodes": 5,
        # Part 2: Path A unsettled Split-Graph variational calibration stream
        "tau_min": 0.5,
        "tau_max": 4.0,
        "true_mu_tau": 1.6,
        "true_sigma_tau": 0.25,
        "true_alpha": 0.80,
        "true_tau_rise": 0.60,
        "true_shiftX_frac_D": 0.04,
        "variational_frames": 160,
        "variational_epochs": 2,
        "variational_rotations_deg": [0.0, 3.0],
        "variational_chunk_size": 32,
        "variational_iters": 140,
        # Part 3: Path B turbulent closed-loop SVD-IV & online TemporalPOLReconstructor
        "probe_L_max": 5,
        "probe_std": 0.06,
        "online_batch": 6,
        "online_epochs": 2,
        "online_probe_steps": 110,
        "online_eval_steps": 50,
        "online_rotations_deg": [4.0, 8.0],
        "online_mech_deltas": [0.05, 0.10],
        "online_true_tau": 1.6,
        "online_true_tau_rise": 0.6,
        "online_vib_hz": 45.0,
        "online_iters": 70,
        "online_stage1_iters": 70,
        "gamma_sg": 0.80,
    }
)
