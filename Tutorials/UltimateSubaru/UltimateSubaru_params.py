#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULTIMATE-Subaru (START-SCAO) physical simulation parameters for AI4AO.

Mirrors the SPECULA START-SCAO benchmark configuration (Subaru AO188+IRCS
four-spider pupil attached via ``SetPupil(MakeSpiderPupil(...))`` with
single-power amplitude propagation and binary-support OPD masking, 32 x 32
Shack-Hartmann WFS at 700 nm and 0.57"/px using parameter-free exact 4-GEMM
Nyquist Dirichlet MFT pixel integration and 8-connected mask-edge OPD
extrapolation, 64 x 64 deformable mirror with 200 Zernike modes, 7-layer
Oya et al. 2014 Table 1 moderate atmosphere at 500 Hz, and 2-frame loop delay)
using AI4AO's six-dictionary params convention.
"""
import numpy as np


# Subaru AO188+IRCS pupil and 32 x 32 Shack-Hartmann WFS parameters
_D = 7.92223            # Primary diameter [m]
_D_SEC = 2.59767        # Secondary obstruction diameter [m]
_N_SUBAP = 32           # Lenslets across pupil diameter
_WAVELENGTH = 700e-9    # R-band band-center sensing wavelength [m] (scalar for DM/Atmos)
_PIXEL_SCALE_ARCSEC = 0.57  # Detector plate scale [arcsec / px]

WFSParams = dict(
    {
        "Nres": 256,
        "D": _D,
        "Wavelength": _WAVELENGTH,
        "nSubap": _N_SUBAP,
        "nPixPerSubap": 7,  # 32 * 7 = 224 x 224 SH detector frame (3.99" subap FoV)
        "pixelScale": _PIXEL_SCALE_ARCSEC,  # Direct sky plate scale [arcsec/px] (~1.02318 px/(lambda/d_sub) @ 700 nm)
        "spotCrosstalk": True,  # 2x subaperture FoV overlap-add (fov_ovs_coeff = 2.0)
        "centralObstruction": _D_SEC / _D,
        "lightThreshold": 0.5,
        "useNoise": True,
        # R-band Mag = 8.0, QE = 0.30, dt = 2 ms, bandw = 200 nm, 41.54 m^2 net area
        # -> ~1.95e6 photo-electrons / frame (log10 ~ 6.29)
        "Nphotons": [6.29, 6.29],
        "RON": [1.6, 1.6],  # OrcaFlash 4.0 v2 readout noise [e- / px / frame]
    }
)


PreprocessParams = dict(
    {
        "subtractReference": True,
        "extractPad": 0,
        "centerNoise": 0,
        "pupilSizeNoise": 0.0,
        "binFactor": 1,
    }
)


# 7-layer Oya et al. (2014) Table 1 "moderate" atmosphere base parameters
AtmosParams = dict(
    {
        "r0": [0.118, 0.118],   # Fried parameter at 500 nm [m]
        "L0": [20.0, 20.0],     # Outer scale [m]
        "Nphases": 1,           # Single temporal trajectory
        "Layers": [7, 8],       # Half-open [7, 8) -> 7 frozen-flow layers (pinned to Oya 2014 in notebook)
        "f_slope": 11.0 / 6.0,  # von Karman / Kolmogorov spectral slope
        "Scintillation": False,
        "windSpeedVector": [5.6, 19.06],  # Oya 2014 min/max layer wind speed [m/s]
    }
)


# 500 Hz closed-loop leaky-integrator parameters (2-frame total delay)
LoopParams = dict(
    {
        "loopFrequency": 500,
        "delayFrames": 2,
        "levelOfCorrection": [0.0, 1.0],
        "loopGain": [0.3, 0.3],
        "loopLeak": [0.99, 0.99],
    }
)


# 64 x 64 deformable mirror (3,260 active actuators) with 200 Zernike modes
DMParams = dict(
    {
        "Nactuator": 64,
        "Nmodes": 200,
        "moffatParam": 1.355,
        "signedAmplitude": -5e-6,
        "MechCoupling": 0.46,
        "FlipLeftRight": False,
        "FlipTopBottom": False,
    }
)


# Standard TrainParams placeholder for AI4AO 5-dict compatibility
TrainParams = dict(
    {
        "lro": 2e-4,
        "lrn": 4e-4,
        "TrainRunNb": 1000,
        "TestRunNb": 10,
        "OptimizeMask": False,
    }
)
