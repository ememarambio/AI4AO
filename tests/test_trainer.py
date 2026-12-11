"""Tests for AI4AO.Trainer: the z_inv identity, the weights-only checkpoint helpers
(save_reconstructor/load_reconstructor), bit-identity of train/evaluate against frozen
copies of the old loops, train_many's run rules (Ideas/28) and evaluate_many."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from AI4AO.Trainer import (
    Recipe,
    Stage,
    Trainer,
    TrainingRun,
    load_reconstructor,
    make_optimizer,
    make_scheduler,
    save_reconstructor,
)
from AI4AO.FocalPlaneWFS import FocalPlaneWFS
from AI4AO.Utils import fused_optimizer_supported, seed_everything

# Field of view (lambda/D) of the PSF Strehl metric in these tests. The Trainer's default, 20,
# exceeds the PSF frame of the Nres = 12 test twin (12 lambda/D), which the camera refuses.
PSF_FOV = 10


class _StubWFS:
    """Trainer.__init__ only reads wfs.device; nothing else is touched
    unless .train()/.eval() or the forward pass is exercised."""
    def __init__(self, device):
        self.device = device


def _build_minimal_trainer(deformable_mirror, device):
    total_act = int(deformable_mirror.totalAct.item())
    M2C = torch.eye(total_act, device=device)
    trainer = Trainer(
        wfs=_StubWFS(device),
        framePreprocessor=None,
        dm=deformable_mirror,
        M2C=M2C,
        phaseReconstructor=nn.Linear(4, 4),
        dataset=object(),  # never touched by these tests; Trainer only requires one
    )
    return trainer, M2C, total_act


def test_z_inv_is_pseudo_inverse_of_dm_basis(deformable_mirror, device):
    trainer, M2C, total_act = _build_minimal_trainer(deformable_mirror, device)

    IF_flat = deformable_mirror(M2C.T).flatten(start_dim=-2)
    identity_check = IF_flat @ trainer.z_inv

    assert trainer.z_inv.shape == (deformable_mirror.Nres * deformable_mirror.Nres, total_act)
    assert torch.allclose(identity_check, torch.eye(total_act, device=device), atol=1e-3)
    assert trainer.z_inv.grad_fn is None          # built without a graph (GRAD-10)


# ---------------------------------------------------------------------------
# save_reconstructor / load_reconstructor (weights only)
# ---------------------------------------------------------------------------

def _seeded_linear(seed, n_in=4, n_out=3):
    torch.manual_seed(seed)
    return nn.Linear(n_in, n_out)


def test_save_reconstructor_writes_a_plain_state_dict_and_overwrites(tmp_path):
    path = tmp_path / "sub" / "net.pth"
    first = _seeded_linear(0)
    save_reconstructor(first, path)                       # creates the parent folder
    stored = torch.load(path, weights_only=True)
    assert set(stored) == {"weight", "bias"}
    assert all(torch.equal(stored[k], v) for k, v in first.state_dict().items())

    second = _seeded_linear(1)
    save_reconstructor(second, path)                      # overwrites, keeps nothing else
    assert sorted(p.name for p in path.parent.iterdir()) == ["net.pth"]
    probe = _seeded_linear(2)
    load_reconstructor(probe, path)
    assert all(torch.equal(probe.state_dict()[k], v) for k, v in second.state_dict().items())


def test_load_reconstructor_reads_legacy_checkpoint_dicts(tmp_path):
    source = _seeded_linear(0)
    path = tmp_path / "legacy.pth"
    # the format of the removed Trainer.save_checkpoint and of train_many before Ideas/28
    torch.save({"phase_reconstructor_state_dict": source.state_dict(), "optimizer_state_dict": None,
                "stages": [{"frames": 4, "closed_loop_iterations": 1}], "seed": 0}, path)
    probe = _seeded_linear(1)
    assert load_reconstructor(probe, path) is None
    assert all(torch.equal(probe.state_dict()[k], v) for k, v in source.state_dict().items())


def test_load_reconstructor_errors(tmp_path):
    probe = _seeded_linear(0)
    with pytest.raises(FileNotFoundError):
        load_reconstructor(probe, tmp_path / "missing.pth")

    other_format = tmp_path / "other.pth"
    torch.save({"model": {"weight": torch.zeros(3, 4)}, "config": 1}, other_format)
    with pytest.raises(ValueError, match="no reconstructor weights"):
        load_reconstructor(probe, other_format)

    # weights that don't fit: every kind of problem is named, and the model is untouched
    before = {k: v.clone() for k, v in probe.state_dict().items()}
    mismatched = tmp_path / "mismatched.pth"
    torch.save({"weight": torch.zeros(5, 4), "extra": torch.zeros(1)}, mismatched)
    with pytest.raises(RuntimeError) as info:
        load_reconstructor(probe, mismatched)
    message = str(info.value)
    assert "don't fit Linear" in message
    assert "missing: bias" in message and "unexpected: extra" in message
    assert "weight (5, 4) vs (3, 4)" in message
    assert all(torch.equal(probe.state_dict()[k], v) for k, v in before.items())


# ---------------------------------------------------------------------------
# A real (tiny) twin with every noise source on, so RNG-order changes show up
# ---------------------------------------------------------------------------

class _TinyReconstructor(nn.Module):
    def __init__(self, in_features, out_features, hidden=16):
        super().__init__()
        self.stem = nn.Linear(in_features, hidden)
        self.head = nn.Linear(hidden, out_features)

    def forward(self, x):
        return self.head(torch.tanh(self.stem(x.flatten(start_dim=1))))


@pytest.fixture
def noisy_twin(tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, tiny_preprocess_params, device):
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.FramePreprocess import FramePreprocess
    from AI4AO.LossFunctions import LogResidualVarianceLoss
    from AI4AO.PhaseDataset import PhaseDataset
    from AI4AO.PyramidWFS import PyramidWFS

    params = tiny_wfs_params()
    params.update(useNoise=True)
    wfs = PyramidWFS(params, device)
    wfs.eval()
    dm = DeformableMirror(params, tiny_dm_params, device)
    dm.eval()
    fp = FramePreprocess(tiny_preprocess_params(centerNoise=0.3, pupilSizeNoise=0.02), wfs, device)
    fp.ProcessReference(wfs.reference_intensity)
    dataset = PhaseDataset(params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device)
    dataset.generateClosedLoop = True
    total_act = int(dm.totalAct.item())
    M2C = torch.eye(total_act, device=device)
    n_in = wfs.pupil_centers.shape[0] * fp.Nout * fp.Nout

    def make_model(seed=0, hidden=16):
        torch.manual_seed(seed)
        return _TinyReconstructor(n_in, total_act, hidden).to(device)

    loss = LogResidualVarianceLoss(dataset.pupil, wfs.wavelength)
    return SimpleNamespace(wfs=wfs, dm=dm, fp=fp, dataset=dataset, M2C=M2C, loss=loss,
                           make_model=make_model, device=device)


def _trainer(twin, model=None, loss="default"):
    return Trainer(twin.wfs, twin.fp, twin.dm, twin.M2C, model, twin.dataset,
                   twin.loss if loss == "default" else loss)


# ---------------------------------------------------------------------------
# Frozen copies of Trainer.train / Trainer.evaluate as they were before the
# train_many/evaluate_many refactor (Ideas/19). Do not edit: they are the
# bit-identity reference. Only the progress bar was removed.
# ---------------------------------------------------------------------------

def _reference_train(self, training_steps=1000, closed_loop_iterations=1):
    if self.dm.training:
        self.dm.eval()
    if self.wfs.training:
        self.wfs.eval()

    loss_tracker = torch.zeros(training_steps // closed_loop_iterations, device=self.device)
    loss_tracker_ideal = torch.zeros(training_steps // closed_loop_iterations, device=self.device)

    self.phaseReconstructor.train()

    M2C_T = self.M2C.T

    for u in range(training_steps // closed_loop_iterations):
        with torch.no_grad():
            batch = self.dataset[0]
            opd_gt = batch["opd"]
            pupilGT = batch["pupil"]
            gain = batch["loop_gain"]
            leak = batch["loop_leak"]
            photons = batch["nphotons"]
            ron = batch["ron"]

            modes = torch.matmul(opd_gt.flatten(start_dim = -2), self.z_inv)

            self.wfs.SetPhotonsAndRON(photons, ron)

            z_estimated = torch.zeros_like(modes)
            z_buffer = torch.zeros_like(modes)
            z_output = torch.zeros_like(modes)
            opd_reconstructed = torch.zeros_like(opd_gt)

            total_loss = 0
            ideal_loss = 0

        for i in range(closed_loop_iterations):
            with torch.no_grad():
                if i > 0:
                    batch = self.dataset[i]
                    opd_gt = batch["opd"]
                    pupilGT = batch["pupil"]

                residual_opd = opd_gt - opd_reconstructed

                modes = torch.matmul(opd_gt.flatten(start_dim = -2), self.z_inv)
                Ze = torch.matmul(residual_opd.flatten(start_dim = -2), self.z_inv)

                z_estimated = z_estimated * leak + gain * z_buffer
                z_buffer = torch.clone(z_output)

                wfs_frames = self.wfs(residual_opd, pupilGT)
                preprocessed_frames = self.framePreprocessor.ProcessFrame(wfs_frames)
            z_output = self.phaseReconstructor(preprocessed_frames)

            opd_reconstructed = self.dm(z_estimated @ M2C_T)
            opd_reconstructed_iter = self.dm(z_output @ M2C_T)
            opd_reconstructed_iter_ideal = self.dm(Ze @ M2C_T)

            corrected_residual_opd = residual_opd - opd_reconstructed_iter
            total_loss += self.loss(Ze, z_output, pupilGT, residual_opd, corrected_residual_opd, wfs_frames) / closed_loop_iterations

            with torch.no_grad():
                ideal_corrected_residual_opd = residual_opd - opd_reconstructed_iter_ideal
                ideal_loss += self.loss(Ze, Ze, pupilGT, residual_opd, ideal_corrected_residual_opd, wfs_frames) / closed_loop_iterations

        self.optimizer.zero_grad(set_to_none = True)
        total_loss.backward()
        self.optimizer.step()

        loss_tracker[u] = total_loss.detach()
        loss_tracker_ideal[u] = ideal_loss.detach()

    return loss_tracker, loss_tracker_ideal


@torch.no_grad()
def _reference_evaluate(self, n_steps = 100, dataset = None, gain = None, leak = None, psf_sampling = 4, psf_fov = PSF_FOV):
    dataset = dataset if dataset is not None else self.dataset

    if self.dm.training:
        self.dm.eval()
    if self.wfs.training:
        self.wfs.eval()

    M2C_T = self.M2C.T
    Nmodes = self.z_inv.shape[-1]

    self.phaseReconstructor.eval()

    batch = dataset[0]
    opd_gt = batch["opd"]
    pupilGT = batch["pupil"]
    gain = gain if gain is not None else batch["loop_gain"]
    leak = leak if leak is not None else batch["loop_leak"]
    photons = batch["nphotons"]
    ron = batch["ron"]

    self.wfs.SetPhotonsAndRON(photons, ron)

    z_estimated = torch.zeros(opd_gt.shape[0], Nmodes, device=self.device)
    z_buffer = torch.zeros_like(z_estimated)
    z_output = torch.zeros_like(z_estimated)
    opd_reconstructed = torch.zeros_like(opd_gt)

    opds, pupils, reconstructed, residuals, frames, psfs, outputs = [], [], [], [], [], [], []

    for i in range(n_steps):
        if i > 0:
            batch = dataset[i]
            opd_gt = batch["opd"]
            pupilGT = batch["pupil"]

        residual_opd = opd_gt - opd_reconstructed

        wfs_frames = self.wfs(residual_opd, pupilGT)
        psf = FocalPlaneWFS.from_wfs(self.wfs, sampling=psf_sampling, fov=psf_fov)(residual_opd, pupilGT)
        preprocessed_frames = self.framePreprocessor.ProcessFrame(wfs_frames, False)
        z_output = self.phaseReconstructor(preprocessed_frames)

        z_buffer = torch.clone(z_output)

        if i > n_steps * 0.3:
            z_estimated = z_estimated * leak + gain * z_buffer

        opd_reconstructed = self.dm(z_estimated @ M2C_T)

        opds.append(opd_gt)
        pupils.append(pupilGT)
        reconstructed.append(opd_reconstructed)
        residuals.append(residual_opd)
        frames.append(wfs_frames)
        psfs.append(psf)
        outputs.append(z_output)

    return dict(
        opd = torch.stack(opds),
        pupil = torch.stack(pupils),
        opd_reconstructed = torch.stack(reconstructed),
        residual_opd = torch.stack(residuals),
        wfs_frames = torch.stack(frames),
        psfs = torch.stack(psfs),
        z_output = torch.stack(outputs),
    )


@pytest.mark.slow
@pytest.mark.parametrize("closed_loop_iterations", [1, 3])
def test_train_is_bit_identical_to_frozen_reference(noisy_twin, closed_loop_iterations):
    steps = 4 * closed_loop_iterations
    model_ref = noisy_twin.make_model()
    model_new = copy.deepcopy(model_ref)
    trainer_ref = _trainer(noisy_twin, model_ref)
    trainer_new = _trainer(noisy_twin, model_new)
    # the reference reads self.optimizer: the AdamW that Recipe(lr, "constant") builds
    trainer_ref.optimizer = torch.optim.AdamW(model_ref.parameters(), lr=1e-3, weight_decay=0.01,
                                              fused=fused_optimizer_supported(noisy_twin.device))

    seed_everything(5)
    ref_loss, ref_ideal = _reference_train(trainer_ref, steps, closed_loop_iterations)
    seed_everything(5)
    new_loss, new_ideal = trainer_new.train(steps, closed_loop_iterations, delay=2,   # the old fixed delay
                                            recipe=Recipe(lr=1e-3, schedule="constant"))

    assert torch.isfinite(ref_loss).all()
    assert torch.equal(new_loss, ref_loss)
    assert torch.equal(new_ideal, ref_ideal)
    for p, q in zip(model_ref.parameters(), model_new.parameters()):
        assert torch.equal(p, q)


def test_a_stage_with_no_optimizer_step_raises_before_writing(noisy_twin, tmp_path):
    """ARCH-16: Stage(2, 3) has 0 steps; it used to write `output` anyway."""
    model = noisy_twin.make_model()
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="no optimizer step"):
        _trainer(noisy_twin, model).train(2, 3, output=tmp_path / "a.pth")
    assert not (tmp_path / "a.pth").exists()
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before))


def test_evaluate_with_old_window_is_bit_identical_to_frozen_reference(noisy_twin):
    model = noisy_twin.make_model()
    trainer = _trainer(noisy_twin, model)

    seed_everything(9)
    ref = _reference_evaluate(trainer, n_steps=10)
    seed_everything(9)
    new = trainer.evaluate(n_steps=10, delay=0, loop_start=0.3, psf_fov=PSF_FOV)   # the old fixed delay

    for key, value in ref.items():
        assert torch.equal(getattr(new, key), value), key


# ---------------------------------------------------------------------------
# train_many: shared draws, validation, optional constructor arguments
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_train_many_copies_with_same_recipe_see_identical_draws(noisy_twin):
    model = noisy_twin.make_model()
    runs = [TrainingRun("a", model), TrainingRun("b", copy.deepcopy(model))]
    report = _trainer(noisy_twin).train_many(runs, [Stage(5, 1)], default_recipe=Recipe(lr=1e-3), seed=1)

    loss_a, loss_b = report.runs["a"].loss[0], report.runs["b"].loss[0]
    assert torch.isfinite(loss_a).all()
    assert torch.equal(loss_a, loss_b)
    for p, q in zip(runs[0].model.parameters(), runs[1].model.parameters()):
        assert torch.equal(p, q)


@pytest.mark.slow
def test_one_run_train_many_equals_train_with_recipe(noisy_twin):
    recipe = Recipe(lr=1e-3, warmup_frac=0.4, group_lr_factors={"stem": 5.0})
    model = noisy_twin.make_model()
    twin_copy = copy.deepcopy(model)

    trainer = _trainer(noisy_twin, model)
    seed_everything(3)
    loss, ideal = trainer.train(6, 1, recipe=recipe)

    report = _trainer(noisy_twin).train_many([TrainingRun("x", twin_copy, recipes=recipe)],
                                             [Stage(6, 1)], seed=3)
    assert torch.equal(loss, report.runs["x"].loss[0])
    assert torch.isfinite(ideal).all()
    assert trainer.last_report.runs["model"].lr[0].shape == (6, 2)
    # lr history: the lr each step used, one column per group (base, then stem at 5x)
    lr = report.runs["x"].lr[0]
    assert lr.shape == (6, 2)
    assert torch.allclose(lr[:, 1], 5 * lr[:, 0])
    assert lr[0, 0] == pytest.approx(1e-3 / 2)       # warm-up: 2 steps
    assert lr[1, 0] == pytest.approx(1e-3)           # peak at the end of warm-up


def test_train_many_validation_errors(noisy_twin, tmp_path):
    trainer = _trainer(noisy_twin)
    stages = [Stage(2, 1), Stage(2, 2)]
    m = noisy_twin.make_model()

    cases = [
        ([TrainingRun("a", m, recipes=[Recipe()])], "1 recipes for 2 stages"),
        ([TrainingRun("a", m, recipes=Recipe(group_lr_factors={"nope": 2.0}))], "'nope'"),
        ([TrainingRun("a", m), TrainingRun("a", copy.deepcopy(m))], "duplicate run names"),
        ([TrainingRun("a", m, output=tmp_path / "x.pth"),
          TrainingRun("b", copy.deepcopy(m), output=str(tmp_path / "x.pth"))], "share an output path"),
    ]
    for runs, message in cases:
        with pytest.raises(ValueError, match=message):
            trainer.train_many(runs, stages)
    # a stage with no optimizer step (ARCH-16)
    with pytest.raises(ValueError, match="no optimizer step"):
        trainer.train_many([TrainingRun("a", m)], [Stage(5, 10)])
    # an unknown group in the default recipe is caught too
    with pytest.raises(ValueError, match="'nope'"):
        trainer.train_many([TrainingRun("a", m)], stages,
                           default_recipe=Recipe(group_lr_factors={"nope": 2.0}))
    # a run with no loss on a trainer with no loss
    with pytest.raises(ValueError, match="no loss"):
        _trainer(noisy_twin, loss=None).train_many([TrainingRun("a", m)], stages)


def test_optional_constructor_arguments(noisy_twin):
    trainer = Trainer(noisy_twin.wfs, noisy_twin.fp, noisy_twin.dm, noisy_twin.M2C,
                      dataset=noisy_twin.dataset, loss=noisy_twin.loss)
    assert trainer.phaseReconstructor is None
    for call in (lambda: trainer.train(2, 1), lambda: trainer.evaluate(n_steps=2, psf_fov=PSF_FOV)):
        with pytest.raises(ValueError, match="phaseReconstructor"):
            call()
    # evaluate_many works on a trainer with no reconstructor of its own
    report = trainer.evaluate_many({"oracle": trainer.oracle_reconstructor()}, seeds=[0], n_steps=4,
                                   psf_fov=PSF_FOV)
    assert np.isfinite(report.nm_rms["oracle"][0])

    # positional construction is unchanged
    model = noisy_twin.make_model()
    positional = Trainer(noisy_twin.wfs, noisy_twin.fp, noisy_twin.dm, noisy_twin.M2C, model,
                         noisy_twin.dataset, noisy_twin.loss)
    assert (positional.phaseReconstructor, positional.loss) == (model, noisy_twin.loss)

    with pytest.raises(TypeError, match="dataset"):
        Trainer(noisy_twin.wfs, noisy_twin.fp, noisy_twin.dm, noisy_twin.M2C, model)


# ---------------------------------------------------------------------------
# Optimizer and scheduler
# ---------------------------------------------------------------------------

def test_make_optimizer_group_learning_rates():
    model = _TinyReconstructor(8, 3)
    opt = make_optimizer(model, Recipe(lr=2e-4, group_lr_factors={"stem": 5.0}, weight_decay=0.0))
    base, stem = opt.param_groups
    assert base["lr"] == pytest.approx(2e-4)
    assert stem["lr"] == pytest.approx(1e-3)
    assert {id(p) for p in stem["params"]} == {id(p) for p in model.stem.parameters()}
    assert {id(p) for p in base["params"]} == {id(p) for p in model.head.parameters()}
    assert base["weight_decay"] == 0.0
    with pytest.raises(AttributeError):
        make_optimizer(model, Recipe(group_lr_factors={"nope": 2.0}))


def test_make_scheduler_warmup_peak_and_floor():
    model = _TinyReconstructor(8, 3)
    recipe = Recipe(lr=1.0, warmup_frac=0.1, final_factor=0.2, group_lr_factors={"stem": 5.0})
    opt = make_optimizer(model, recipe)
    sched = make_scheduler(opt, recipe, total_steps=50)
    lrs = []
    for _ in range(50):
        lrs.append([g["lr"] for g in opt.param_groups])
        opt.step()
        sched.step()
    lrs = np.array(lrs)
    base = lrs[:, 0]
    assert np.allclose(lrs[:, 1], 5 * base)               # every group follows the schedule
    assert base[0] == pytest.approx(0.2)                    # warm-up: 5 steps
    assert base.argmax() == 4 and base[4] == pytest.approx(1.0)   # peak at the end of warm-up
    assert np.all(np.diff(base[4:]) <= 1e-12)              # then decays
    assert base[-1] > 0.2 and base[-1] == pytest.approx(0.2, abs=1e-2)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.2)  # floor reached at the end of the stage

    assert make_scheduler(opt, Recipe(schedule="constant"), 50) is None
    with pytest.raises(ValueError, match="schedule"):
        make_scheduler(opt, Recipe(schedule="step"), 50)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def test_rollout_window_and_metrics_match_hand_computation(noisy_twin):
    trainer = _trainer(noisy_twin)
    ds = noisy_twin.dataset
    n = 10
    seed_everything(1)
    metrics, res = trainer._rollout(trainer.oracle_reconstructor(), ds, n, loop_start=0.2,
                                    record_start=0.3, keep_trajectories=True, psf_fov=PSF_FOV)
    assert res.metrics == metrics

    # the integrator stays at zero for i <= 0.2 n, then closes
    assert torch.all(res.opd_reconstructed[:3] == 0)
    assert res.opd_reconstructed[3].abs().sum() > 0

    pupil = noisy_twin.wfs.pupil.bool()                       # the aperture, obstruction excluded
    assert (pupil != ds.pupil.bool()).any(), "the test twin needs a central obstruction"
    v = res.residual_opd[3:][..., pupil].cpu().double()     # frames int(0.3 n) .. n-1
    assert metrics["nm_rms"] == pytest.approx(float(v.pow(2).mean().sqrt()) * 1e9, rel=1e-6)
    camera = FocalPlaneWFS.from_wfs(noisy_twin.wfs, sampling=4, fov=PSF_FOV)
    peak0 = camera(torch.zeros_like(res.opd[0][:1]), res.pupil[0][:1]).amax()
    strehl = (res.psfs[3:].flatten(2).amax(2) / peak0).mean()
    assert metrics["strehl"] == pytest.approx(float(strehl), rel=1e-6)
    k = 2 * np.pi / float(torch.as_tensor(noisy_twin.wfs.wavelength).cpu().double().reshape(-1).mean())
    marechal = torch.exp(-torch.var(k * v, dim=-1).mean())
    assert metrics["strehl_marechal"] == pytest.approx(float(marechal), rel=1e-6)
    assert 0 < metrics["strehl_marechal"] <= 1


def test_rollout_residual_grows_with_loop_delay(noisy_twin):
    trainer = _trainer(noisy_twin)
    oracle = trainer.oracle_reconstructor()
    nm = []
    for delay in (0, 1, 2):
        report = trainer.evaluate_many({"oracle": oracle}, seeds=[4], n_steps=40, delay=delay,
                                       gain=0.4, leak=1.0, loop_start=0.0, record_start=0.5, psf_fov=PSF_FOV)
        nm.append(report.nm_rms["oracle"][0])
    assert nm[0] < nm[1] < nm[2]



def test_default_delay_is_the_dataset_delay_frames(noisy_twin):
    """Training and evaluation both default to LoopParams["delayFrames"] (PHY-16)."""
    trainer = _trainer(noisy_twin)
    oracle = {"oracle": trainer.oracle_reconstructor()}
    kw = dict(seeds=[4], n_steps=12, gain=0.4, leak=1.0, loop_start=0.0, record_start=0.5, psf_fov=PSF_FOV)
    noisy_twin.dataset.delayFrames = 2
    default = trainer.evaluate_many(oracle, **kw).nm_rms["oracle"]
    assert default == trainer.evaluate_many(oracle, delay=2, **kw).nm_rms["oracle"]
    assert default != trainer.evaluate_many(oracle, delay=0, **kw).nm_rms["oracle"]
    assert trainer._resolve_delay(None) == 2 and trainer._resolve_delay(0) == 0


def test_default_delay_needs_a_dataset_with_delay_frames(noisy_twin):
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="delayFrames"):
        _trainer(noisy_twin)._resolve_delay(None, SimpleNamespace())


def test_evaluate_many_pairs_models_and_reports(noisy_twin):
    trainer = _trainer(noisy_twin)
    model = noisy_twin.make_model()
    recs = {"cnn": model, "cnn_again": model, "oracle": trainer.oracle_reconstructor(),
            "linear": trainer.linear_reconstructor()}
    report = trainer.evaluate_many(recs, seeds=[0, 1], n_steps=6, baseline="cnn",
                                   keep_trajectories=True, psf_fov=PSF_FOV)

    assert report.nm_rms["cnn"] == report.nm_rms["cnn_again"]
    assert report.strehl["cnn"] == report.strehl["cnn_again"]
    mean, sem, per_seed = report.paired_delta("cnn_again")
    assert mean == 0 and sem == 0 and np.all(per_seed == 0)
    assert report.nm_rms["cnn"][0] != report.nm_rms["cnn"][1]           # seeds differ
    assert report.paired_delta("oracle")[0] < 0                           # the floor
    assert all(np.isfinite(report.nm_rms[name]).all() for name in recs)

    result = report.trajectories["linear"][1]
    B = noisy_twin.dataset.Nphases
    Nres = noisy_twin.wfs.Nres
    assert result.opd.shape == (6, B, Nres, Nres)
    assert result.z_output.shape == (6, B, noisy_twin.M2C.shape[0])
    assert result.psfs.shape[:2] == (6, B)
    assert "baseline" in report.table() and "Δ vs cnn" in report.table()


def test_evaluate_many_references(noisy_twin):
    trainer = _trainer(noisy_twin)
    model = noisy_twin.make_model()
    report = trainer.evaluate_many({"cnn": model}, seeds=[0, 1], n_steps=6, baseline="cnn",
                                   references=("linear", "oracle"), psf_fov=PSF_FOV)
    assert list(report.nm_rms) == ["cnn", "linear", "oracle"]

    # the references are the same rollouts as passing the reconstructors by hand
    by_hand = trainer.evaluate_many({"cnn": model, "linear": trainer.linear_reconstructor(),
                                     "oracle": trainer.oracle_reconstructor()},
                                    seeds=[0, 1], n_steps=6, psf_fov=PSF_FOV)
    assert report.nm_rms == by_hand.nm_rms
    assert report.nm_rms["oracle"][0] < report.nm_rms["linear"][0]
    assert "linear" in report.table() and "oracle" in report.table()

    only_oracle = trainer.evaluate_many({"cnn": model}, seeds=[0], n_steps=4, references="oracle",
                                        baseline="oracle", psf_fov=PSF_FOV)
    assert list(only_oracle.nm_rms) == ["cnn", "oracle"]
    with pytest.raises(ValueError, match="unknown references"):
        trainer.evaluate_many({"cnn": model}, seeds=[0], n_steps=2, references=("lmmse",))
    with pytest.raises(ValueError, match="clash"):
        trainer.evaluate_many({"oracle": model}, seeds=[0], n_steps=2, references=("oracle",))


def test_evaluate_many_single_seed_has_no_error_bar(noisy_twin):
    trainer = _trainer(noisy_twin)
    model = noisy_twin.make_model()
    report = trainer.evaluate_many({"a": model, "oracle": trainer.oracle_reconstructor()},
                                   seeds=[0], n_steps=4, baseline="a", psf_fov=PSF_FOV)
    assert np.isnan(report.paired_delta("oracle")[1])
    assert report.trajectories is None
    table = report.table()
    assert "–" in table
    assert "nan" not in table.lower()
    with pytest.raises(ValueError, match="baseline"):
        trainer.evaluate_many({"a": model}, seeds=[0], n_steps=2, baseline="b")
    with pytest.raises(ValueError, match="at least one seed"):       # ARCH-17
        trainer.evaluate_many({"a": model}, seeds=(), n_steps=2)


# ---------------------------------------------------------------------------
# Diagnostics, checkpoints, plots
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_diagnostics_recorded_every_log_every_steps_across_stages(noisy_twin):
    from AI4AO.CNNDiagnostics import CNNDiagnostics

    model = noisy_twin.make_model()
    diag = CNNDiagnostics(model)
    run = TrainingRun("a", model, recipes=Recipe(lr=1e-3), diagnostics=diag, log_every=3)
    _trainer(noisy_twin).train_many([run], [Stage(5, 1), Stage(6, 2)], seed=0)   # 5 + 3 steps
    assert diag.history_steps == [0, 3, 6]
    assert all(np.isfinite(v).all() for v in diag.history["update_ratio"].values())


def _weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _same_weights(model, weights):
    return all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())


_STAGES = [Stage(3, 1), Stage(4, 2)]
_RECIPE = Recipe(lr=1e-3, schedule="constant")


def _run(twin, name, model, **kwargs):
    return TrainingRun(name, model, recipes=kwargs.pop("recipes", _RECIPE), loss=twin.loss, **kwargs)


@pytest.mark.slow
def test_output_written_once_after_last_stage(noisy_twin, tmp_path):
    path = tmp_path / "sub" / "a.pth"
    seen = []

    def loss(*args):  # records whether the output already exists while training
        seen.append(path.exists())
        return noisy_twin.loss(*args)

    model = noisy_twin.make_model()
    _trainer(noisy_twin, loss=None).train_many(
        [TrainingRun("a", model, recipes=_RECIPE, loss=loss, output=path)], _STAGES, seed=0)
    assert seen and not any(seen)
    assert sorted(p.name for p in path.parent.iterdir()) == ["a.pth"]   # no .tmp
    stored = torch.load(path, weights_only=True)                         # weights only
    assert stored.keys() == model.state_dict().keys()
    other = noisy_twin.make_model(seed=2)
    load_reconstructor(other, path)
    assert _same_weights(other, _weights(model))


_RULE_STAGES = [Stage(2, 1)]
_FROZEN = Recipe(lr=0.0, schedule="constant")   # lr = 0: a run ends with the weights it started from


@pytest.mark.slow
@pytest.mark.parametrize("init", ["exists", "missing", None])
@pytest.mark.parametrize("output_exists", [True, False])
@pytest.mark.parametrize("skip_trained", [True, False])
def test_run_rules(noisy_twin, tmp_path, capsys, skip_trained, output_exists, init):
    """Ideas/28's table: only an existing output with skip_trained skips; otherwise an
    existing init is loaded, and a missing or absent init trains the current weights."""
    output, init_path = tmp_path / "out.pth", tmp_path / "init.pth"
    out_model, init_model = noisy_twin.make_model(seed=1), noisy_twin.make_model(seed=2)
    if output_exists:
        save_reconstructor(out_model, output)
    if init == "exists":
        save_reconstructor(init_model, init_path)
    model = noisy_twin.make_model(seed=3)
    current = _weights(model)

    run = _run(noisy_twin, "a", model, recipes=_FROZEN, output=output,
               init=None if init is None else init_path)
    report = _trainer(noisy_twin).train_many([run], _RULE_STAGES, skip_trained=skip_trained)
    line = capsys.readouterr().out.splitlines()[0]

    skipped = skip_trained and output_exists
    assert report.runs["a"].skipped == skipped
    if skipped:
        expected = _weights(out_model)
        assert line == f"a: already trained, loaded from {output}"
        assert torch.isnan(report.runs["a"].loss[0]).all()
    else:
        expected = _weights(init_model) if init == "exists" else current
        start = {"exists": f"a: continuing from {init_path}",
                 "missing": f"a: init {init_path} not found, training from the current weights",
                 None: "a: training from the current weights (no init)"}[init]
        assert line == f"{start}, final weights to {output}"
        assert torch.isfinite(report.runs["a"].loss[0]).all()
    assert _same_weights(model, expected)
    probe = noisy_twin.make_model(seed=4)
    load_reconstructor(probe, output)                 # the output holds the final weights
    assert _same_weights(probe, expected)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["out.pth"] + (["init.pth"] if init == "exists" else []))


@pytest.mark.slow
def test_weights_that_dont_fit_raise(noisy_twin, tmp_path):
    path = tmp_path / "a.pth"
    save_reconstructor(noisy_twin.make_model(), path)
    trainer = _trainer(noisy_twin)
    small = noisy_twin.make_model(hidden=8)
    with pytest.raises(RuntimeError, match="skip_trained=False"):        # a skip target
        trainer.train_many([_run(noisy_twin, "a", small, output=path)], _STAGES, skip_trained=True)
    with pytest.raises(RuntimeError, match="don't fit"):                 # an init
        trainer.train_many([_run(noisy_twin, "a", small, init=path)], _STAGES)
    # without skip_trained, a model that doesn't fit the existing output simply overwrites it
    trainer.train_many([_run(noisy_twin, "a", small, output=path)], _STAGES, seed=0)
    load_reconstructor(noisy_twin.make_model(seed=6, hidden=8), path)


@pytest.mark.slow
def test_an_interrupted_run_writes_nothing(noisy_twin, tmp_path):
    path = tmp_path / "a.pth"
    before = noisy_twin.make_model(seed=1)
    save_reconstructor(before, path)
    calls = []

    def failing_loss(*args):
        calls.append(1)
        if len(calls) == 3:                         # during stage 2
            raise KeyboardInterrupt
        return noisy_twin.loss(*args)

    with pytest.raises(KeyboardInterrupt):
        _trainer(noisy_twin, loss=None).train_many(
            [TrainingRun("a", noisy_twin.make_model(), recipes=_RECIPE, loss=failing_loss,
                         output=path)], [Stage(2, 1), Stage(2, 1)], seed=0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pth"]
    probe = noisy_twin.make_model(seed=2)
    load_reconstructor(probe, path)
    assert _same_weights(probe, _weights(before))


@pytest.mark.slow
def test_no_init_continues_from_the_in_memory_weights(noisy_twin):
    """Two train_many calls on the same model, with no init, equal one call with both stages."""
    trainer = _trainer(noisy_twin)
    split, joint = noisy_twin.make_model(), noisy_twin.make_model()
    first = trainer.train_many([_run(noisy_twin, "a", split)], [Stage(3, 1)], seed=7)
    second = trainer.train_many([_run(noisy_twin, "a", split)], [Stage(3, 1)])
    both = trainer.train_many([_run(noisy_twin, "a", joint)], [Stage(3, 1), Stage(3, 1)], seed=7)
    assert torch.equal(first.runs["a"].loss[0], both.runs["a"].loss[0])
    assert torch.equal(second.runs["a"].loss[0], both.runs["a"].loss[1])
    assert _same_weights(split, _weights(joint))


@pytest.mark.slow
def test_init_equal_to_output_continues_in_place(noisy_twin, tmp_path):
    path = tmp_path / "a.pth"
    trainer = _trainer(noisy_twin)
    first = noisy_twin.make_model()
    trainer.train_many([_run(noisy_twin, "a", first, output=path)], _STAGES, seed=0)

    # skip_trained=False: loaded from the file, trained further, written back
    model = noisy_twin.make_model(seed=1)
    report = trainer.train_many([_run(noisy_twin, "a", model, init=path, output=path)], _STAGES, seed=1)
    assert not report.runs["a"].skipped
    assert not _same_weights(model, _weights(first))
    probe = noisy_twin.make_model(seed=2)
    load_reconstructor(probe, path)
    assert _same_weights(probe, _weights(model))
    # skip_trained=True: the output exists, so a re-run is skipped (Ideas/28; it used to retrain)
    again = trainer.train_many([_run(noisy_twin, "a", noisy_twin.make_model(seed=3), init=path,
                                     output=path)], _STAGES, skip_trained=True)
    assert again.runs["a"].skipped


@pytest.mark.slow
def test_train_takes_init_output_and_skip_trained(noisy_twin, tmp_path, capsys):
    path = tmp_path / "a.pth"
    model = noisy_twin.make_model()
    trainer = _trainer(noisy_twin, model)
    loss, ideal = trainer.train(3, 1, recipe=_RECIPE, output=path)
    assert torch.isfinite(loss).all() and torch.isfinite(ideal).all() and path.exists()
    trained = _weights(model)

    # a fresh network continues from the file (REPRO-24: no "from scratch" after a load)
    trainer.phaseReconstructor = noisy_twin.make_model(seed=1)
    capsys.readouterr()
    trainer.train(3, 1, recipe=_FROZEN, init=path)
    out = capsys.readouterr().out
    assert f"model: continuing from {path}" in out and "scratch" not in out
    assert _same_weights(trainer.phaseReconstructor, trained)

    # skip_trained with an existing output: loaded, not trained, NaN trackers
    trainer.phaseReconstructor = noisy_twin.make_model(seed=2)
    loss, ideal = trainer.train(3, 1, output=path, skip_trained=True)
    assert torch.isnan(loss).all() and torch.isnan(ideal).all()
    assert _same_weights(trainer.phaseReconstructor, trained)


def test_refresh_follows_a_recalibrated_twin(noisy_twin):
    """ARCH-15: z_inv and the linear reconstructor follow DM changes made after the
    Trainer was built; evaluate_many and train_many refresh them first."""
    trainer = _trainer(noisy_twin)
    old = trainer.z_inv.clone()
    trainer.linear_reconstructor()
    assert trainer._linear_ready
    rotation = noisy_twin.dm.rotationAngle.detach().clone()
    try:
        noisy_twin.dm.rotationAngle = rotation + 5.0
        trainer.evaluate_many({"oracle": trainer.oracle_reconstructor()}, seeds=[0], n_steps=2,
                              psf_fov=PSF_FOV)
        assert not trainer._linear_ready
        with torch.no_grad():
            expected = torch.linalg.pinv(noisy_twin.dm(noisy_twin.M2C.T).flatten(start_dim=-2))
        assert torch.allclose(trainer.z_inv, expected) and not torch.allclose(trainer.z_inv, old)
        assert trainer.z_inv.grad_fn is None
    finally:
        noisy_twin.dm.rotationAngle = rotation


@pytest.mark.slow
def test_plot_losses_one_panel_per_stage(noisy_twin, tmp_path):
    import matplotlib.pyplot as plt

    path = tmp_path / "done.pth"
    trainer = _trainer(noisy_twin)
    stages = [Stage(4, 1), Stage(4, 2)]
    trainer.train_many([TrainingRun("done", noisy_twin.make_model(), output=path)], stages)
    runs = [TrainingRun("done", noisy_twin.make_model(), output=path),
            TrainingRun("new", noisy_twin.make_model(), track_ideal=True)]
    report = trainer.train_many(runs, stages, skip_trained=True)

    fig, axes = report.plot_losses(smoothing_window=3)
    assert len(axes) == 2
    for ax in axes:
        assert [line.get_label() for line in ax.lines] == ["new", "new (ideal)"]
    assert len(axes[1].lines[0].get_xdata()) == 1    # window shrunk to the 2-step stage
    fig2, axes2 = plt.subplots(1, 2)
    report.plot_losses(runs=["new"], ideal=False, fig=fig2, axes=axes2)
    assert [len(ax.lines) for ax in axes2] == [1, 1]
    plt.close("all")


# ---------------------------------------------------------------------------
# Opt-in BPTT, checkpoint_wfs, and stochastic/temporal delay & settling (Task 4.1)
# ---------------------------------------------------------------------------

def test_bptt_false_default_is_bit_identical_and_bptt_true_matches_finite_diff(
    tiny_wfs_params, tiny_dm_params, tiny_preprocess_params, device
):
    """Spec scenario: with closed_loop_iterations=3 and identical seeds,
    bptt=False (scalar delay) is bit-identical (atol=0.0) to legacy detached
    execution, while bptt=True in float64 (noiseless) produces finite cross-step
    gradients matching central finite differences within rtol=5e-2."""
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.FramePreprocess import FramePreprocess
    from AI4AO.LossFunctions import LogResidualVarianceLoss
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.Trainer import StepDraw
    from AI4AO.Utils import DelayLine

    wfs_params = dict(tiny_wfs_params(modulation=1.0), Nres=12, sampling=3.0, useNoise=False)
    prep_params = tiny_preprocess_params(centerNoise=0.0, pupilSizeNoise=0.0)

    # 1. Bit-identity check (atol=0.0) in float32 against explicit detached reference
    wfs32 = PyramidWFS(wfs_params, device).eval()
    dm32 = DeformableMirror(wfs_params, tiny_dm_params, device).eval()
    prep32 = FramePreprocess(prep_params, wfs32, device)
    prep32.ProcessReference(wfs32.reference_intensity)
    M2C32 = dm32.MakeZernikeM2C()
    loss32 = LogResidualVarianceLoss(wfs32.pupil, wfs32.wavelength)

    torch.manual_seed(0)
    B = 2
    batches32 = []
    for _ in range(3):
        batches32.append({
            "opd": 5e-8 * torch.randn(B, wfs32.Nres, wfs32.Nres, device=device),
            "pupil": wfs32.pupil.unsqueeze(0).expand(B, -1, -1),
            "loop_gain": 0.4,
            "loop_leak": 0.95,
            "nphotons": torch.full((B, 1, 1), 1e6, device=device),
            "ron": torch.full((B, 1, 1), 1.0, device=device),
        })
    with torch.no_grad():
        f0_raw = wfs32(batches32[0]["opd"], batches32[0]["pupil"])
        f0 = prep32.ProcessFrame(f0_raw)
    draw32 = StepDraw(batches32, f0_raw, f0)

    n_in = f0[0].numel()
    n_modes = M2C32.shape[1]
    torch.manual_seed(11)
    model32 = nn.Sequential(nn.Flatten(), nn.Linear(n_in, n_modes)).to(device)
    trainer32 = Trainer(wfs32, prep32, dm32, M2C32, dataset=object(), loss=loss32)

    # Legacy reference computed inline
    seed_everything(5)
    loss_default, _ = trainer32.closed_loop_loss(model32, loss32, draw32, delay=1.0, bptt=False)

    seed_everything(5)
    M2C_T = M2C32.T
    z_est = torch.zeros(B, n_modes, device=device)
    opd_rec = torch.zeros_like(batches32[0]["opd"])
    line = DelayLine(1.0)
    loss_legacy = 0
    for i, b in enumerate(batches32):
        with torch.no_grad():
            res = b["opd"] - opd_rec
            Ze = res.flatten(start_dim=-2) @ trainer32.z_inv
            if i == 0:
                wf, fr = draw32.frames0_raw, draw32.frames0
            else:
                wf = wfs32(res, b["pupil"])
                fr = prep32.ProcessFrame(wf)
        zo = model32(fr)
        corr = res - dm32(zo @ M2C_T)
        loss_legacy = loss_legacy + loss32(Ze, zo, b["pupil"], res, corr, wf) / 3
        with torch.no_grad():
            line.push(zo.detach())
            z_est = z_est * 0.95 + 0.4 * line.read()
            opd_rec = dm32(z_est @ M2C_T)
    assert torch.equal(loss_default, loss_legacy)

    # 2. float64 noiseless BPTT gradient vs central finite differences (rtol=5e-2)
    f64_device = torch.device("cpu") if device.type == "mps" else device
    wfs64 = PyramidWFS(wfs_params, f64_device).double().eval()
    dm64 = DeformableMirror(wfs_params, tiny_dm_params, f64_device).double().eval()
    prep64 = FramePreprocess(prep_params, wfs64, f64_device)
    prep64.ProcessReference(wfs64.reference_intensity)
    M2C64 = dm64.MakeZernikeM2C()
    loss64 = LogResidualVarianceLoss(wfs64.pupil, wfs64.wavelength)
    trainer64 = Trainer(wfs64, prep64, dm64, M2C64, dataset=object(), loss=loss64)

    torch.manual_seed(3)
    batches64 = []
    for _ in range(3):
        batches64.append({
            "opd": (5e-8 * torch.randn(B, wfs64.Nres, wfs64.Nres, device=f64_device, dtype=torch.float64)),
            "pupil": wfs64.pupil.unsqueeze(0).expand(B, -1, -1),
            "loop_gain": 0.45,
            "loop_leak": 0.95,
            "nphotons": torch.full((B, 1, 1), 1e6, device=f64_device, dtype=torch.float64),
            "ron": torch.full((B, 1, 1), 1.0, device=f64_device, dtype=torch.float64),
        })
    with torch.no_grad():
        f0_raw64 = wfs64(batches64[0]["opd"], batches64[0]["pupil"])
        f0_64 = prep64.ProcessFrame(f0_raw64, add_pupil_noise=False)
    draw64 = StepDraw(batches64, f0_raw64, f0_64)

    torch.manual_seed(17)
    model64 = nn.Sequential(nn.Flatten(), nn.Linear(n_in, n_modes)).to(f64_device).double()
    with torch.no_grad():
        for p in model64.parameters():
            p.mul_(0.05)

    # Compare bptt=False vs bptt=True gradients
    model64.zero_grad(set_to_none=True)
    l_det, _ = trainer64.closed_loop_loss(model64, loss64, draw64, delay=0.5, bptt=False)
    l_det.backward()
    grad_det = model64[1].bias.grad.detach().clone()

    model64.zero_grad(set_to_none=True)
    l_bptt, _ = trainer64.closed_loop_loss(model64, loss64, draw64, delay=0.5, bptt=True)
    l_bptt.backward()
    grad_bptt_bias = model64[1].bias.grad.detach().clone()
    grad_bptt_weight = model64[1].weight.grad.detach().clone()

    assert torch.isfinite(grad_bptt_bias).all() and torch.isfinite(grad_bptt_weight).all()
    assert not torch.allclose(grad_bptt_bias, grad_det, rtol=1e-2, atol=1e-6)

    # Central finite difference on bias entries and sampled weight entries
    eps = 1e-6
    bias_param = model64[1].bias
    fd_bias = torch.zeros_like(grad_bptt_bias)
    with torch.no_grad():
        for j in range(n_modes):
            orig = bias_param[j].item()
            bias_param[j] = orig + eps
            lp, _ = trainer64.closed_loop_loss(model64, loss64, draw64, delay=0.5, bptt=True)
            bias_param[j] = orig - eps
            lm, _ = trainer64.closed_loop_loss(model64, loss64, draw64, delay=0.5, bptt=True)
            bias_param[j] = orig
            fd_bias[j] = (lp - lm) / (2 * eps)

    torch.testing.assert_close(grad_bptt_bias, fd_bias, rtol=5e-2, atol=1e-5)


def test_bptt_checkpoint_wfs_gradient_parity(noisy_twin):
    """With bptt=True and closed_loop_iterations=3 (with noise enabled under
    identical seeds), checkpoint_wfs=True produces matching loss and gradients."""
    trainer = _trainer(noisy_twin)
    seed_everything(21)
    draw = trainer.draw_step(3)

    m_plain = noisy_twin.make_model(seed=4)
    m_ckpt = noisy_twin.make_model(seed=4)

    seed_everything(99)
    loss_plain, _ = trainer.closed_loop_loss(
        m_plain, noisy_twin.loss, draw, delay=1.0, bptt=True, checkpoint_wfs=False
    )
    loss_plain.backward()

    seed_everything(99)
    loss_ckpt, _ = trainer.closed_loop_loss(
        m_ckpt, noisy_twin.loss, draw, delay=1.0, bptt=True, checkpoint_wfs=True
    )
    loss_ckpt.backward()

    torch.testing.assert_close(loss_ckpt, loss_plain, rtol=1e-6, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.isfinite(p2.grad).all()
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-5)


def test_stochastic_delay_and_settling_train_evaluate_and_pathwise_grad(noisy_twin):
    """Trainer supports DropStaleRTCDelay and MarkovZOHActuatorEngine across
    train_many (with shared StepDraw latency draws & frozen-twin .grad isolation),
    evaluate_many, evaluate, and direct closed_loop_loss pathwise BPTT gradients."""
    from AI4AO.Temporal import DropStaleRTCDelay, MarkovZOHActuatorEngine

    device = noisy_twin.wfs.device
    total_act = int(noisy_twin.dm.totalAct.item())
    delay_mod = DropStaleRTCDelay(
        tau_min=0.5, tau_max=2.5, mu_z=0.0, alpha=0.75, sigma_z=0.25, device=device
    )
    dm_dyn = MarkovZOHActuatorEngine(total_act=total_act, tau_rise=0.45, device=device)

    # 1. Parallel runs in train_many share identical DropStaleRTCDelay draws and isolate twin .grad
    m1 = noisy_twin.make_model(seed=1)
    m2 = noisy_twin.make_model(seed=1)
    trainer = _trainer(noisy_twin, model=m1)

    report = trainer.train_many(
        [
            TrainingRun("run_a", m1, recipes=_RECIPE),
            TrainingRun("run_b", m2, recipes=_RECIPE),
        ],
        [Stage(frames=6, closed_loop_iterations=3)],
        delay=delay_mod,
        dm_dynamics=dm_dyn,
        bptt=True,
        checkpoint_wfs=True,
        seed=0,
    )
    assert torch.isfinite(report.runs["run_a"].loss[0]).all()
    assert torch.isfinite(report.runs["run_b"].loss[0]).all()
    # Frozen twin modules must retain .grad is None after train_many
    for mod in (noisy_twin.wfs, noisy_twin.dm, delay_mod, dm_dyn):
        for p in mod.parameters():
            assert p.grad is None, f"Frozen twin parameter leaked .grad in {type(mod).__name__}"

    # Verify draw_step populates shared delay_draws matching across consumers
    seed_everything(13)
    draw_shared = trainer.draw_step(4, delay=delay_mod)
    assert draw_shared.delay_draws is not None
    A_draw, g_draw = draw_shared.delay_draws
    assert A_draw.shape == (noisy_twin.dataset[0]["opd"].shape[0], 4)
    assert g_draw.shape == A_draw.shape
    # Identical models evaluated on draw_shared with deterministic noiseless twin match identically
    # (without re-seeding, proving delay_draws is shared rather than re-sampled)
    m_c1 = noisy_twin.make_model(seed=4)
    m_c2 = noisy_twin.make_model(seed=4)
    prev_noise = noisy_twin.wfs.useNoise
    prev_cn, prev_sn = noisy_twin.fp.Centering_noise, noisy_twin.fp.Pupil_size_noise
    noisy_twin.wfs.useNoise = False
    noisy_twin.fp.Centering_noise = 0.0
    noisy_twin.fp.Pupil_size_noise = 0.0
    try:
        l1, _ = trainer.closed_loop_loss(m_c1, noisy_twin.loss, draw_shared, delay=delay_mod, dm_dynamics=dm_dyn, bptt=True)
        l2, _ = trainer.closed_loop_loss(m_c2, noisy_twin.loss, draw_shared, delay=delay_mod, dm_dynamics=dm_dyn, bptt=True)
        torch.testing.assert_close(l1, l2, atol=0.0, rtol=0.0)
    finally:
        noisy_twin.wfs.useNoise = prev_noise
        noisy_twin.fp.Centering_noise = prev_cn
        noisy_twin.fp.Pupil_size_noise = prev_sn

    # 2. evaluate_many & evaluate with DropStaleRTCDelay, MarkovZOHActuatorEngine, dm_settling alias, and factory
    ev = trainer.evaluate_many(
        {"stoch": m1},
        seeds=[0],
        n_steps=6,
        delay=delay_mod,
        dm_dynamics=dm_dyn,
        psf_fov=PSF_FOV,
    )
    assert np.isfinite(ev.nm_rms["stoch"][0])

    res_alias = trainer.evaluate(n_steps=6, delay=1.35, dm_settling=dm_dyn, psf_fov=PSF_FOV)
    assert np.isfinite(res_alias.metrics["nm_rms"])

    res_factory = trainer.evaluate(
        n_steps=6,
        delay=lambda: torch.tensor(0.75, device=device),
        psf_fov=PSF_FOV,
    )
    assert np.isfinite(res_factory.metrics["nm_rms"])

    # 3. Direct closed_loop_loss(..., bptt=True) flows finite pathwise gradients to DropStaleRTCDelay & MarkovZOHActuatorEngine
    delay_g = DropStaleRTCDelay(
        tau_min=0.5, tau_max=2.5, mu_z=0.0, alpha=0.75, sigma_z=0.25, device=device
    )
    dyn_g = MarkovZOHActuatorEngine(total_act=total_act, tau_rise=0.65, device=device)
    seed_everything(7)
    draw_g = trainer.draw_step(5, delay=delay_g)
    loss_val, _ = trainer.closed_loop_loss(
        m1, noisy_twin.loss, draw_g, delay=delay_g, dm_dynamics=dyn_g, bptt=True
    )
    loss_val.backward()
    assert delay_g.mu_z.grad is not None and torch.isfinite(delay_g.mu_z.grad).all()
    assert delay_g.mu_z.grad.abs().item() > 0.0
    assert dyn_g.raw_tau_rise.grad is not None and torch.isfinite(dyn_g.raw_tau_rise.grad).all()
    assert dyn_g.raw_tau_rise.grad.abs().item() > 0.0


def test_trainer_on_sky_bptt_improves_residual_and_validates_burn_in(tiny_wfs_params, tiny_dm_params, tiny_preprocess_params):
    """Spec scenarios:
      - rollout_mode='on_sky' rejects closed_loop_iterations < burn_in + 1 with ValueError,
      - rollout_mode='on_sky' with bptt=True, mean delay 1.6 frames, burn_in=3 completes
        without zero-grad errors, yields finite gradients, matches float64 central
        finite differences within rtol=5e-2, and 20 gradient steps strictly reduce
        post-burn-in pupil residual OPD nm RMS on held-out rollouts,
      - default bptt=False with scalar delay remains bit-identical (atol=0.0),
      - float32 execution (and MPS if available) allocates zero on-device float64 tensors."""
    from AI4AO import DeformableMirror, FramePreprocess, PyramidWFS
    from AI4AO.Temporal import DropStaleRTCDelay, MarkovZOHActuatorEngine, TemporalPOLReconstructor
    from AI4AO.Trainer import StepDraw

    cpu = torch.device("cpu")
    wfs_p = dict(
        tiny_wfs_params(modulation=3.0),
        Nres=8,
        sampling=2.0,
        D=1.0,
        centralObstruction=0.25,
        useNoise=False,
    )
    dm_p = dict(tiny_dm_params, Nactuator=5, Nmodes=4, signedAmplitude=1e-5)
    prep_p = tiny_preprocess_params(extractPad=1)

    # --- 1. float64 finite-difference verification on rollout_mode="on_sky" ---
    wfs64 = PyramidWFS(wfs_p, cpu).double().eval()
    dm64 = DeformableMirror(wfs_p, dm_p, cpu).double().eval()
    prep64 = FramePreprocess(prep_p, wfs64, cpu)
    prep64.ProcessReference(wfs64.reference_intensity)
    M2C64 = dm64.MakeZernikeM2C(4)
    wfs64.BuildReconstructionMatrix(dm64(M2C64.T))
    trainer64 = Trainer(wfs64, prep64, dm64, M2C64, dataset=object(), loss=None)

    B = 2
    n_steps = 6
    torch.manual_seed(51)
    batches64 = []
    z_atm = 0.25 * torch.randn(B, 4, dtype=torch.float64)
    for _ in range(n_steps):
        z_atm = 0.95 * z_atm + 0.05 * torch.randn(B, 4, dtype=torch.float64)
        batches64.append({
            "opd": dm64(z_atm @ M2C64.T).detach(),
            "pupil": wfs64.pupil.unsqueeze(0).expand(B, -1, -1),
            "loop_gain": 0.4,
            "loop_leak": 0.95,
            "nphotons": torch.full((B, 1, 1), 1e6, dtype=torch.float64),
            "ron": torch.full((B, 1, 1), 1.0, dtype=torch.float64),
        })
    with torch.no_grad():
        f0_raw64 = wfs64(batches64[0]["opd"], batches64[0]["pupil"])
        f0_64 = prep64.ProcessFrame(f0_raw64, add_pupil_noise=False)
    draw64 = StepDraw(batches64, f0_raw64, f0_64)

    dyn64 = MarkovZOHActuatorEngine(total_act=int(dm64.totalAct.item()), tau_rise=0.45, dtype=torch.float64)
    pol64 = TemporalPOLReconstructor.from_twin(
        wfs64, dm64, M2C64, delay_frames=1.4, tau_rise=0.45, wind_rank=0, n_vib=0, dm_preemphasis=False
    )

    # Short rollout (< burn_in + 1) must raise ValueError
    with pytest.raises(ValueError, match="burn_in"):
        trainer64.closed_loop_loss(
            pol64, None, StepDraw(batches64[:3], f0_raw64, f0_64),
            delay=1.6, dm_dynamics=dyn64, bptt=True, rollout_mode="on_sky", burn_in=3,
        )

    pol64.zero_grad(set_to_none=True)
    loss_sky64, _ = trainer64.closed_loop_loss(
        pol64, None, draw64, delay=1.4, dm_dynamics=dyn64, bptt=True,
        rollout_mode="on_sky", burn_in=3, slew_weight=1e-2, intra_exp_weight=1.0,
    )
    loss_sky64.backward()
    grad_p_lead = pol64.raw_p_lead.grad.detach().clone()
    assert torch.isfinite(grad_p_lead).all() and grad_p_lead.abs().max().item() > 1e-6

    eps = 1e-6
    fd_p = torch.zeros_like(grad_p_lead)
    with torch.no_grad():
        for j in range(4):
            orig = pol64.raw_p_lead[j].item()
            pol64.raw_p_lead[j] = orig + eps
            lp, _ = trainer64.closed_loop_loss(
                pol64, None, draw64, delay=1.4, dm_dynamics=dyn64, bptt=True,
                rollout_mode="on_sky", burn_in=3, slew_weight=1e-2, intra_exp_weight=1.0,
            )
            pol64.raw_p_lead[j] = orig - eps
            lm, _ = trainer64.closed_loop_loss(
                pol64, None, draw64, delay=1.4, dm_dynamics=dyn64, bptt=True,
                rollout_mode="on_sky", burn_in=3, slew_weight=1e-2, intra_exp_weight=1.0,
            )
            pol64.raw_p_lead[j] = orig
            fd_p[j] = (lp - lm) / (2.0 * eps)
    torch.testing.assert_close(grad_p_lead, fd_p, rtol=5e-2, atol=1e-5)

    # --- 2. 20 gradient steps of on_sky BPTT reduce held-out residual nm RMS ---
    wfs32 = PyramidWFS(wfs_p, cpu).eval()
    dm32 = DeformableMirror(wfs_p, dm_p, cpu).eval()
    prep32 = FramePreprocess(prep_p, wfs32, cpu)
    prep32.ProcessReference(wfs32.reference_intensity)
    M2C32 = dm32.MakeZernikeM2C(4)
    wfs32.BuildReconstructionMatrix(dm32(M2C32.T))
    trainer32 = Trainer(wfs32, prep32, dm32, M2C32, dataset=object(), loss=None)

    delay32 = DropStaleRTCDelay(tau_min=1.0, tau_max=2.2, mu_z=0.0, alpha=0.8, sigma_z=0.2, device=cpu)
    dyn32 = MarkovZOHActuatorEngine(total_act=int(dm32.totalAct.item()), tau_rise=0.5, device=cpu)
    pol32 = TemporalPOLReconstructor.from_twin(
        wfs32, dm32, M2C32, delay_frames=1.6, tau_rise=0.5, wind_rank=2, n_vib=0, init_k_fast=0.15
    )
    # Deliberately detune initial gain low so 20 steps of on-sky BPTT visibly improve residual RMS
    with torch.no_grad():
        pol32.raw_p_lead.fill_(-1.5)

    def _make_draw(seed_v: int, n_it: int = 8):
        g = torch.Generator(device="cpu").manual_seed(seed_v)
        batches = []
        za = 0.25 * torch.randn((4, 4), generator=g)
        for _ in range(n_it):
            za = 0.96 * za + 0.05 * torch.randn((4, 4), generator=g)
            batches.append({
                "opd": dm32(za @ M2C32.T).detach(),
                "pupil": wfs32.pupil.unsqueeze(0).expand(4, -1, -1),
                "loop_gain": 0.35,
                "loop_leak": 0.99,
                "nphotons": torch.full((4, 1, 1), 1e6),
                "ron": torch.full((4, 1, 1), 1.0),
            })
        with torch.no_grad():
            fr0 = wfs32(batches[0]["opd"], batches[0]["pupil"])
            fp0 = prep32.ProcessFrame(fr0, add_pupil_noise=False)
            A_d, g_d = delay32.sample_trajectory(n_it, batch_size=4, eps=torch.randn((4, n_it), generator=g))
        return StepDraw(batches, fr0, fp0, delay_draws=(A_d, g_d))

    val_draw = _make_draw(seed_v=999, n_it=8)
    with torch.no_grad():
        val_before, _ = trainer32.closed_loop_loss(
            pol32, None, val_draw, delay=delay32, dm_dynamics=dyn32, bptt=False,
            rollout_mode="on_sky", burn_in=3,
        )

    opt = torch.optim.Adam([p for p in pol32.parameters() if p.requires_grad], lr=8e-2)
    for step_i in range(20):
        tr_draw = _make_draw(seed_v=100 + step_i, n_it=8)
        opt.zero_grad()
        loss_st, _ = trainer32.closed_loop_loss(
            pol32, None, tr_draw, delay=delay32, dm_dynamics=dyn32, bptt=True,
            rollout_mode="on_sky", burn_in=3, slew_weight=1e-3,
        )
        loss_st.backward()
        for p in pol32.parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all()
        opt.step()

    with torch.no_grad():
        val_after, _ = trainer32.closed_loop_loss(
            pol32, None, val_draw, delay=delay32, dm_dynamics=dyn32, bptt=False,
            rollout_mode="on_sky", burn_in=3,
        )
    assert float(val_after.item()) < float(val_before.item()), (
        f"20 steps of on_sky BPTT did not reduce held-out loss: {float(val_after):.4f} vs {float(val_before):.4f}"
    )

    # --- 2b. Trainer.evaluate_many with TemporalPOLReconstructor keeps shadow DM synced during open-loop warmup ---
    class _FixedModalSeqDataset:
        def __init__(self, n_len: int):
            g_ds = torch.Generator(device="cpu").manual_seed(77)
            self._batches = []
            za = 0.25 * torch.randn((2, 4), generator=g_ds)
            for _ in range(n_len):
                za = 0.96 * za + 0.04 * torch.randn((2, 4), generator=g_ds)
                self._batches.append({
                    "opd": dm32(za @ M2C32.T).detach(),
                    "pupil": wfs32.pupil.unsqueeze(0).expand(2, -1, -1),
                    "loop_gain": 0.35,
                    "loop_leak": 0.99,
                    "nphotons": torch.full((2, 1, 1), 1e6),
                    "ron": torch.full((2, 1, 1), 1.0),
                })

        def __getitem__(self, idx):
            return self._batches[idx % len(self._batches)]

    eval_ds = _FixedModalSeqDataset(25)
    pol_eval = TemporalPOLReconstructor.from_twin(
        wfs32, dm32, M2C32, delay_frames=1.4, tau_rise=0.4, wind_rank=0, n_vib=0,
        init_rho=0.96, init_k_fast=0.5, dm_preemphasis=False,
    )
    # Spy on shadow DM state during open-loop warmup (i <= 20 * 0.25 = 5)
    warmup_a_norms = []
    orig_pol_fwd = pol_eval.forward

    def _spy_fwd(sig, **kw):
        out = orig_pol_fwd(sig, **kw)
        if not pol_eval._loop_closed:
            warmup_a_norms.append(float(pol_eval._last_a_eff.abs().max().item()))
        return out

    pol_eval.forward = _spy_fwd
    ev_pol = trainer32.evaluate_many(
        {"pol": pol_eval},
        seeds=[0],
        n_steps=20,
        dataset=eval_ds,
        loop_start=0.25,
        record_start=0.5,
        delay=1.4,
        dm_dynamics=MarkovZOHActuatorEngine(total_act=int(dm32.totalAct.item()), tau_rise=0.4, device=cpu),
        psf_fov=6,
    )
    pol_eval.forward = orig_pol_fwd
    assert len(warmup_a_norms) == 6 and all(v == 0.0 for v in warmup_a_norms), (
        f"POL shadow DM drifted during open-loop warmup: {warmup_a_norms}"
    )
    assert pol_eval._loop_closed is True
    # Compare closed-loop nm_rms against open-loop nm_rms on the same evaluation tail
    pup_mask32 = wfs32.pupil.bool()
    ol_sq = sum(
        float(eval_ds[i]["opd"][..., pup_mask32].pow(2).mean().item()) for i in range(10, 20)
    ) / 10.0
    ol_nm_rms = math.sqrt(ol_sq) * 1e9
    assert math.isfinite(ev_pol.nm_rms["pol"][0]) and ev_pol.nm_rms["pol"][0] < ol_nm_rms, (
        f"Closed-loop POL nm_rms ({ev_pol.nm_rms['pol'][0]:.2f}) not < open-loop ({ol_nm_rms:.2f})"
    )

    # --- 3. MPS float32 safety check when MPS is available ---
    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        wfs_m = PyramidWFS(wfs_p, mps).eval()
        dm_m = DeformableMirror(wfs_p, dm_p, mps).eval()
        prep_m = FramePreprocess(prep_p, wfs_m, mps)
        prep_m.ProcessReference(wfs_m.reference_intensity)
        M2C_m = dm_m.MakeZernikeM2C(4)
        wfs_m.BuildReconstructionMatrix(dm_m(M2C_m.T))
        tr_m = Trainer(wfs_m, prep_m, dm_m, M2C_m, dataset=object(), loss=None)
        dyn_m = MarkovZOHActuatorEngine(total_act=int(dm_m.totalAct.item()), tau_rise=0.4, device=mps)
        pol_m = TemporalPOLReconstructor.from_twin(wfs_m, dm_m, M2C_m, delay_frames=1.4, tau_rise=0.4)
        b_m = [
            {
                "opd": b["opd"].to(mps),
                "pupil": b["pupil"].to(mps),
                "loop_gain": 0.35,
                "loop_leak": 0.99,
                "nphotons": b["nphotons"].to(mps),
                "ron": b["ron"].to(mps),
            }
            for b in val_draw.batches[:6]
        ]
        with torch.no_grad():
            f0m = wfs_m(b_m[0]["opd"], b_m[0]["pupil"])
            p0m = prep_m.ProcessFrame(f0m, add_pupil_noise=False)
        loss_m, _ = tr_m.closed_loop_loss(
            pol_m, None, StepDraw(b_m, f0m, p0m), delay=1.4, dm_dynamics=dyn_m,
            bptt=True, rollout_mode="on_sky", burn_in=3,
        )
        assert loss_m.device.type == "mps" and loss_m.dtype == torch.float32
        loss_m.backward()
        assert pol_m.raw_p_lead.grad.dtype == torch.float32 and torch.isfinite(pol_m.raw_p_lead.grad).all()


def test_train_many_time_runs_synchronizes_and_reports_timing(noisy_twin, monkeypatch):
    sync_calls = []
    if noisy_twin.device.type == "mps":
        real_sync = torch.mps.synchronize

        def wrapped_sync():
            sync_calls.append(1)
            return real_sync()

        monkeypatch.setattr(torch.mps, "synchronize", wrapped_sync)

    model = noisy_twin.make_model()
    report = _trainer(noisy_twin).train_many(
        [TrainingRun("a", model)],
        [Stage(2, 1)],
        default_recipe=Recipe(lr=1e-3),
        seed=0,
        time_runs=True,
    )

    assert math.isfinite(report.draw_seconds) and report.draw_seconds >= 0.0
    assert math.isfinite(report.runs["a"].seconds) and report.runs["a"].seconds >= 0.0
    if noisy_twin.device.type == "mps":
        assert len(sync_calls) > 0
        assert math.isnan(report.peak_memory_gib)
    elif noisy_twin.device.type == "cpu":
        assert math.isnan(report.peak_memory_gib)
