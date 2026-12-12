"""Reconstruction-specific `Model` class(es)."""

from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import softplus

from graphnet.models.task import StandardLearnedTask
from graphnet.utilities.maths import eps_like


class AzimuthReconstructionWithKappa(StandardLearnedTask):
    """Reconstructs azimuthal angle and associated kappa (1/var)."""

    # Requires two features: untransformed points in (x,y)-space.
    default_target_labels = ["azimuth"]
    default_prediction_labels = ["azimuth_pred", "azimuth_kappa"]
    nb_inputs = 2

    def _forward(self, x: Tensor) -> Tensor:
        # Transform outputs to angle and prepare prediction
        kappa = torch.linalg.vector_norm(x, dim=1) + eps_like(x)
        angle = torch.atan2(x[:, 1], x[:, 0])
        angle = torch.where(
            angle < 0, angle + 2 * np.pi, angle
        )  # atan(y,x) -> [-pi, pi]
        return torch.stack((angle, kappa), dim=1)


class AzimuthReconstruction(AzimuthReconstructionWithKappa):
    """Reconstructs azimuthal angle."""

    # Requires two features: untransformed points in (x,y)-space.
    default_target_labels = ["azimuth"]
    default_prediction_labels = ["azimuth_pred"]
    nb_inputs = 2

    def _forward(self, x: Tensor) -> Tensor:
        # Transform outputs to angle and prepare prediction
        res = super()._forward(x)
        angle = res[:, 0].unsqueeze(1)
        kappa = res[:, 1]
        sigma = torch.sqrt(1.0 / kappa)
        beta = 1e-3
        kl_loss = torch.mean(sigma**2 - torch.log(sigma) - 1)
        self._regularisation_loss += beta * kl_loss
        return angle


class DirectionReconstruction(StandardLearnedTask):
    """Reconstructs direction as a unit vector."""

    # Requires three features: untransformed points in (x,y,z)-space.
    default_target_labels = ["direction"]  # contains dir_x, dir_y, dir_z
    # see Direction label in /src/graphnet/training/labels.py
    default_prediction_labels = ["dir_x_pred", "dir_y_pred", "dir_z_pred"]
    nb_inputs = 3

    def _forward(self, x: Tensor) -> Tensor:
        return x / torch.linalg.vector_norm(x, dim=1, keepdim=True)


class DirectionReconstructionWithUncertainty(StandardLearnedTask):
    """Reconstructs direction as a unit vector with uncertainty."""

    def __init__(self, *args, transform_uncertainty=None, **kwargs):
        """Initialise DirectionReconstruction.

        Args:
            transform_uncertainty: Function to transform uncertainty (sigma).
        """
        self.transform_uncertainty = transform_uncertainty

        super().__init__(*args, **kwargs)

    default_target_labels = ["direction"]  # contains dir_x, dir_y, dir_z
    default_prediction_labels = [
        "dir_x_pred",
        "dir_y_pred",
        "dir_z_pred",
        "direction_sigma",
    ]
    nb_inputs = 4

    def _forward(self, x: Tensor) -> Tensor:
        sigma = x[:, -1]
        if self.transform_uncertainty is not None:
            sigma = self.transform_uncertainty(sigma)
        x = x[:, :-1]
        x = (x.T / torch.linalg.vector_norm(x, dim=1)).T
        return torch.hstack((x, sigma.unsqueeze(1)))


class DirectionReconstructionWithKappa(StandardLearnedTask):
    """Reconstructs direction with kappa from the 3D-vMF distribution."""

    # Requires three features: untransformed points in (x,y,z)-space.
    default_target_labels = ["direction"]  # contains dir_x, dir_y, dir_z
    # see Direction label in /src/graphnet/training/labels.py
    default_prediction_labels = [
        "dir_x_pred",
        "dir_y_pred",
        "dir_z_pred",
        "direction_kappa",
    ]

    def __init__(
        self,
        *args: Any,
        scaling: bool = False,
        sinh_scaling: bool = False,
        kappa_output: bool = False,
        shape_output: bool = False,
        **kwargs: Any,
    ):
        """Construct `DirectionReconstructionWithKappa`.

        Args:
            scaling: If True, the predicted magnitude `k` is mapped to
                `k + k**2`, widening its dynamic range for losses (such as
                `spCauchyLoss`) that derive a concentration from it.
            sinh_scaling: If True, the (optionally `scaling`-mapped) kappa
                is mapped to `sinh(min(k, 30))`.
            kappa_output: If True, the concentration has an output of its
                own: the task takes four inputs, the direction is the
                normalized first three and `k = exp(fourth)`. Otherwise `k`
                is the norm of the three direction inputs, which couples
                the predicted confidence to the direction output.
            shape_output: If True (requires `kappa_output`), a fifth output
                gives a tail index `gamma = 1 + exp(fifth)` in
                [1.1, 31], e.g. for `KingLoss`. A zero output gives
                `gamma = 2`, the spherical Cauchy.
        """
        assert not (
            (scaling or sinh_scaling) and kappa_output
        ), "`scaling` only applies to a kappa taken from the norm."
        assert (
            kappa_output or not shape_output
        ), "`shape_output` requires `kappa_output`."
        self._scaling = scaling
        self._sinh_scaling = sinh_scaling
        self._kappa_output = kappa_output
        self._shape_output = shape_output
        if shape_output:
            self.default_prediction_labels = self.default_prediction_labels + [
                "direction_gamma"
            ]
        super().__init__(*args, **kwargs)

    @property
    def nb_inputs(self) -> int:
        """Return number of inputs assumed by task."""
        if self._kappa_output:
            return 5 if self._shape_output else 4
        return 3

    def _forward(self, x: Tensor) -> Tensor:
        if self._kappa_output:
            direction = torch.nn.functional.normalize(x[:, :3], dim=1)
            kappa = torch.exp(x[:, 3].clamp(min=-20.0, max=20.0))
            outputs = [direction, kappa.unsqueeze(1)]
            if self._shape_output:
                # gamma - 1 in [0.1, 30]
                gamma = 1 + torch.exp(
                    x[:, 4].clamp(min=np.log(0.1), max=np.log(30.0))
                )
                outputs.append(gamma.unsqueeze(1))
            return torch.cat(outputs, dim=1)
        # Transform outputs to angle and prepare prediction
        kappa = torch.linalg.vector_norm(x, dim=1) + eps_like(x)
        vec_x = x[:, 0] / kappa
        vec_y = x[:, 1] / kappa
        vec_z = x[:, 2] / kappa
        if self._scaling:
            kappa = kappa + kappa**2
        if self._sinh_scaling:
            kappa = torch.sinh(torch.clamp(kappa, max=30.0))
        return torch.stack((vec_x, vec_y, vec_z, kappa), dim=1)


class ZenithReconstruction(StandardLearnedTask):
    """Reconstructs zenith angle."""

    # Requires two features: zenith angle itself.
    default_target_labels = ["zenith"]
    default_prediction_labels = ["zenith_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Transform outputs to angle and prepare prediction
        return torch.sigmoid(x[:, :1]) * np.pi


class ZenithReconstructionWithKappa(ZenithReconstruction):
    """Reconstructs zenith angle and associated kappa (1/var)."""

    # Requires one feature in addition to `ZenithReconstruction`:
    # kappa (unceratinty; 1/variance).
    default_target_labels = ["zenith"]
    default_prediction_labels = ["zenith_pred", "zenith_kappa"]
    nb_inputs = 2

    def _forward(self, x: Tensor) -> Tensor:
        # Transform outputs to angle and prepare prediction
        angle = super()._forward(x[:, :1]).squeeze(1)
        kappa = torch.abs(x[:, 1]) + eps_like(x)
        return torch.stack((angle, kappa), dim=1)


class EnergyReconstruction(StandardLearnedTask):
    """Reconstructs energy using stable method."""

    # Requires one feature: untransformed energy
    default_target_labels = ["energy"]
    default_prediction_labels = ["energy_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Transform to positive energy domain avoiding `-inf` in `log10`
        # Transform, thereby preventing overflow and underflow error.
        return torch.nn.functional.softplus(x, beta=0.05) + eps_like(x)


class EnergyReconstructionWithPower(StandardLearnedTask):
    """Reconstructs energy."""

    # Requires one feature: untransformed energy
    default_target_labels = ["energy"]
    default_prediction_labels = ["energy_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Transform energy
        return torch.pow(10, x[:, 0] + 1.0).unsqueeze(1)


class EnergyTCReconstruction(StandardLearnedTask):
    """Reconstructs track and cascade energies using stable method."""

    # Requires two features: untransformed energy for track and cascade
    default_target_labels = ["energy_track", "energy_cascade"]
    default_prediction_labels = ["energy_track_pred", "energy_cascade_pred"]
    nb_inputs = 2

    def _forward(self, x: Tensor) -> Tensor:
        # Transform to positive energy domain avoiding `-inf` in `log10`
        # Transform, thereby preventing overflow and underflow error.
        x[:, 0] = torch.nn.functional.softplus(
            x[:, 0].clone(), beta=0.05
        ) + eps_like(x[:, 0].clone())
        x[:, 1] = torch.nn.functional.softplus(
            x[:, 1].clone(), beta=0.05
        ) + eps_like(x[:, 1].clone())
        return x


class EnergyReconstructionWithUncertainty(EnergyReconstruction):
    """Reconstructs energy and associated uncertainty (log(var))."""

    # Requires one feature in addition to `EnergyReconstruction`:
    # log-variance (uncertainty).
    default_target_labels = ["energy"]
    default_prediction_labels = ["energy_pred", "energy_sigma"]
    nb_inputs = 2

    def _forward(self, x: Tensor) -> Tensor:
        # Transform energy
        energy = super()._forward(x[:, :1]).squeeze(1)
        log_var = x[:, 1]
        pred = torch.stack((energy, log_var), dim=1)
        return pred


class VertexReconstruction(StandardLearnedTask):
    """Reconstructs vertex position and time."""

    # Requires four features, x, y, z, and t.
    default_target_labels = ["vertex"]
    default_prediction_labels = [
        "position_x_pred",
        "position_y_pred",
        "position_z_pred",
        "interaction_time_pred",
    ]
    nb_inputs = 4

    def _forward(self, x: Tensor) -> Tensor:
        # Scale xyz to roughly the right order of magnitude, leave time
        x[:, 0] = x[:, 0] * 1e2
        x[:, 1] = x[:, 1] * 1e2
        x[:, 2] = x[:, 2] * 1e2

        return x


class PositionReconstruction(StandardLearnedTask):
    """Reconstructs vertex position."""

    # Requires three features, x, y, and z.
    default_target_labels = ["position"]
    default_prediction_labels = [
        "position_x_pred",
        "position_y_pred",
        "position_z_pred",
    ]
    nb_inputs = 3

    def _forward(self, x: Tensor) -> Tensor:
        # Scale to roughly the right order of magnitude
        x[:, 0] = x[:, 0] * 1e2
        x[:, 1] = x[:, 1] * 1e2
        x[:, 2] = x[:, 2] * 1e2

        return x


class TimeReconstruction(StandardLearnedTask):
    """Reconstructs time."""

    # Requires one feature, time.
    default_target_labels = ["interaction_time"]
    default_prediction_labels = ["interaction_time_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Leave as it is
        return x


class InelasticityReconstruction(StandardLearnedTask):
    """Reconstructs interaction inelasticity.

    That is, 1-(track energy / hadronic energy).
    """

    # Requires one features: inelasticity itself
    default_target_labels = ["inelasticity"]
    default_prediction_labels = ["inelasticity_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Transform output to unit range
        return torch.sigmoid(x)


class VisibleInelasticityReconstruction(StandardLearnedTask):
    """Reconstructs interaction visible inelasticity.

    That is, 1-(visible track energy / visible hadronic energy).
    """

    # Requires one features: inelasticity itself
    default_target_labels = ["visible_inelasticity"]
    default_prediction_labels = ["visible_inelasticity_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Transform output to unit range
        return 0.5 * (torch.tanh(2.0 * x) + 1.0)


class PositiveLessThanOneReconstruction(StandardLearnedTask):
    """Reconstructs a value in the range [0, 1]."""

    # Requires one features: inelasticity itself
    default_target_labels = ["positive_less_than_one"]
    default_prediction_labels = ["positive_less_than_one_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Transform output to unit range
        return torch.sigmoid(x)


class PositiveLessThanOneWithUncertaintyReconstruction(StandardLearnedTask):
    """Reconstructs a value in the range [0, 1] with uncertainty."""

    # Requires one feature in addition to `PositiveLessThanOneReconstruction`:
    # sigma.
    default_target_labels = ["positive_less_than_one"]
    default_prediction_labels = [
        "positive_less_than_one_pred",
        "positive_less_than_one_sigma",
    ]
    nb_inputs = 2

    def _forward(self, x: Tensor) -> Tensor:
        # Transform output to unit range
        value = torch.sigmoid(x[:, 0])
        sig = torch.nn.functional.softplus(x[:, 1], beta=0.1)
        return torch.stack((value, sig), dim=1)


class GenericOneFeatureReconstruction(StandardLearnedTask):
    """Reconstructs a value using a generic one-feature model."""

    # Requires one feature
    default_target_labels = None
    default_prediction_labels = None
    # Must be set by the user
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Transform output to unit range
        return x


class BetaAlphaReconstruction(StandardLearnedTask):
    """Reconstructs a value in the range [0, 1] assuming a beta distribution.

    The output is a tuple of (alpha, beta) parameters.
    """

    # Requires one feature
    default_target_labels = None
    default_prediction_labels = [
        "alpha_pred",
        "beta_pred",
        "value_pred",
        "variance_pred",
    ]
    nb_inputs = 2

    def _forward(self, x: Tensor) -> Tensor:
        mean = torch.sigmoid(x[:, 0]).clamp(1e-4, 1 - 1e-4)
        precision = torch.exp(x[:, 1]).clamp(1e-4, 1e4)
        # Transform the output to be positive
        alpha = (mean * precision).clamp(min=1e-4)
        beta = ((1 - mean) * precision).clamp(min=1e-4)

        # calculate the predicted value as the mean of the beta distribution
        variance = mean * (1 - mean) / (precision + 1)
        return torch.stack((alpha, beta, mean, variance, precision), dim=1)


class MuonMultiplicityReconstruction(StandardLearnedTask):

    default_target_labels = ["deposited_muon_multiplicity"]
    default_prediction_labels = ["deposited_muon_multiplicity_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Leave as is
        return torch.nn.functional.softplus(x, beta=0.05)


class LateralSpreadReconstruction(StandardLearnedTask):

    default_target_labels = ["leading_rms_MCPE"]
    default_prediction_labels = ["leading_rms_MCPE_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Leave as is
        return torch.nn.functional.softplus(x, beta=0.05)


class StochasticityReconstruction(StandardLearnedTask):

    default_target_labels = ["stochasticity"]
    default_prediction_labels = ["stochasticity_pred"]
    nb_inputs = 1

    def _forward(self, x: Tensor) -> Tensor:
        # Leave as is
        return x


class DirectionReconstructionWithKing(StandardLearnedTask):
    """Reconstructs direction with a per-event King-function uncertainty.

    Pair with `KingLoss(width="sigma", tail="xi")`. Output columns are
    (dir_x, dir_y, dir_z, sigma [rad], xi), with tail weight xi = 1/gamma
    (xi -> 0: Gaussian/vMF; xi -> 1: heaviest tail).
    """

    default_target_labels = ["direction"]  # contains dir_x, dir_y, dir_z
    default_prediction_labels = [
        "dir_x_pred",
        "dir_y_pred",
        "dir_z_pred",
        "direction_sigma",
        "direction_xi",
    ]
    nb_inputs = 5

    def __init__(
        self,
        *args,
        sigma_min: float = 1e-4,
        xi_min: float = 1e-6,
        xi_max: float = 1.0 - 1e-3,
        **kwargs,
    ):
        """Initialise DirectionReconstructionWithKing.

        Args:
            sigma_min: Lower bound on sigma in radians.
            xi_min: Lower bound on xi = 1/gamma (> 0).
            xi_max: Upper bound on xi (< 1, where the planar King function
                stops being normalisable).
        """
        assert sigma_min > 0.0 and 0.0 < xi_min < xi_max < 1.0
        super().__init__(*args, **kwargs)
        self._sigma_min = sigma_min
        self._xi_min = xi_min
        self._xi_max = xi_max

    def _forward(self, x: Tensor) -> Tensor:
        direction = x[:, :3]
        direction = direction / (
            torch.linalg.vector_norm(direction, dim=1, keepdim=True)
            + eps_like(x)
        )
        # softplus behaves like exp for small values, so sigma is effectively
        # learned in log-space across orders of magnitude.
        sigma = softplus(x[:, 3]) + self._sigma_min
        # Linear sigmoid map; sigmoid(0) gives xi ~ 0.5 (gamma ~ 2).
        xi = self._xi_min + (self._xi_max - self._xi_min) * torch.sigmoid(
            x[:, 4]
        )
        return torch.cat(
            [direction, sigma.unsqueeze(1), xi.unsqueeze(1)], dim=1
        )
