"""Training-only objectives for the 50-class factorial study."""

import math

import torch
from birdcam_factorial_teacher import REGION_COUNT, SCALES, grid_cells
from birdtrace_kd_loss import logit_loss, relational_loss
from torch import nn
from torch.nn import functional as F


def pooled_regions(spatial):
    """Cascade the official 4×4 pyramid into 2×2, then return both in raster order."""
    if spatial.ndim != 4:
        raise ValueError("Student spatial features must be BCHW")
    height, width = spatial.shape[-2:]
    # Explicit window means also work with deterministic CUDA backward for 7×7 maps.
    fine = torch.stack(
        [
            spatial[:, :, rows, cols].mean((-1, -2))
            for rows, cols in grid_cells(height, width, 4)
        ],
        dim=1,
    )
    batch, _, channels = fine.shape
    coarse = fine.reshape(batch, 2, 2, 2, 2, channels).mean((2, 4))
    return torch.cat((coarse.reshape(batch, 4, channels), fine), dim=1)


def student_local_logits(spatial, classifier):
    """Use MobileNetV2's learned linear head for local pooling without local dropout."""
    projection = classifier[1]
    if not isinstance(projection, nn.Linear):
        raise TypeError("Expected MobileNetV2 linear classifier at index 1")
    return projection(pooled_regions(spatial))


def standardize(logits, epsilon):
    # The authors use sample standard deviation and backpropagate through both moments.
    return (logits - logits.mean(-1, keepdim=True)) / (
        logits.std(-1, keepdim=True) + epsilon
    )


def kd_per_vector(student, teacher, temperature):
    s = F.log_softmax(student / temperature, dim=-1)
    t = F.log_softmax(teacher / temperature, dim=-1)
    # log_target keeps the teacher-temperature path finite for saturated teacher logits.
    return F.kl_div(s, t, reduction="none", log_target=True).sum(-1) * temperature**2


@torch.no_grad()
def raw_entropy(logits, temperature):
    p = torch.softmax(logits.detach().float() / temperature, dim=-1)
    return -(p * (p + 1e-10).log()).sum(-1)


def ea_weight(student_entropy, teacher_entropy, num_classes):
    return (
        0.5 * teacher_entropy * (1 + student_entropy / math.log(num_classes))
    ).detach()


class _SignedGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, coefficient):
        ctx.coefficient = coefficient
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.coefficient, None


class CurriculumTemperature(nn.Module):
    def __init__(self, minimum=1.0, maximum=21.0):
        super().__init__()
        if not 0 < minimum < maximum:
            raise ValueError("Invalid CTKD temperature bounds")
        self.minimum = minimum
        self.maximum = maximum
        self.raw = nn.Parameter(torch.tensor(1.0))

    def forward(self, progress):
        if not 0 <= progress <= 1:
            raise ValueError("CTKD progress must be a fraction in [0,1]")
        coefficient = (math.cos(math.pi * progress) - 1) / 2
        raw = _SignedGradient.apply(self.raw, coefficient)
        return self.minimum + (self.maximum - self.minimum) * raw.sigmoid(), coefficient


class FactorialLoss(nn.Module):
    """The student retains raw-logit CE and the inherited relation-loss coefficient."""

    def __init__(self, config):
        super().__init__()
        spec = config["distillation"]
        ctkd = spec["ctkd"]
        sdd = spec["sdd"]
        ls = spec["logit_standardization"]
        ea = spec["eakd"]
        self.ce_weight = spec["ce_weight"]
        self.logit_weight = spec["logit_weight"]
        self.logit_enabled = spec["logit_enabled"]
        self.relation_enabled = spec["relation_loss"]["enabled"]
        self.relation_weight = spec["relation_loss"]["weight"]
        self.fixed_temperature = spec["default_temperature"]
        self.sdd = sdd["enabled"]
        self.complementary_weight = sdd.get("complementary_weight", 2.0)
        self.ls = ls["enabled"]
        self.epsilon = ls.get("epsilon", 1e-7)
        self.ea = ea["enabled"]
        self.entropy_temperature = ea.get("entropy_temperature", 3.0)
        self.ctkd = (
            CurriculumTemperature(
                ctkd.get("temperature_min", 1.0), ctkd.get("temperature_max", 21.0)
            )
            if ctkd["enabled"]
            else None
        )
        if min(self.fixed_temperature, self.entropy_temperature, self.epsilon) <= 0:
            raise ValueError("Temperatures and epsilon must be positive")
        if (
            min(
                self.ce_weight,
                self.logit_weight,
                self.relation_weight,
                self.complementary_weight,
            )
            < 0
        ):
            raise ValueError("Negative loss weight")
        self.uses_modules = any((self.sdd, self.ctkd is not None, self.ls, self.ea))
        if self.uses_modules and not self.logit_enabled:
            raise ValueError(
                "An enabled distillation method requires a logit objective"
            )
        if tuple(sdd.get("scales", SCALES)) != SCALES:
            raise ValueError(
                "This spatial adapter produces the 2×2 and 4×4 local grids"
            )
        if ea.get("entropy_source", "raw_global_logits") != "raw_global_logits":
            raise ValueError("EA-KD requires raw global logits")

    def vector_loss(self, student, teacher, temperature):
        if self.ls:
            student = standardize(student, self.epsilon)
            teacher = standardize(teacher, self.epsilon)
        return kd_per_vector(student, teacher, temperature)

    def sdd_loss(
        self,
        global_kd,
        teacher,
        labels,
        student_local,
        teacher_local,
        temperature,
        stats,
    ):
        expected = (len(labels), REGION_COUNT, teacher.shape[-1])
        if student_local is None or teacher_local is None:
            raise ValueError(
                "SDD requires corresponding student and teacher local class logits"
            )
        if student_local.shape != expected or teacher_local.shape != expected:
            raise ValueError(f"Expected aligned local logits with shape {expected}")
        teacher_local = teacher_local.detach().float()
        local_kd = self.vector_loss(student_local.float(), teacher_local, temperature)
        correct_global = teacher.argmax(-1).eq(labels)
        correct_local = teacher_local.argmax(-1).eq(labels[:, None])
        complementary = correct_local != correct_global[:, None]
        terms = REGION_COUNT + 1
        consistent = (local_kd * ~complementary).sum(-1) / terms
        extra = self.complementary_weight * (local_kd * complementary).sum(-1) / terms
        global_part = global_kd / terms
        stats.update(
            sdd_global_loss=global_part.mean(),
            sdd_local_loss=(consistent + extra).mean(),
            sdd_consistent_loss=(global_part + consistent).mean(),
            sdd_complementary_loss=extra.mean(),
        )
        return global_part + consistent + extra

    def forward(
        self,
        student_logits,
        student_features,
        labels,
        teacher_logits,
        teacher_features,
        ce,
        *,
        student_local=None,
        teacher_local=None,
        progress=0.0,
    ):
        if (
            student_logits.ndim != 2
            or student_logits.shape[-1] < 2
            or labels.shape != student_logits.shape[:1]
        ):
            raise ValueError(
                "Expected a batch of class logits and one label per example"
            )
        student = student_logits.float()
        ce_loss = ce(student_logits, labels)
        total = self.ce_weight * ce_loss
        hs = raw_entropy(student, self.entropy_temperature)
        stats = {
            "ce_loss": ce_loss,
            "student_entropy": hs.mean(),
            "student_logit_mean": student.detach().mean(),
            "student_logit_std": student.detach().std(-1).mean(),
        }
        if teacher_logits is not None:
            if teacher_logits.shape != student.shape:
                raise ValueError("Teacher/student global logit shapes differ")
            teacher = teacher_logits.detach().float()
            ht = raw_entropy(teacher, self.entropy_temperature)
            stats.update(
                teacher_entropy=ht.mean(),
                teacher_logit_mean=teacher.mean(),
                teacher_logit_std=teacher.std(-1).mean(),
                teacher_student_agreement=student.argmax(1)
                .eq(teacher.argmax(1))
                .float()
                .mean(),
            )
        if self.logit_enabled:
            if teacher_logits is None:
                raise ValueError("Logit distillation requires teacher logits")
            temperature = student.new_tensor(self.fixed_temperature)
            if self.ctkd is not None:
                temperature, coefficient = self.ctkd(progress)
                stats.update(
                    ctkd_temperature=temperature,
                    ctkd_gradient_scale=temperature.new_tensor(coefficient),
                )
            stats["effective_temperature"] = temperature
            if self.ls:
                for name, value in (
                    ("teacher", teacher),
                    ("student", student.detach()),
                ):
                    stats[name + "_effective_temperature"] = temperature.detach() * (
                        value.std(-1).mean() + self.epsilon
                    )
            # Preserve the historical batchmean kernel and its exact gradient in the bare recipe.
            sample = (
                self.vector_loss(student, teacher, temperature)
                if self.uses_modules
                else logit_loss(student, teacher, self.fixed_temperature)
            )
            if self.sdd:
                sample = self.sdd_loss(
                    sample,
                    teacher,
                    labels,
                    student_local,
                    teacher_local,
                    temperature,
                    stats,
                )
            stats["raw_kd_loss"] = sample.mean()
            if self.ea:
                weights = ea_weight(hs, ht, student.shape[-1])
                stats.update(
                    eakd_weight_mean=weights.mean(),
                    eakd_weight_std=weights.std(unbiased=False),
                    eakd_weight_min=weights.min(),
                    eakd_weight_max=weights.max(),
                )
                # Fixed entropy units make the epoch-level histogram comparable across batches.
                bins = (weights * (8 / math.log(student.shape[-1]))).long().clamp(0, 7)
                fractions = F.one_hot(bins, num_classes=8).float().mean(0)
                for i, fraction in enumerate(fractions.unbind()):
                    stats[f"eakd_weight_bin_{i}_fraction"] = fraction
                sample = sample * weights
            weighted_kd = self.logit_weight * sample.mean()
            stats["weighted_kd_loss"] = weighted_kd
            total = total + weighted_kd
        if self.relation_enabled:
            if student_features is None or teacher_features is None:
                raise ValueError("Relation loss requires both pooled feature matrices")
            rel = relational_loss(student_features, teacher_features)
            stats["relation_loss"] = rel
            total = total + self.relation_weight * rel
        stats["total_loss"] = total
        return total, {key: value.detach() for key, value in stats.items()}
