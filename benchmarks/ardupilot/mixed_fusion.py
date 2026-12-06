"""Reuse a numerical height-gain model across mixed native observation channels."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from height_fusion_input import ATOL, sample
from height_gate_attitude import CHECKS
from height_member import build_member
from run import SOURCE_REV

from pysr.recursive.bilinear import BilinearMap
from pysr.recursive.rational import RationalMap


def covariance_caps(caps, average):
    if average == 0.01:
        return caps
    adjusted = np.array(caps)
    adjusted[[9, 10, 11, 15]] *= (average / 0.01) ** 2
    return adjusted


def oracle(
    source, inventory, out, *, motion=False, dynamic_dt=False, receiver_modes=False
):
    if dynamic_dt and not motion:
        raise ValueError("variable period expects acceleration input")
    extension = Path(__file__).with_suffix(".cpp.in").read_text()
    extension = extension.replace(
        "@MOTION@", "    c.accNavMag=noise[4];\n" if motion else ""
    )
    extension = extension.replace(
        "@PERIOD@", "    c.dtEkfAvg=noise[5];\n" if dynamic_dt else ""
    )
    if receiver_modes:
        extension = extension.replace(
            "c.FuseVelPosNED();",
            """
    c.config._fusionModeGPS = (mode & 128) ? 1 : 0;
    c.config._altSource = (mode & 256) ? 2 : 0;
    c.FuseVelPosNED();""",
        )
    bind, digest = build_member(source, inventory, out, extension)
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    step = bind("mixed", None, ptr, ptr, ptr, ptr, ct.c_uint, ptr)

    def observe(x, p, z, noise, mode):
        x, p = x.copy(), p.copy()
        if noise.shape != (4 + int(motion) + int(dynamic_dt),):
            raise ValueError("incorrect noise input dimensions")
        d = np.zeros(28)
        step(x, p, z, noise, mode, d)
        return x, p, d

    return observe, digest


class MixedCorrection:
    def __init__(self):
        model = json.loads((CHECKS / "040/model.json").read_text())
        self.gain = RationalMap(**model["gain"])
        self.masks = np.asarray(model["masks"])
        self.caps = model["caps"]
        params = json.loads((CHECKS / "042/parameters.json").read_text())
        self.gate = max(params["floor"], 300 * params["scale"]) ** 2
        self.rate = params["angle_rate"]
        (item,) = [
            r
            for r in json.loads((CHECKS / "007/results.json").read_text())["results"]
            if r["function"] == "quaternion_product"
        ]
        self.multiply = BilinearMap.unpack(item["model"])

    def correct(self, x, p, j, residual, r, mask, average=0.01):
        inputs = np.column_stack((p[:, j], np.full(24, p[j, j]), np.full(24, r)))
        k = self.gain(inputs) * self.masks[mask]
        delta = np.outer(k, p[j])
        if np.any(delta.diagonal() > p.diagonal()):
            return x, p, False
        p = p - delta
        p = (p + p.T) * 0.5
        np.fill_diagonal(
            p, np.clip(p.diagonal(), 0, covariance_caps(self.caps, average))
        )
        x = x.copy()
        x[:3] = 0
        x[:24] -= k * residual
        norm = np.linalg.norm(x[:3])
        if norm >= np.finfo(np.float32).eps:
            angle = self.rate * norm
            x[24:] = self.multiply(
                x[24:], np.r_[np.cos(angle), np.sin(angle) * x[:3] / norm]
            )
        return x, p, True

    def infer_wiring(self, observe):
        # On diagonal covariance a small isolated observation changes one state slot.
        x = np.zeros(28)
        x[24] = 1
        noise = np.ones(4)
        mapping = []
        for z in np.eye(6) * 0.1:
            post, _, _ = observe(x, np.eye(24), z, noise, 15)
            changed = np.flatnonzero(post[3:24] != 0) + 3
            (index,) = changed.tolist()
            mapping.append(index)
        # On dense covariance each applied update perturbs the remaining innovations.
        # Identify the channel whose final recorded innovation matches the current state.
        rng = np.random.default_rng(4400)
        b = rng.normal(size=(24, 24))
        p = b @ b.T / 24
        scales = np.minimum(1, np.sqrt(0.5 * np.asarray(self.caps) / p.diagonal()))
        p *= np.outer(scales, scales)
        z = rng.uniform(-0.5, 0.5, 6)
        _, _, trace = observe(x, p, z, noise, 15)
        remaining = set(range(6))
        order = []
        margins = []
        while remaining:
            candidates = sorted(
                (abs(x[mapping[i]] - z[i] - trace[i]), i) for i in remaining
            )
            best, i = candidates[0]
            if best > 1e-10 or (len(candidates) > 1 and candidates[1][0] < 1e-8):
                raise ValueError("ambiguous channel order on probe")
            if len(candidates) > 1:
                margins.append(candidates[1][0] - best)
            order.append(i)
            remaining.remove(i)
            x, p, ok = self.correct(x, p, mapping[i], trace[i], 1.0, 0)
            if not ok:
                raise ValueError("calibration correction vetoed")
        return {"state_indices": mapping, "order": order, "separation": margins}

    def predict(self, x, p, z, noise, mode, wiring, *, horizontal_speed_floor=0.5):
        d = np.zeros(28)
        idx = wiring["state_indices"]
        innovation = x[idx] - z
        speed, position, height, scale = noise[:4]
        acceleration = noise[4] if len(noise) >= 5 else 0.0
        variances = np.array(
            [max(horizontal_speed_floor, speed) ** 2] * 2 + [max(0.5, speed) ** 2] + [max(0.5, position) ** 2] * 2 + [height]
        )
        unaided = bool(mode & 512)
        if unaided:
            variances[:5] = 0.25
        checks = variances.copy()
        checks[:3] = 0.25 + (float(np.float32(0.05)) * acceleration) ** 2
        prior = p.diagonal()[idx] + checks
        bad = bool(mode & 16)
        if mode & 1 and mode & 8 and not mode & 256:
            bad = bool(
                innovation[2] * innovation[5] > 0
                and all(innovation[i] ** 2 > 9 * prior[i] for i in (2, 5))
            )
        d[18] = bad
        active = np.zeros(6, dtype=bool)
        velocity_gate = [0, 1] if mode & 128 else [0, 1, 2]
        for group, indices in enumerate((velocity_gate, [3, 4], [5])):
            if mode & (1 << group):
                d[6 + np.array(indices)] = prior[indices]
                if group:
                    d[indices] = innovation[indices]
                ratio = np.sum(innovation[indices] ** 2) / (
                    self.gate * np.sum(prior[indices])
                )
                d[12 + group] = ratio
                if (
                    bad
                    or (unaided and group == 1)
                    or ratio < (3 if unaided and group == 2 else 1)
                ):
                    active[indices] = True
                    d[15 + group] = 1
        active[2] = bool(active[0] and mode & 8)
        variances[:5] *= scale**2
        for i in wiring["order"]:
            if active[i]:
                j = idx[i]
                d[i] = x[j] - z[i]
                d[6 + i] = p[j, j] + variances[i]
                x, p, ok = self.correct(
                    x,
                    p,
                    j,
                    d[i],
                    variances[i],
                    (mode >> 5) & 3,
                    noise[5] if len(noise) == 6 else 0.01,
                )
                if ok and unaided:
                    p[12:15, :] = 0
                    p[:, 12:15] = 0
                d[19 + i] = not ok
                if ok and i != 5:
                    d[25:] += x[:3]
        return x, p, d


def assess(observe, model, wiring, seed, episodes, steps):
    rng = np.random.default_rng(seed)
    failed = 0
    worst = np.zeros(4)
    first = None
    groups = np.zeros(8, dtype=int)
    six_channel = 0
    for ep in range(episodes):
        state, p, *_ = sample(rng, "nominal")
        # Bound the two horizontal variances below the independent glitch reset.
        q = rng.normal(size=4)
        s = np.minimum(1, np.sqrt(0.5 * np.asarray(model.caps) / p.diagonal()))
        p *= np.outer(s, s)
        a = b = (np.r_[state, q / np.linalg.norm(q)], p)
        for t in range(steps):
            mode = int(rng.integers(128))
            noise = np.r_[rng.uniform(0.1, 4, 3), rng.uniform(1, 2)]
            # Mix small and large innovations against the prior native state.
            z = a[0][3:9] + rng.normal(size=6) * rng.choice([0.15, 2, 12])
            xa, pa, da = observe(*a, z, noise, mode)
            xb, pb, db = model.predict(*b, z, noise, mode, wiring)
            a, b = (xa, pa), (xb, pb)
            passed = int(da[15]) + 2 * int(da[16]) + 4 * int(da[17])
            groups[passed] += 1
            six_channel += int(passed == 7 and mode & 8 != 0 and not da[19:25].any())
            err = [
                np.max(np.abs(xa[:24] - xb[:24])),
                np.max(np.abs(xa[24:] - xb[24:])),
                np.max(np.abs(pa - pb)),
                np.max(np.abs(da - db)),
            ]
            worst = np.maximum(worst, err)
            if not np.all(np.array(err) <= ATOL) or not np.array_equal(
                da[15:25], db[15:25]
            ):
                failed += 1
                if first is None:
                    first = {
                        "episode": ep,
                        "step": t,
                        "mode": mode,
                        "errors": err,
                        "diagnostic_error_index": int(np.argmax(np.abs(da - db))),
                    }
    return {
        "seed": seed,
        "episodes": episodes,
        "steps": steps,
        "failures": failed,
        "first_failure": first,
        "worst_state_quat_cov_diagnostics": worst.tolist(),
        "accepted_group_masks": groups.tolist(),
        "all_six_applied": six_channel,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["source", "inventory", "out"]:
        parser.add_argument(arg, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    observe, digest = oracle(args.source, args.inventory, args.out)
    model = MixedCorrection()
    path = args.out / "wiring.json"
    if not args.replay:
        path.write_text(json.dumps(model.infer_wiring(observe), indent=2) + "\n")
    wiring = json.loads(path.read_text())
    # Re-label inputs and matching diagnostics; the calibration sees only anonymous slots.
    permutation = np.random.default_rng(4403).permutation(6)

    def relabeled(x, p, z, noise, mode):
        native_z = np.empty_like(z)
        native_z[permutation] = z
        x, p, d = observe(x, p, native_z, noise, mode)
        d[:6] = d[:6][permutation]
        return x, p, d

    blinded = model.infer_wiring(relabeled)
    if not (
        np.array_equal(
            blinded["state_indices"], np.asarray(wiring["state_indices"])[permutation]
        )
        and np.array_equal(permutation[blinded["order"]], wiring["order"])
    ):
        raise RuntimeError("inferred schedule changed under channel renaming")
    reversed_wiring = {**wiring, "order": list(reversed(wiring["order"]))}
    result = {
        "relabeled_calibration": {"permutation": permutation.tolist(), **blinded},
        "reverse_control": assess(observe, model, reversed_wiring, 4401, 2048, 1),
        "revision": SOURCE_REV,
        "wrapper_sha256": digest,
        "atol": ATOL,
        "independent": assess(observe, model, wiring, 4401, 2048, 1),
        "rollout": assess(observe, model, wiring, 4402, 32, 96),
    }
    report = args.out / "results.json"
    if args.replay:
        if result != json.loads(report.read_text()):
            raise RuntimeError("replay differs")
    else:
        report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
