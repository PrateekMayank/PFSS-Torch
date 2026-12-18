"""Compare fresh external replay outputs with versioned manuscript evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def array_check(actual, reference, name, atol, rtol):
    x, y = np.asarray(actual), np.asarray(reference)
    require(x.shape == y.shape, f"{name} shape {x.shape} != {y.shape}")
    if y.dtype.kind in "USbiu":
        np.testing.assert_array_equal(x, y, err_msg=name)
        return 0.
    require(np.isfinite(x).all() and np.isfinite(y).all(), f"Nonfinite {name}")
    np.testing.assert_allclose(x, y, atol=atol, rtol=rtol, err_msg=name)
    return float(np.max(abs(x-y), initial=0.))


def check_npz(actual, reference, atol, rtol):
    with np.load(actual) as x, np.load(reference) as y:
        require(set(x.files) == set(y.files), f"{actual} key mismatch")
        errors = {k: array_check(x[k], y[k], k, atol, rtol) for k in y.files}
        if actual.name == "sample.npz":
            array_check(x["finite"][..., 4], y["finite"][..., 4], "flips", 0., 0.)
            require(x["finite"].shape == (60, 2, 648, 4, 5), "Incomplete spatial sweep")
            require(np.max(abs(x["stats"][..., 5])) < 1e-9, "Flux constraint failed")
        return errors


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_csv(actual, reference, atol, rtol):
    x, y = rows(actual), rows(reference)
    require(len(x) == len(y) and len(x) > 0, f"Incomplete {actual}")
    require(x[0].keys() == y[0].keys(), f"{actual} column mismatch")
    errors = {}
    for key in y[0]:
        a, b = ([r[key] for r in data] for data in (x, y))
        # The local Figure 9 control has no archived spatial error columns.
        present = [j for j, value in enumerate(b) if value != ""]
        require(present == [j for j, value in enumerate(a) if value != ""],
                f"{actual} missing value mismatch in {key}")
        a, b = ([v[j] for j in present] for v in (a, b))
        try:
            ar, br = np.array(a, float), np.array(b, float)
        except ValueError:
            require(a == b, f"{actual} text or missing value mismatch in {key}")
            continue
        exact = key in ("cr", "k", "point", "seeds", "amplitude_G", "step", "bracketed",
                        "polarity_changes", "reversals", "n", "Br_mismatch", "Br_sign_mismatch")
        errors[key] = array_check(ar, br, f"{actual.name}/{key}",
                                  0 if exact else atol, 0 if exact else rtol)
    return errors


def summary(out, archive):
    # Separate nominal and high-resolution evaluations. Join by key throughout.
    comp = rows(out/"comparison/rotations.csv")
    profiles = rows(out/"comparison/profiles.csv")
    ids = {int(r["cr"]) for r in comp}
    require(len(ids) == len(comp) == 60, "Incomplete comparison")
    require(len(profiles) == 6060 and
            {(int(r["cr"]), int(r["k"])) for r in profiles} ==
            {(i, j) for i in ids for j in range(101)}, "Incomplete profiles")
    require(all(int(r["Br_sign_mismatch"]) == 0 for r in profiles), "Radial sign differences")
    result = {}
    for name in ("grid_rel_l2", "weighted_rel_l2", "source_fast_rel", "source_flux_rel"):
        error = np.abs([float(r[name]) for r in comp])
        require(error.max() < 2.e-11, name)
        result[name] = dict(median=float(np.median(error)), maximum=float(error.max()))
    sn = {int(r["cr"]): float(r["sn"]) for r in rows(archive/"rotation_activity.csv")}
    heights = []
    with np.load(out/"height/height_checks.npz") as z:
        require(set(z["cr"]) == ids, "Missing height cases")
        low = np.array([sn[i] < 50 for i in z["cr"]])
        require(low.sum() == 24, "Activity grouping changed")
        for tag in ("20", "25", "30", "35"):
            a = z["first"+tag]
            med = np.stack([np.median(a[:, i:j], axis=1) for i, j in ((0,3),(3,8),(8,15))])
            peaks = z["h"+tag][med.argmax(axis=-1)]
            gap = peaks[0]-peaks[2]
            require(np.all(gap > 0), "Dipole/octupole ordering changed")
            heights.append(dict(rss=int(tag)/10, peaks=np.median(peaks, axis=1).tolist(),
                                gap=float(np.median(gap)), low=float(np.median(gap[low])),
                                high=float(np.median(gap[~low]))))
    result["height"] = heights
    direct = [r for r in rows(out/"direct/checks.csv") if int(r["point"]) >= 0]
    require(len(direct) == 584 and len({(r["cr"],r["point"]) for r in direct}) == 73,
            "Incomplete independent solves")
    result["max_angle_error_deg"] = max(float(r["abs_angle_err"]) for r in direct)
    require(result["max_angle_error_deg"] < 1e-9, "Direct rotation mismatch")
    fit = rows(out/"joint/curves.csv")
    require(len(fit) == 1260 and all(int(r["bracketed"]) for r in fit), "Unbracketed fits")
    result["max_residual"] = max(abs(float(r["residual"])) for r in fit)
    require(result["max_residual"] <= 1.1e-11, "Poor flux fit")
    geom = {(int(r["cr"]), float(r["amplitude_G"])): float(r["matched_median_deg"])
            for r in rows(out/"joint/geometry.csv")}
    axes = {int(r["cr"]): float(r["initial_axial_G"]) for r in rows(out/"refine/radial_200.csv")}
    require(set(axes) == ids and len(geom) == 240, "Incomplete joint cases")
    require(all(axes.values()), "Undefined axial polarity")
    result["opposing_larger"] = sum(int(geom[c, -np.sign(axes[c])*.1] >
                                       geom[c, np.sign(axes[c])*.1]) for c in ids)
    require(result["opposing_larger"] == 56, "Polarity comparison changed")
    independent = rows(out/"endpoints/pfsspy.csv")
    require(len(independent) == 120, "Incomplete pfsspy endpoint checks")
    result["pfsspy_endpoint_residual"] = max(abs(float(r["relative_residual"])) for r in independent)
    result["pfsspy_endpoint_angle_error_deg"] = max(
        abs(float(r["angle_median_deg"])-geom[int(r["cr"]),float(r["amplitude_G"])])
        for r in independent)
    require(result["pfsspy_endpoint_residual"] < 1e-7 and
            result["pfsspy_endpoint_angle_error_deg"] < 1e-6, "Independent endpoint mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="External manuscript/analysis directory")
    parser.add_argument("out", type=Path, help="Parent of replay task directories")
    args = parser.parse_args()
    out, archive = args.out.resolve(), args.archive.resolve()
    groups = [
        ("comparison", "inputs/comparison", "rotations.csv profiles.csv float32.csv", 1e-13, 1e-9),
        ("controls", "inputs/phase6", "flux.csv cr2301_heights.csv", 1e-8, 1e-9),
        ("height", "", "height_checks.npz", 1e-8, 1e-9),
        ("radial", "", "radial.npz", 1e-8, 1e-9),
        ("isotropic", "", "isotropic.npz", 1e-8, 1e-9),
        ("local", "", "diagnostics.npz", 1e-9, 1e-9),
        ("spatial", "spatial", "sample.npz pooled.csv by_rotation.csv by_strength.csv", 1e-8, 1e-9),
        ("direct", "spatial", "checks.csv", 1e-9, 1e-9),
        ("joint", "joint", "curves.csv geometry.csv", 1e-9, 1e-9),
        ("refine", "joint", "radial_200.csv landscape_2081.npz", 1e-9, 1e-9),
        ("endpoints", "joint", "pfsspy.csv", 1e-8, 1e-9),
    ]
    checked = {}
    for task, source, files, atol, rtol in groups:
        for name in files.split():
            actual, reference = out/task/name, archive/source/name
            require(not actual.samefile(reference), "Reference reused as output")
            check = check_npz if name.endswith(".npz") else check_csv
            errors = check(actual, reference, atol, rtol)
            checked[f"{task}/{name}"] = dict(atol=atol, rtol=rtol, max_abs_by_key=errors,
                reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                result_sha256=hashlib.sha256(actual.read_bytes()).hexdigest())
            print(task, name, max(errors.values()))
    source = archive/"axial_check.json"
    actual = out/"local/axial_check.json"
    x, y = (json.loads(p.read_text()) for p in (actual, source))
    require(x.keys() == y.keys() and x["cr"] == y["cr"] == 2301 and
            len(x["cases"]) == len(y["cases"]) == 3, "Incomplete axial checks")
    errors = {}
    for i, (a, b) in enumerate(zip(x["cases"], y["cases"])):
        require(a.keys() == b.keys(), "Missing axial measurement")
        for k in b:
            errors[f"{i+1}/{k}"] = array_check(a[k], b[k], k, 1e-8, 1e-9)
    errors["reference_rms_mG"] = array_check(x["reference_rms_mG"], y["reference_rms_mG"],
                                               "reference_rms_mG", 1e-8, 1e-9)
    checked["local/axial_check.json"] = dict(atol=1e-8, rtol=1e-9, max_abs_by_key=errors,
        reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        result_sha256=hashlib.sha256(actual.read_bytes()).hexdigest())
    results = summary(out, archive)
    print(json.dumps(results, indent=2))
    (out/"verification.json").write_text(json.dumps(dict(results=results, checks=checked),
                                                    indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
