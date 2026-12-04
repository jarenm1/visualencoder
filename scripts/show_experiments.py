"""Build independent paper tables from completed, provenance-bearing experiments.

Run inside nix develop: python scripts/show_experiments.py
The default writes report/experiments.typ and reports/experiments/showcase.json.
Use --study geometry or --study mixed to showcase one completed study independently.
Geometry also emits report/geometry-extra.typ with global and real-transfer readouts.
Missing experiments are errors, never replaced with plans, smoke results or zeros.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/experiments"

REQUIRED_STEPS = 10000
MIN_SEEDS = 2
TARGETS = ("own", "mean")  # standard (own-target) and paired (mean-target) training protocols
GEOMETRY_ARM_SEMANTICS = "encoder training geometry label only"
GEOMETRY_ARMS = (("fixed", "controls"), ("multi", "treatments"))
GEOMETRY_REGIMES = ("familiar/novel", "heldout/canonical", "heldout/novel")
DENSE_METRICS = ("semantic_miou", "depth_absrel")
RETRIEVAL_REGIMES = ("familiar/novel", "heldout/novel")
MIXED_CONDITIONS = (("sim only", "controls"), ("sim + real", "treatments"))
STUDIES = ("geometry", "mixed")


@dataclass
class Section:
    """One study's Typst text, the protocol-level summary rows, and optional extra Typst output."""

    text: str
    summary: list[dict[str, object]]
    extra: str | None = None


def read_json(path):
    return json.loads(path.read_text())


def values_by_spec(path):
    payload = read_json(path)
    rows = payload if isinstance(payload, list) else payload["results"]
    return {row["spec"]: row for row in rows}


def mean_seed(rows, specs, value):
    numbers = np.asarray([value(rows[spec]) for spec in specs], dtype=float)
    if not np.isfinite(numbers).all():
        raise ValueError(f"nonfinite results for {specs}")
    return {"mean": float(numbers.mean()), "min": float(numbers.min()), "max": float(numbers.max()),
            "seeds": len(numbers)}


def target_name(target):
    return "standard" if target == "own" else "paired"


def formatted_means(stats):
    return [f"{stat['mean']:.3f}" for stat in stats.values()]


def table(headers, rows, caption):
    body = ["#figure(table(", f"  columns: ({', '.join(['auto'] * len(headers))}),",
            "  align: (left, " + ", ".join(["center"] * (len(headers) - 1)) + "),",
            "  stroke: none, table.hline(),", "  " + ", ".join(f"[*{header}*]" for header in headers) + ",",
            "  table.hline(stroke: 0.5pt),"]
    body += ["  " + ", ".join(f"[{cell}]" for cell in row) + "," for row in rows]
    body += ["  table.hline(),", f"), caption: [{caption}])", ""]
    return "\n".join(body)


def real_transfer_metrics(real, specs):
    return {
        "sim_to_real_miou": mean_seed(real, specs, lambda row: row["sim_to_real"]["miou"]),
        "car_auroc": mean_seed(real, specs, lambda row: row["sim_to_real"]["vehicle_auroc"]),
        "car_ap": mean_seed(real, specs, lambda row: row["sim_to_real"]["vehicle_ap"]),
        "real_to_real_miou": mean_seed(real, specs, lambda row: row["real_to_real"]["miou"]),
    }


def geometry_dense_metrics(report, specs):
    return {
        f"{regime}/{metric}": mean_seed(report, specs, lambda row: row["summary"][regime][metric])
        for regime in GEOMETRY_REGIMES
        for metric in DENSE_METRICS
    }


def geometry_global_metrics(report, specs):
    metrics = {
        f"{regime}/pose_r2": mean_seed(report, specs, lambda row: row["summary"][regime]["pose_r2"])
        for regime in GEOMETRY_REGIMES
    }
    metrics.update({
        f"{regime}/retrieval_at_1": mean_seed(
            report, specs, lambda row: row["summary"][regime]["pairs"]["retrieval_at_1"])
        for regime in RETRIEVAL_REGIMES
    })
    return metrics


def geometry_extra(global_cells, real_means):
    extra = "== Additional geometry readouts\n"
    extra += table(["Training", "App. pose R²", "Geo. pose R²", "Both pose R²", "App. retrieval", "Both retrieval"],
                   global_cells,
                   "Same geometry probe protocol as the main table. Retrieval candidates: 750 within each layout. App., Geo., and Both denote the appearance-only, geometry-only, and combined shifts.")
    deltas = []
    for target in TARGETS:
        values = [new - old for new, old in zip(real_means["multi", target], real_means["fixed", target])]
        deltas.append([target_name(target), *(f"{value:+.4f}" for value in values)])
    extra += table(["Target", "Δ real IoU", "Δ car AUROC", "Δ car AP", "Δ real-fit IoU"],
                   deltas,
                   "Geometry intervention on UAVid: three-layout minus fixed-layout training, averaged over matched seeds. These descriptive differences are not equivalence tests; real-image scores retain the same simulator-fit and real-fit probe protocols.")
    return extra


def geometry_results(protocol):
    geometry = {arm: values_by_spec(REPORTS / f"geometry/{arm}/report.json") for arm, _ in GEOMETRY_ARMS}
    real = values_by_spec(REPORTS / "geometry/real/report.json")
    summary: list[dict[str, object]] = []
    cells = []
    global_cells = []
    real_means: dict[tuple[str, str], list[float]] = {}
    for arm, source in GEOMETRY_ARMS:
        payload = read_json(REPORTS / f"geometry/{arm}/report.json")
        if payload["protocol"]["arm_semantics"] != GEOMETRY_ARM_SEMANTICS:
            raise ValueError("geometry reports did not keep readout data fixed")
        for target in TARGETS:
            specs = protocol[source][target]
            metrics = geometry_dense_metrics(geometry[arm], specs)
            global_metrics = geometry_global_metrics(geometry[arm], specs)
            real_metrics = real_transfer_metrics(real, specs)
            label = f"{arm}, {target_name(target)}"
            cells.append([label, *formatted_means(metrics)])
            global_cells.append([label, *formatted_means(global_metrics)])
            real_means[arm, target] = [float(stat["mean"]) for stat in real_metrics.values()]
            summary.append({"arm": arm, "target": target, "specs": specs, "metrics": metrics,
                            "global_metrics": global_metrics, "real_metrics": real_metrics})
    text = "== Geometry versus appearance\n"
    text += "Training geometry and consistency are crossed at a fixed 20,000-pose, 10,000-step budget. "
    text += "Canonical probes fit 750 original-city poses; all encoders share 750 familiar and 1,500 held-out test poses. "
    text += "City extent and camera support are matched. Each entry averages two training seeds.\n\n"
    text += table(["Training", "App. IoU ↑", "Depth ↓", "Geo. IoU ↑", "Depth ↓", "Both IoU ↑", "Depth ↓"],
                  cells,
                  "Independent geometry experiment. Appearance: original city, novel look. Geometry: held-out layouts, canonical look. Both: held-out layouts and novel looks. Depth is AbsRel; per-scene and seed-level results accompany the code.")
    return Section(text, summary, geometry_extra(global_cells, real_means))


def mixed_results(protocol):
    real = values_by_spec(REPORTS / "mixed/real/report.json")
    sim = values_by_spec(REPORTS / "mixed/sim/report.json")
    summary: list[dict[str, object]] = []
    cells = []
    for condition, source in MIXED_CONDITIONS:
        for target in TARGETS:
            specs = protocol[source][target]
            metrics = {
                **real_transfer_metrics(real, specs),
                "sim_novel_miou": mean_seed(sim, specs, lambda row: np.mean([
                    value["semantic_miou"] for view, value in row["views"].items() if view.startswith("novel")])),
            }
            label = f"{condition}, {target_name(target)}"
            cells.append([label, *formatted_means(metrics)])
            summary.append({"condition": condition, "target": target, "specs": specs, "metrics": metrics})
    text = "== Unlabelled-real adaptation\n"
    text += "Only UAVid training RGB is added; labels and validation frames are excluded from distillation. "
    text += "Both conditions use 64 images/step: 32 paired simulator poses versus 24 paired poses plus 16 real frames. "
    text += "This matches compute and optimizer steps, not simulator exposure; it is real-data-assisted adaptation, not sim-only transfer.\n\n"
    text += table(["Training", "Sim→real IoU ↑", "Car AUROC ↑", "Car AP ↑", "Real→real IoU ↑", "Sim novel IoU ↑"], cells,
                  "Independent real-data experiment, two training seeds per condition. Car AP uses ≥10% car versus car-free patches. Whole-video bootstrap intervals and paired differences are in the saved real-image evaluation; these means do not imply seed-level significance.")
    return Section(text, summary)


BUILDERS = {"geometry": geometry_results, "mixed": mixed_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", *STUDIES), default="all")
    args = parser.parse_args()
    studies = STUDIES if args.study == "all" else (args.study,)
    protocols: dict[str, object] = {}
    summary: dict[str, object] = {"protocols": protocols}
    sections = []
    for study in studies:
        protocol = read_json(REPORTS / study / "experiment.json")
        if protocol["steps"] != REQUIRED_STEPS or len(protocol["seeds"]) < MIN_SEEDS:
            raise ValueError(f"{study}: paper tables require full-budget, multiple-seed results")
        section = BUILDERS[study](protocol)
        sections.append(section.text)
        if section.extra is not None:
            (ROOT / "report/geometry-extra.typ").write_text(section.extra)
        summary[study], protocols[study] = section.summary, protocol
    name = "experiments" if args.study == "all" else args.study
    output = ROOT / "report" / f"{name}.typ"
    output.write_text("\n".join(sections))
    summary_path = REPORTS / "showcase.json" if args.study == "all" else REPORTS / args.study / "showcase.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
