"""Generate reports or serve the evaluated windows to Prometheus."""

import argparse
import json
from pathlib import Path
from time import monotonic
from wsgiref.simple_server import make_server

from dashboard import render
from experiment import run_experiment

F1_FLOOR = 0.72
PSI_FLOOR = 0.20


def evidently_report(reference, current, directory):
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    from pandas import DataFrame

    definition = DataDefinition(numerical_columns=["age"], categorical_columns=["target"])

    def dataset(rows):
        frame = DataFrame({"age": [row.age for row in rows],
                           "target": ["bad" if row.risky else "good" for row in rows]})
        return Dataset.from_pandas(frame, data_definition=definition)

    snapshot = Report([DataDriftPreset()], include_tests=True).run(
        dataset(current), dataset(reference)
    )
    snapshot.save_html(str(directory / "evidently.html"))
    (directory / "evidently.json").write_text(snapshot.json(), encoding="utf-8")
    # The report contains exactly the two columns defined above.
    for metric in snapshot.dict()["metrics"]:
        if "DriftedColumnsCount" in metric["metric_name"]:
            return metric["value"]["count"]
    raise RuntimeError("В отчёте Evidently отсутствует DriftedColumnsCount")


def metrics(f1, floor):
    return (
        "# HELP credit_model_f1 Binary F1 for the risky class on the active labeled window.\n"
        "# TYPE credit_model_f1 gauge\n"
        f"credit_model_f1 {f1:.6f}\n"
        "# HELP credit_model_f1_floor Minimum acceptable F1 in this demonstration.\n"
        "# TYPE credit_model_f1_floor gauge\n"
        f"credit_model_f1_floor {floor:.6f}\n"
    )


def write_report(directory, offline):
    result, reference, current = run_experiment()
    directory.mkdir(parents=True, exist_ok=True)
    if not offline:
        count = evidently_report(reference, current, directory)
        print(f"Evidently: дрейф в {count} из 2 столбцов (age, target)")
        result["drifted_columns"] = int(count)

    result["f1_floor"] = F1_FLOOR
    result["psi_floor"] = PSI_FLOOR
    result["evidently"] = not offline
    (directory / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    for window in ("reference", "current"):
        (directory / f"{window}.prom").write_text(
            metrics(result[window]["f1"], F1_FLOOR), encoding="utf-8"
        )
    (directory / "index.html").write_text(render(result), encoding="utf-8")
    print(f"F1 reference={result['reference']['f1']:.3f} current={result['current']['f1']:.3f}")
    print(f"PSI age={result['drift']['age_psi']:.3f} target={result['drift']['target_psi']:.3f}")
    print(f"Reports: {directory}")


def exporter(directory, switch_after):
    payload = {
        window: (directory / f"{window}.prom").read_bytes()
        for window in ("reference", "current")
    }
    started = monotonic()

    def application(environ, start_response):
        if environ["PATH_INFO"] == "/metrics":
            window = "reference" if monotonic() - started < switch_after else "current"
            body = payload[window]
            status = "200 OK"
            content_type = "text/plain; version=0.0.4; charset=utf-8"
        else:
            body = b"See /metrics\n"
            status = "404 Not Found"
            content_type = "text/plain; charset=utf-8"
        start_response(status, [("Content-Type", content_type), ("Content-Length", str(len(body)))])
        return [body]

    return application


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="generate monitoring reports")
    run.add_argument("--offline", action="store_true", help="skip the Evidently report")
    serve = commands.add_parser("serve", help="serve the evaluated metrics")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=9101)
    serve.add_argument("--switch-after", type=int, default=25,
                       help="seconds to expose reference before switching to current")
    args = parser.parse_args()
    if args.command == "run":
        write_report(args.out, args.offline)
    else:
        if args.switch_after < 0:
            parser.error("--switch-after must be nonnegative")
        application = exporter(args.out, args.switch_after)
        with make_server(args.host, args.port, application) as server:
            print(f"Metrics: http://{args.host}:{args.port}/metrics", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
