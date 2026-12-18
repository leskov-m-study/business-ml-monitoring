"""Run the homework demonstration with Docker Compose and verify live results."""

import json
import math
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts"
API = "http://127.0.0.1:9090/api/v1/"


def compose(*args):
    subprocess.run(["docker", "compose", *args], cwd=ROOT, check=True)


def wait_for(description, check, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if check():
                print(description, flush=True)
                return
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1)
    raise RuntimeError(f"За {timeout} с не удалось подтвердить «{description}»")


def query(expression):
    url = API + "query?" + urlencode({"query": expression})
    with urlopen(url, timeout=3) as response:
        return json.load(response)["data"]["result"]


def check_window(window, expected):
    def matches():
        samples = query('credit_model_f1{job="credit-monitor",instance="exporter:9101"}')
        return any(
            float(item["value"][0]) >= started
            and math.isclose(float(item["value"][1]), expected, abs_tol=1e-6)
            for item in samples
        )

    started = time.time()
    wait_for(f"Prometheus · {window} · F1 = {expected:.3f}", matches)


def run():
    OUTPUT.mkdir(exist_ok=True)
    compose("run", "--rm", "--build", "report")
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    if summary.get("drifted_columns") != 2:
        raise RuntimeError("Проверьте дрифт age и target в artifacts/evidently.html")
    reference = summary["reference"]["f1"]
    current = summary["current"]["f1"]
    if not current < summary["f1_floor"] < reference:
        raise RuntimeError("F1 должен пересечь порог между окнами")

    compose("run", "--rm", "--no-deps", "--entrypoint", "/bin/promtool",
            "prometheus", "test", "rules", "/etc/prometheus/alerts.test.yml")
    compose("up", "-d", "--force-recreate", "prometheus")
    wait_for("Prometheus готов", lambda: query("vector(1)"))
    compose("up", "-d", "--force-recreate", "exporter")
    check_window("эталон", reference)
    check_window("текущее окно", current)
    alert = 'ALERTS{alertname="CreditModelF1Low",job="credit-monitor",alertstate="firing"}'
    wait_for("CreditModelF1Low · firing", lambda: query(alert))
    print((OUTPUT / "index.html").as_uri())
    print("http://localhost:9090/alerts")


if __name__ == "__main__":
    try:
        run()
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Проверка прервана. {exc}") from exc
