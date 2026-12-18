"""Portable HTML summary of the evaluated experiment."""

from pathlib import Path


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def pp(value):
    return "—" if value is None else f"{value * 100:+.2f} п.п."


def render(result):
    reference, current = result["reference"], result["current"]
    drift = result["drift"]
    max_count = max(max(row["reference"], row["current"]) for row in drift["age_bins"])
    bars = "\n".join(
        f'''<div class="bin"><div class="pair">
             <i style="height:{row['reference'] / max_count:.2%}"></i>
             <i style="height:{row['current'] / max_count:.2%}"></i>
            </div><span>{row['lower']}</span></div>'''
        for row in drift["age_bins"]
    )
    fairness_rows = []
    for window, data in (("Эталон", reference), ("Текущее", current)):
        for sex, group in data["groups"].items():
            fairness_rows.append(
                f"<tr><td>{window}</td><td>{sex}</td><td>{group['n']}</td>"
                f"<td>{group['eligible']}</td><td>{percent(group['approval_rate'])}</td>"
                f"<td>{percent(group['tpr_eligible'])}</td></tr>"
            )
    link = ('<a href="evidently.html">Открыть отчёт Evidently</a>' if result["evidently"]
            else '<span>Офлайн-отчёт · локальный расчёт PSI</span>')
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    return template.format(
        link=link, ref=reference, cur=current, drift=drift, bars=bars,
        floor=result["f1_floor"], psi_floor=result["psi_floor"],
        fairness="\n".join(fairness_rows),
        approval_gap=pp(current["approval_gap"]), tpr_gap=pp(current["tpr_gap"]),
        ref_status="ниже порога" if reference["f1"] < result["f1_floor"] else "в пределах порога",
        cur_status="ниже порога" if current["f1"] < result["f1_floor"] else "в пределах порога",
    )
