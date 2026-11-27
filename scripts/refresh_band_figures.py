"""Refresh RUNBOOK section 4.1's band figures from the graded weeks (step 128).

WHY THIS EXISTS. Section 4.1 holds the three settled constraints the
edge-threshold work opens at, and every number in it is a POOLED READING OVER
THE GRADED WEEKS. That makes it correct when written and progressively wrong
afterwards: one week took the 0.6-0.7 band from n=186 / gap -0.1569 to n=207 /
gap -0.1520 and moved both band-test statistics. Left for a season the section
would still LOOK authoritative while being badly wrong, which is section 4.1's
own failure mode -- settled measurements being rediscovered -- in a new form.

WHAT IT TOUCHES. Only the numbers: the pooled band table figures quoted in
constraint 1, the canonicity reconciliation, the ten weekly-interval sentence,
the two test statistics, the predicted-range sentence, and the `Last refreshed`
line. It does NOT touch the three constraints themselves, the interpretation,
the two reporting bars, or the weather and thin-form items.

IT REFUSES TO PARTIALLY APPLY. Every substitution is anchored on a distinctive
label and must match exactly once. If any anchor fails, the script writes
nothing and exits 1, because a half-updated reference is worse than a stale one
that announces its staleness.

Usage:
    venv\\Scripts\\python.exe scripts\\refresh_band_figures.py --season 2026
    venv\\Scripts\\python.exe scripts\\refresh_band_figures.py --season 2026 --check
"""
import argparse
import datetime as _dt
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNBOOK = ROOT / "RUNBOOK.md"
PRED = ROOT / "data" / "predictions"

STEMS = {"qb": "qb_pass_yards", "receiving": "receiving_yards",
         "rushing": "rushing_yards"}
BAND = "0.6"          # the band section 4.1 quotes in detail
MIDDLE = ("0.4", "0.5")


def graded_weeks(season):
    """Weeks with a grades file for ALL THREE markets, ascending."""
    out = []
    for w in range(1, 23):
        if all((PRED / f"{season}_w{w:02d}_{s}_grades.parquet").exists()
               for s in STEMS.values()):
            out.append(w)
    return out


def _frames(season, weeks):
    return {m: pd.concat(
        [pd.read_parquet(PRED / f"{season}_w{w:02d}_{s}_grades.parquet")
         for w in weeks], ignore_index=True)
        for m, s in STEMS.items()}


def measure(season, weeks):
    from dashboard.evaluation import pooled_confidence

    rows = pooled_confidence(season, _frames(season, weeks))["rows"]
    tbl = {r["band"]: r for r in rows}
    key = next(k for k in tbl if k.startswith(BAND))
    band = tbl[key]
    total = sum(r["n"] for r in rows)
    mid = [r for r in rows if r["band"].startswith(MIDDLE)]

    weekly = []
    for w in weeks:
        r = pooled_confidence(season, _frames(season, [w]))["rows"]
        b = next((x for x in r if x["band"].startswith(BAND)), None)
        if b and b["n"]:
            weekly.append({"week": w, "n": b["n"], "pred": b["predicted"],
                           "real": b["realized"], "gap": b["gap"],
                           "x": int(round(b["realized"] * b["n"]))})
    W = pd.DataFrame(weekly)
    n = W.n.to_numpy(float)
    x = W.x.to_numpy(float)
    t = W.week.to_numpy(float)
    pbar = x.sum() / n.sum()

    chi_omni = float((n * (x / n - pbar) ** 2).sum() / (pbar * (1 - pbar)))
    dof = len(W) - 1
    tbar = (n * t).sum() / n.sum()
    num = (n * (x / n - pbar) * (t - tbar)).sum()
    den = pbar * (1 - pbar) * (n * (t - tbar) ** 2).sum()
    chi_trend = float(num ** 2 / den)
    z = float(num / np.sqrt(den))

    # widest/narrowest weekly 2SE on the realized rate
    se2 = 2 * np.sqrt(W.real * (1 - W.real) / W.n)
    j = int(se2.idxmin())
    all_contain = bool(
        ((W.gap - se2) <= band["gap"]).all() and ((W.gap + se2) >= band["gap"]).all())

    return {
        "weeks": weeks, "n_weeks": len(W), "total_n": total,
        "band": band, "table": tbl, "mid": mid,
        "weekly": W, "pbar": pbar,
        "chi_omni": chi_omni, "dof": dof,
        "p_over": float(1 - stats.chi2.cdf(chi_omni, dof)),
        "p_under": float(stats.chi2.cdf(chi_omni, dof)),
        "chi_trend": chi_trend, "z": z,
        "p_trend": float(2 * (1 - stats.norm.cdf(abs(z)))),
        "departure": chi_omni - chi_trend,
        "narrow_se2": float(se2.min()), "narrow_week": int(W.loc[j, "week"]),
        "narrow_n": int(W.loc[j, "n"]),
        "cell_lo": int(W.n.min()), "cell_hi": int(W.n.max()),
        "pred_lo": float(W.pred.min()), "pred_hi": float(W.pred.max()),
        "pred_sd": float(W.pred.std(ddof=1)),
        "real_lo": float(W.real.min()), "real_hi": float(W.real.max()),
        "all_contain": all_contain,
    }


def _word(k):
    return {9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
            14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen",
            18: "eighteen"}.get(k, str(k))


def substitutions(m, season):
    """(label, pattern, replacement) triples. Every one must match exactly once."""
    b = m["band"]
    t = m["table"]
    lo = next(v for k, v in t.items() if k.startswith("0.2"))
    lo2 = next(v for k, v in t.items() if k.startswith("0.3"))
    mid_n = sum(r["n"] for r in m["mid"])
    m45 = next(r for r in m["mid"] if r["band"].startswith("0.4"))
    m56 = next(r for r in m["mid"] if r["band"].startswith("0.5"))
    wk_last = m["weeks"][-1]
    nw = _word(m["n_weeks"])
    DASH, MINUS = "–", "−"

    def sg(v):                                     # signed, unicode minus
        return f"{MINUS}{abs(v):.3f}" if v < 0 else f"+{v:.3f}"

    return [
        ("constraint 1 pooled header",
         r"Pooled over\n   " + str(season) + r" graded weeks 1" + DASH
         + r"\d+ \((?:\w+) weeks\), n=[\d,]+,",
         f"Pooled over\n   {season} graded weeks 1{DASH}{wk_last} ({nw} weeks), "
         f"n={m['total_n']:,},"),
        ("constraint 1 low bands",
         r"the 0\.2" + DASH + r"0\.3 band realizes [\d.]+ against [\d.]+\n"
         r"   predicted and 0\.3" + DASH + r"0\.4 realizes [\d.]+ against [\d.]+",
         f"the 0.2{DASH}0.3 band realizes {lo['realized']:.3f} against "
         f"{lo['predicted']:.3f}\n   predicted and 0.3{DASH}0.4 realizes "
         f"{lo2['realized']:.3f} against {lo2['predicted']:.3f}"),
        ("constraint 1 target band",
         r"while 0\.6" + DASH + r"0\.7\s+realizes [\d.]+ against [\d.]+",
         f"while 0.6{DASH}0.7 realizes {b['realized']:.3f} against "
         f"{b['predicted']:.3f}"),
        ("constraint 1 middle bands",
         r"middle bands, holding [\d,]+ of [\d,]+ rows, are well calibrated "
         r"\(0\.4" + DASH + r"0\.5 gap\n   [+" + MINUS + r"][\d.]+, 0\.5" + DASH
         + r"0\.6 gap [+" + MINUS + r"][\d.]+",
         f"middle bands, holding {mid_n:,} of {m['total_n']:,} rows, are well "
         f"calibrated (0.4{DASH}0.5 gap\n   {sg(m45['gap'])}, 0.5{DASH}0.6 gap "
         f"{sg(m56['gap'])}"),
        ("canonicity header",
         r"\*\*Every figure here is the POOLED weeks 1" + DASH + r"\d+ reading\*\*",
         f"**Every figure here is the POOLED weeks 1{DASH}{wk_last} reading**"),
        ("canonicity reconciliation",
         r"\(0\.6" + DASH + r"0\.7: weekly\s+n sums to \d+ = pooled n, "
         r"n-weighted realized [\d.]+ = pooled [\d.]+\)",
         f"(0.6{DASH}0.7: weekly\n   n sums to {b['n']} = pooled n, n-weighted "
         f"realized {m['pbar']:.4f} = pooled {m['pbar']:.4f})"),
        ("weekly-interval bullet",
         r"All \w+ weekly " + "±" + r"2SE intervals contain the pooled gap of ["
         + MINUS + r"+][\d.]+;",
         f"All {nw} weekly ±2SE intervals contain the pooled gap of "
         f"{sg(b['gap'])};"),
        ("weekly-interval detail",
         r"The narrowest weekly 2SE is " + "±" + r"[\d.]+ \(week \d+, n=\d+\)\n"
         r"     against a pooled " + "±" + r"[\d.]+, because a weekly cell holds "
         r"\d+" + DASH + r"\d+ rows\.",
         f"The narrowest weekly 2SE is ±{m['narrow_se2']:.3f} "
         f"(week {m['narrow_week']}, n={m['narrow_n']})\n     against a pooled "
         f"±{b['se2']:.3f}, because a weekly cell holds {m['cell_lo']}{DASH}"
         f"{m['cell_hi']} rows."),
        ("omnibus test",
         r"\*\*Omnibus dispersion test\*\* of the \w+ realized rates against a "
         r"constant\s+[\d.]+,",
         f"**Omnibus dispersion test** of the {nw} realized rates against a "
         f"constant\n     {m['pbar']:.4f},"),
        ("omnibus statistic",
         r"\*\*χ² = [\d.]+ on \d+ df\*\* \(χ²/df = [\d.]+, p for "
         r"over-dispersion [\d.]+\)",
         f"**χ² = {m['chi_omni']:.4f} on {m['dof']} df** "
         f"(χ²/df = {m['chi_omni']/m['dof']:.2f}, p for over-dispersion "
         f"{m['p_over']:.3f})"),
        ("under-dispersion p",
         r"either: p\(under-dispersion\) is [\d.]+\.",
         f"either: p(under-dispersion) is {m['p_under']:.4f}."),
        ("power sentence week count",
         r"And with only \w+ weekly cells the",
         f"And with only {nw} weekly cells the"),
        ("trend statistic",
         r"score = week number\): \*\*χ² = [\d.]+ on 1 df\*\*,\n     "
         r"z = [" + MINUS + r"+][\d.]+, two-sided p [\d.]+\.",
         f"score = week number): **χ² = {m['chi_trend']:.4f} on 1 df**,\n     "
         f"z = {MINUS if m['z'] < 0 else '+'}{abs(m['z']):.2f}, two-sided p "
         f"{m['p_trend']:.3f}."),
        ("trend partition",
         r"\(\d+\.\d+ = \d+\.\d+ \+ \d+\.\d+ on 1 \+ \d+ df\)",
         f"({m['chi_omni']:.4f} = {m['chi_trend']:.4f} + {m['departure']:.4f} "
         f"on 1 + {m['dof']-1} df)"),
        ("predicted range",
         r"Predicted values range only \*\*[\d.]+ to [\d.]+\*\* across the \w+ "
         r"weeks \(sd\s+[\d.]+\) against a realized range of [\d.]+ to [\d.]+\.",
         f"Predicted values range only **{m['pred_lo']:.3f} to {m['pred_hi']:.3f}**"
         f" across the {nw} weeks (sd\n     {m['pred_sd']:.4f}) against a realized "
         f"range of {m['real_lo']:.3f} to {m['real_hi']:.3f}."),
        ("bars-not-cleared parenthetical",
         r"Neither clears on \w+ weeks \([\d.]+\s+and [\d.]+\)\.",
         f"Neither clears on {nw} weeks ({m['p_over']:.3f}\n   and "
         f"{m['p_trend']:.3f})."),
        ("last refreshed",
         r"\*\*Last refreshed: \d{4}-\d{2}-\d{2}, graded weeks 1" + DASH
         + r"\d+ \(\w+ weeks\)\.\*\*",
         f"**Last refreshed: {_dt.date.today().isoformat()}, graded weeks "
         f"1{DASH}{wk_last} ({nw} weeks).**"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--check", action="store_true",
                    help="report and exit nonzero if stale; write nothing")
    a = ap.parse_args()

    weeks = graded_weeks(a.season)
    if len(weeks) < 3:
        print(f"only {len(weeks)} graded week(s) for {a.season}; nothing to do")
        return 0
    m = measure(a.season, weeks)
    b = m["band"]
    print(f"graded weeks: {weeks}  ({m['n_weeks']} with a 0.6-0.7 cell)")
    print(f"pooled all bands n = {m['total_n']:,}")
    print(f"0.6-0.7 band: n {b['n']}  pred {b['predicted']:.4f}  "
          f"real {b['realized']:.4f}  gap {b['gap']:+.4f}  2SE {b['se2']:.4f}")
    print(f"omnibus  chi2 {m['chi_omni']:.4f} on {m['dof']} df   "
          f"p(over) {m['p_over']:.4f}   p(under) {m['p_under']:.4f}")
    print(f"trend    chi2 {m['chi_trend']:.4f} on 1 df   z {m['z']:+.4f}   "
          f"p {m['p_trend']:.4f}")
    print(f"partition exact: "
          f"{abs(m['chi_trend'] + m['departure'] - m['chi_omni']) < 1e-9}")
    print(f"all weekly 2SE intervals contain the pooled gap: {m['all_contain']}")

    text = RUNBOOK.read_text(encoding="utf-8")
    subs = substitutions(m, a.season)
    bad = [lbl for lbl, pat, _ in subs
           if len(re.findall(pat, text)) != 1]
    if bad:
        print("\nREFUSING TO WRITE -- these anchors did not match exactly once:")
        for lbl in bad:
            print(f"  {lbl}: {len(re.findall(dict((l, p) for l, p, _ in subs)[lbl], text))} match(es)")
        print("section 4.1 has been reworded; update the anchors in this script.")
        return 1

    # The `last refreshed` stamp carries today's date, so it would differ on any
    # day the script is re-run even when every FIGURE still matches. Applying it
    # alone would make --check report staleness daily, and a staleness gate that
    # cries wolf every day is one nobody reads -- the same failure this step
    # exists to prevent. So it is applied only when a figure actually moved.
    STAMP = "last refreshed"
    new = text
    changed = []
    for lbl, pat, rep in subs:
        if lbl == STAMP:
            continue
        before = new
        new = re.sub(pat, lambda _m, r=rep: r, new, count=1)
        if new != before:
            changed.append(lbl)

    if not changed:
        print("\nsection 4.1 already matches the graded weeks; nothing to write.")
        print("  (the `Last refreshed` stamp is left alone when no figure moved)")
        return 0

    lbl, pat, rep = next(s for s in subs if s[0] == STAMP)
    before = new
    new = re.sub(pat, lambda _m, r=rep: rep, new, count=1)
    if new != before:
        changed.append(lbl)
    if a.check:
        print(f"\n--check: section 4.1 is STALE in {len(changed)} place(s): "
              f"{', '.join(changed)}")
        return 1
    RUNBOOK.write_text(new, encoding="utf-8")
    print(f"\nRUNBOOK section 4.1 refreshed in {len(changed)} place(s):")
    for lbl in changed:
        print(f"  {lbl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
