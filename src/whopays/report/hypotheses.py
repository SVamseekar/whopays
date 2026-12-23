"""Preregistered H1-H4 from per-item rows. Every function refuses incomplete designs.

Rows come from `report.analysis.load_parquet`. Filter to one model, task and calibration seed
before calling, because seed repetitions are not independent questions.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from whopays.languages import LANGUAGES
from whopays.stats.bootstrap import (
    benjamini_hochberg,
    paired_binary_pvalues,
    paired_frame_bootstrap,
)
from whopays.stats.mixed import interaction_tests
from whopays.stats.oaxaca import oaxaca
from whopays.stats.shapley import shapley_values

MEAN_COST_LIMIT = 0.01  # one percentage point (PREREGISTRATION H4)
# Fifth amendment (2026-11-13): H1's per-language loss is the share of above-chance accuracy
# lost, so a language near chance cannot look robust only because it has no room to fall.
CHANCE = {"belebele": 0.25, "mgsm": 0.0}


def relative_loss(base, treated, chance: float):
    """1 − (treated − chance) / (base − chance); NaN where base has no headroom above chance."""
    base, treated = np.asarray(base, dtype=float), np.asarray(treated, dtype=float)
    head = base - chance
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(head > 1e-12, (base - treated) / head, np.nan)


def _chance(rows: pd.DataFrame, chance: float | None) -> float:
    if chance is not None:
        return float(chance)
    tasks = set(rows["task"]) if "task" in rows else set()
    if len(tasks) != 1 or next(iter(tasks)) not in CHANCE:
        raise ValueError(f"cannot infer chance level from task {sorted(tasks)}; pass chance=")
    return CHANCE[next(iter(tasks))]


def _panel(rows: pd.DataFrame, column: str = "correct") -> pd.DataFrame:
    if rows.duplicated(["item_id", "lang"]).any():
        raise ValueError("duplicate item/language rows; filter to one configuration")
    panel = rows.pivot(index="item_id", columns="lang", values=column).sort_index().sort_index(
        axis=1)
    if panel.isna().any().any():
        raise ValueError("incomplete item/language panel")
    return panel.astype(float)


def _rho(x, y) -> float | None:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def h1(fp16: pd.DataFrame, treated: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0,
       chance: float | None = None, loss: str = "relative"):
    """Spearman of per-language loss with token premium and with FP16 accuracy, item bootstrap.

    Loss is the share of above-chance FP16 accuracy lost (`relative_loss`; fifth amendment),
    with chance taken from the task (Belebele 0.25, MGSM 0) unless given. `loss="raw"` uses the
    plain accuracy drop, which the fifth amendment requires alongside. H1 predicts positive
    correlation with premium and negative correlation with base accuracy. Supported when an
    interval excludes 0 on its predicted side. A resample whose correlation is undefined (all
    losses tied, or no headroom above chance) counts as -1 for the lower limit and +1 for the
    upper limit, so it can only widen the interval; `undefined_draws` reports how many there were.
    """
    if loss not in ("relative", "raw"):
        raise ValueError(f"unknown loss {loss!r}; use 'relative' or 'raw'")
    level = _chance(fp16, chance)
    base, treat = _panel(fp16), _panel(treated)
    tokens = _panel(fp16, "input_tokens")
    if not base.index.equals(treat.index) or not base.columns.equals(treat.columns):
        raise ValueError("FP16 and treated rows must cover identical items and languages")
    if "en" not in tokens:
        raise ValueError("token premium needs English items")
    premium_items = tokens.div(tokens["en"], axis=0).drop(columns="en")
    accuracy = base[premium_items.columns]
    treated_acc = treat[premium_items.columns]

    def statistics(index):
        before = accuracy.iloc[index].mean().to_numpy()
        after = treated_acc.iloc[index].mean().to_numpy()
        lost = before - after if loss == "raw" else relative_loss(before, after, level)
        if np.isnan(lost).any():
            return None, None
        return (_rho(premium_items.iloc[index].mean().to_numpy(), lost), _rho(before, lost))

    point = statistics(np.arange(len(accuracy)))
    rng = np.random.default_rng(seed)
    n = len(accuracy)
    draws = [statistics(rng.integers(n, size=n)) for _ in range(n_resamples)]
    result = {"chance": level}
    as_predicted = []
    for position, (name, sign) in enumerate((("token_premium", 1), ("fp16_accuracy", -1))):
        values = np.array([np.nan if d[position] is None else d[position] for d in draws])
        low = float(np.quantile(np.nan_to_num(values, nan=-1.0), 0.025))
        high = float(np.quantile(np.nan_to_num(values, nan=1.0), 0.975))
        result[name] = {"rho": point[position], "low": low, "high": high,
                        "undefined_draws": int(np.isnan(values).sum())}
        clear = low > 0 if sign > 0 else high < 0
        as_predicted.append(clear and point[position] is not None)
    result["supported"] = any(as_predicted)
    return result


def h2(rows: pd.DataFrame, weight: str, kv: str, **kwargs):
    """Item-clustered weight × KV interaction tests for one model, task and seed."""
    cells = {(0, 0): ("fp16", "full"), (1, 0): (weight, "full"), (0, 1): ("fp16", kv),
             (1, 1): (weight, kv)}
    frames = []
    for (w, k), (level_w, level_k) in cells.items():
        cell = rows[(rows.weight == level_w) & (rows.kv == level_k) & ~rows.spec.astype(bool)]
        if cell.empty:
            raise ValueError(f"missing factorial cell {level_w}/{level_k}")
        frames.append(pd.DataFrame({"item_id": cell.item_id, "language": cell.lang,
                                    "correct": cell.correct.astype(int), "W": w, "K": k}))
    return interaction_tests(pd.concat(frames, ignore_index=True), **kwargs)


def h3(fp16: pd.DataFrame, treated: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0,
       reference: str = "en") -> pd.DataFrame:
    """English-versus-language Oaxaca on item degradation. Share is undefined for a zero gap.

    Covariates: the language's token count, item length (the English token count of the
    parallel item, so it carries no premium) and the FP16 gold log-probability.
    """
    tokens, logprob = _panel(fp16, "input_tokens"), _panel(fp16, "gold_logprob")
    loss = _panel(fp16) - _panel(treated)
    if reference not in loss:
        raise ValueError("reference language is missing")
    length = tokens[reference].to_numpy()

    def design(lang):
        return np.column_stack([tokens[lang].to_numpy(), length, logprob[lang].to_numpy()])

    rows = []
    for lang in loss.columns:
        if lang == reference:
            continue
        parts = oaxaca(design(reference), loss[reference].to_numpy(), design(lang),
                       loss[lang].to_numpy(), paired=True, n_resamples=n_resamples, seed=seed)
        gap, endowment = parts["gap"]["estimate"], parts["endowment"]["estimate"]
        share = endowment / gap if abs(gap) > 1e-12 else float("nan")
        rows.append({"lang": lang, "gap": gap, "gap_low": parts["gap"]["low"],
                     "gap_high": parts["gap"]["high"], "endowment": endowment,
                     "endowment_low": parts["endowment"]["low"],
                     "endowment_high": parts["endowment"]["high"],
                     "treatment": parts["treatment"]["estimate"],
                     "treatment_low": parts["treatment"]["low"],
                     "treatment_high": parts["treatment"]["high"], "endowment_share": share})
    return pd.DataFrame(rows)


def h3_supported(table: pd.DataFrame) -> bool:
    """Endowment below half of the gap for at least 3 non-Latin-script languages."""
    below = [lang for lang, share in zip(table.lang, table.endowment_share, strict=True)
             if LANGUAGES[lang].script != "Latin" and share == share and share < 0.5]
    return len(below) >= 3


def h4_budget(rows: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0,
              baselines: tuple[str, ...] | None = None, column: str = "correct",
              higher_is_better: bool = True) -> dict:
    """One budget: minimax against the best baseline, with item-paired percentile intervals.

    `rows` holds item_id, lang, `column` and method, including `fp16`, `minimax`, and `average`.
    A language's degradation is its mean change in `column` against FP16, signed so that larger
    is worse: accuracy drop for `correct`, NLL increase for `nll_sum` (`higher_is_better=False`;
    sixth amendment). The best baseline is reselected inside each resample, so its choice is not
    treated as known. Mean cost and price of parity are in the same unit, worse-is-positive.
    """
    methods = {m: _panel(g, column).to_numpy() for m, g in rows.groupby("method")}
    for required in ("fp16", "minimax", "average"):
        if required not in methods:
            raise ValueError(f"H4 needs the {required} method")
    names = list(baselines or [m for m in methods if m not in ("fp16", "minimax")])
    if len({v.shape for v in methods.values()}) != 1:
        raise ValueError("H4 methods must cover identical items and languages")
    sign = 1.0 if higher_is_better else -1.0

    def estimate(index):
        reference = methods["fp16"][index].mean(axis=0)
        worst = {m: float((sign * (reference - methods[m][index].mean(axis=0))).max())
                 for m in ["minimax", *names]}
        mean = {m: sign * float(methods[m][index].mean())
                for m in ["minimax", "average", *names]}
        best = min(names, key=lambda m: worst[m])
        return (worst[best] - worst["minimax"], mean[best] - mean["minimax"],
                mean["average"] - mean["minimax"], best, worst["minimax"], worst[best])

    n_items = methods["fp16"].shape[0]
    point = estimate(np.arange(n_items))
    rng = np.random.default_rng(seed)
    draws = [estimate(rng.integers(n_items, size=n_items))[:3] for _ in range(n_resamples)]
    low, high = np.quantile(np.array(draws), [0.025, 0.975], axis=0)
    return {"improvement": point[0], "improvement_low": float(low[0]),
            "improvement_high": float(high[0]), "mean_cost": point[1],
            "mean_cost_low": float(low[1]), "mean_cost_high": float(high[1]),
            "price_of_parity": point[2], "price_low": float(low[2]), "price_high": float(high[2]),
            "best_baseline": point[3], "worst_minimax": point[4], "worst_baseline": point[5],
            "n_items": int(n_items)}


def k3_verdict(budgets: list[dict]) -> str:
    """H4 holds unless the CI includes 0, or the mean cost is above 1 point, at 2+ budgets."""
    failing = sum(not (b["improvement_low"] > 0) or b["mean_cost"] > MEAN_COST_LIMIT
                  for b in budgets)
    return "NEGATIVE_RESULT" if failing >= 2 else "POSITIVE"


def language_config_table(rows: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0,
                          q: float = 0.05) -> pd.DataFrame:
    """Δ accuracy against FP16 per language × config, paired CI, McNemar p, BH over the family."""
    factors = [c for c in ("model", "task", "weight", "kv", "calib", "seed") if c in rows]
    plain = rows[~rows.spec.astype(bool)]
    baseline = plain[(plain.weight == "fp16") & (plain.kv == "full")]
    records = []
    for config, group in plain.groupby(factors, sort=True):
        settings = dict(zip(factors, config, strict=True))
        if settings["weight"] == "fp16" and settings["kv"] == "full":
            continue
        reference = baseline[(baseline.model == settings["model"])
                             & (baseline.task == settings["task"])]
        ci = paired_frame_bootstrap(reference, group, language="lang", n_resamples=n_resamples,
                                    seed=seed)
        a, b = _panel(reference), _panel(group)
        pvalues = paired_binary_pvalues(a.to_numpy().astype(int), b.to_numpy().astype(int))
        for i, lang in enumerate(a.columns):
            records.append({**settings, "lang": lang, "delta": float(ci.estimate[i]),
                            "low": float(ci.low[i]), "high": float(ci.high[i]),
                            "pvalue": float(pvalues[i])})
    table = pd.DataFrame(records)
    if table.empty:
        return table
    table["p_bh"] = benjamini_hochberg(table.pvalue.to_numpy())
    table["reject"] = table.p_bh <= q
    return table


def kv_within_model_table(rows: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0,
                          q: float = 0.05) -> pd.DataFrame:
    """Δ accuracy of each KV policy against the full cache of the same weights, per language.

    Pairs items within one model, task, weight, calibration and seed, so GPTQ seed noise (up to
    4.9 points per language at 1.5B W4, RUN_LOG 20) cancels instead of entering the KV effect.
    BH runs over every returned contrast. Cells whose languages differ from the full cache's
    are skipped. `kept_share` is retained context tokens over context tokens (eviction only).
    Descriptive: H2's confirmatory test is the interaction family (`h2`).
    """
    factors = ["model", "task", "weight", "calib", "seed"]
    plain = rows[~rows.spec.astype(bool) & (rows.kv != "evict_share")]
    records = []
    for key, group in plain.groupby(factors, sort=True):
        base = group[group.kv == "full"]
        if base.empty:
            continue
        for kv in sorted(set(group.kv) - {"full"}):
            treated = group[group.kv == kv]
            if set(treated.lang) != set(base.lang):
                continue
            ci = paired_frame_bootstrap(base, treated, language="lang",
                                        n_resamples=n_resamples, seed=seed)
            a, b = _panel(base), _panel(treated)
            pvalues = paired_binary_pvalues(a.to_numpy().astype(int), b.to_numpy().astype(int))
            kept = {}
            if kv.startswith("evict") and "kept_context_tokens" in treated:
                sums = treated.groupby("lang")[["kept_context_tokens", "context_tokens"]].sum()
                kept = (sums.kept_context_tokens / sums.context_tokens).to_dict()
            for i, lang in enumerate(a.columns):
                records.append({**dict(zip(factors, key, strict=True)), "kv": kv, "lang": lang,
                                "base": float(a[lang].mean()), "delta": float(ci.estimate[i]),
                                "low": float(ci.low[i]), "high": float(ci.high[i]),
                                "pvalue": float(pvalues[i]),
                                "kept_share": float(kept.get(lang, np.nan))})
    table = pd.DataFrame(records)
    if table.empty:
        return table
    table["p_bh"] = benjamini_hochberg(table.pvalue.to_numpy())
    table["reject"] = table.p_bh <= q
    return table


def attribution(rows: pd.DataFrame, lang: str, weight: str, kv: str, metric: str = "correct"):
    """Shapley contribution of weight, KV and speculation over one eight-cell sub-grid."""
    players = {"W": ("weight", weight, "fp16"), "K": ("kv", kv, "full"), "S": ("spec", True, False)}
    frame = rows[rows.lang == lang]
    values = {}
    for size in range(4):
        for coalition in combinations(players, size):
            cell = frame
            for name, (column, on, off) in players.items():
                cell = cell[cell[column] == (on if name in coalition else off)]
            if cell.empty:
                raise ValueError(f"missing factorial cell {coalition}")
            values[frozenset(coalition)] = float(cell[metric].astype(float).mean())
    return shapley_values(values)
