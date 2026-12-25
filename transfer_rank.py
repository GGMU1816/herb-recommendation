"""以整套药品标签为组做折外训练，学习各召回方法的候选药校正量。"""
from collections import Counter

import numpy as np
import torch

from transfer_candidates import candidate_scores, recipe_groups


BASE_MODELS = (
    "original",
    "bayes_only",
    "robust_bayes",
    "logistic",
    "superset",
    "overlap_knn",
    "hierarchical",
    "latent_recipe",
    "symptom_graph",
    "prior_transfer",
    "length_positive",
)
BASE_COLUMNS = 11 + 5 * len(BASE_MODELS)


def diversity_features(features, labels, train, patterns, items, base, n, m):
    """区分由多个不同药方支持的药品关联，以及由少数相同药方造成的高频。"""
    counts = Counter((tuple(sorted(features[u])), tuple(sorted(labels[u]))) for u in train)
    symptom_rx = Counter()
    recipe_freq = Counter()
    for (pattern, recipe), count in counts.items():
        recipe_freq[recipe] += count
        for s in pattern:
            symptom_rx[s, recipe] += count
    total = np.zeros((n, m), np.float32)
    distinct = np.zeros_like(total)
    largest = np.zeros_like(total)
    for (s, recipe), count in symptom_rx.items():
        ids = list(recipe)
        total[s, ids] += count
        distinct[s, ids] += 1
        largest[s, ids] = np.maximum(largest[s, ids], count)
    global_stats = np.zeros((5, m), np.float32)
    for recipe, count in recipe_freq.items():
        ids = list(recipe)
        global_stats[0, ids] += count
        global_stats[1, ids] += 1
        global_stats[2, ids] += count * len(recipe)
        global_stats[3, ids] += count * (len(recipe) <= 3)
        global_stats[4, ids] += count * (len(recipe) >= 9)
    g = global_stats[0] + 1
    signals = []
    for statistic in [
        global_stats[1] / g,
        global_stats[2] / g / 10,
        global_stats[3] / g,
        global_stats[4] / g,
    ]:
        value = statistic[items]
        signals.extend([value, value * base])
    total_s, unique_s, max_s = [np.zeros_like(base) for _ in range(3)]
    for i, p in enumerate(patterns):
        ix = np.ix_(list(p), items[i])
        total_s[i] = total[ix].sum(0)
        unique_s[i] = distinct[ix].sum(0)
        max_s[i] = largest[ix].max(0)
    for val in [
        np.log1p(total_s) / 5,
        np.log1p(unique_s) / 5,
        (unique_s + 1) / (total_s + 2),
        max_s / (total_s + 2),
    ]:
        signals.extend([val, val * base])
    return signals


def evidence(features, labels, train, query, names, num_items, ratio):
    scores, rows = candidate_scores(
        features, labels, train, query, names, num_items, ratio, raw=True
    )
    prior = np.zeros(num_items, np.float32)
    seen = Counter()
    for u in train:
        seen[tuple(sorted(features[u]))] += 1
        prior[list(labels[u])] += 1
    prior /= len(train)
    patterns = sorted({tuple(sorted(features[u])) for u in query})
    support = np.log1p([seen[p] for p in patterns])[:, None] / 5
    length = np.log([len(p) for p in patterns])[:, None]
    baseline = 0.55 * scores["hierarchical"] + 0.25 * scores["logistic"] + 0.2 * scores["original"]
    # 排名前40作为候选，并确保各路前5均有机会进入候选集。
    priority = np.argsort(np.argsort(-baseline.numpy(), axis=1, kind="stable"), axis=1) * 1.0
    for name in BASE_MODELS:
        best = np.argsort(-scores[name].numpy(), axis=1, kind="stable")[:, :5]
        local = np.take_along_axis(priority, best, axis=1)
        np.put_along_axis(priority, best, np.minimum(local, local * 0.001 + 5), axis=1)
    items = np.sort(np.argsort(priority, axis=1, kind="stable")[:, :40], axis=1)
    i = np.arange(len(items))[:, None]
    base = baseline.numpy()[i, items]
    pop = prior[items]
    signals = [
        np.ones_like(base),
        pop,
        np.sqrt(pop),
        base,
        base * base,
        support,
        length,
        base * support,
        base * length,
        pop * support,
        pop * length,
    ]
    for name in BASE_MODELS:
        value = scores[name].numpy()[i, items]
        signals.extend(
            [
                value,
                value * value,
                (value - base) * support,
                (value - base) * length,
                (value - base) * np.sqrt(pop),
            ]
        )
    signals.extend(
        diversity_features(features, labels, train, patterns, items, base, len(names), num_items)
    )
    signals = np.stack(np.broadcast_arrays(*signals), axis=-1).astype(np.float32)
    return scores, rows, items, base, signals


def fit(features, labels, train, names, m, ratio):
    groups = list(recipe_groups(train, labels).values())
    np.random.default_rng(63001).shuffle(groups)
    accum = None
    rhs = None
    for j in range(3):
        val = sorted(u for group in groups[j::3] for u in group)
        fit_ids = sorted(set(train) - set(val))
        _, rows, items, base, signals = evidence(features, labels, fit_ids, val, names, m, ratio)
        for start in range(0, len(val), 256):
            ids = val[start : start + 256]
            rr = rows[start : start + len(ids)]
            ix = items[rr]
            target = np.zeros_like(ix, dtype=np.float64)
            mass = np.ones((len(ids), 1))
            for a, u in enumerate(ids):
                gold = labels[u]
                target[a, :] = [h in gold for h in ix[a]]
                mass[a] = np.exp(np.log(ratio[features[u]]).mean()).clip(0.4, 2)
            # 同时估计普通阳性概率和按 F1 调整的效用，后者在新域可能偏向短方。
            sizes = np.array([len(labels[u]) for u in ids])
            target_f1 = target * (10 / (5 + sizes[:, None]))
            residual = np.stack([target - base[rr], target_f1 - base[rr]], axis=-1)
            scale = np.sqrt(mass)[:, :, None]
            design = torch.from_numpy((signals[rr] * scale).reshape(-1, signals.shape[-1]))
            res = torch.from_numpy((residual * scale).reshape(-1, 2))
            if accum is None:
                accum = torch.zeros(design.shape[1], design.shape[1], dtype=torch.float64)
                rhs = torch.zeros(design.shape[1], 2, dtype=torch.float64)
            accum.addmm_(design.T, design)
            rhs.addmm_(design.T, res)
    reg = accum.diagonal().clone().clamp_min(0.01) * 0.004
    reg[0] = 0
    accum.diagonal().add_(reg)
    original = torch.linalg.solve(accum[:BASE_COLUMNS, :BASE_COLUMNS], rhs[:BASE_COLUMNS])
    expanded = torch.linalg.solve(accum, rhs)
    return original.float().numpy(), expanded.float().numpy()


def rankers(rows, items, base, features, coef):
    correction = features[:, :, :BASE_COLUMNS] @ coef[0]
    expanded = features @ coef[1]
    candidates = {
        "base_blend": base,
        "group_rank": base + 0.7 * correction[:, :, 0],
        "group_f1": base + 0.7 * correction[:, :, 1],
        "group_balanced": base + 0.5 * (0.5 * correction[:, :, 0] + 0.5 * correction[:, :, 1]),
        "diversity_rank": base + 0.75 * expanded[:, :, 0],
        "diversity_f1": base + 0.75 * expanded[:, :, 1],
        "diversity_mixed": base + 0.8 * (0.55 * expanded[:, :, 0] + 0.45 * expanded[:, :, 1]),
    }
    predictions = {}
    for name, score in candidates.items():
        if not np.isfinite(score).all():
            raise ValueError("药品分数不全为有限数")
        top = np.argsort(-score, axis=1, kind="stable")[:, :5]
        predictions[name] = np.take_along_axis(items, top, axis=1)[rows]
    return predictions
