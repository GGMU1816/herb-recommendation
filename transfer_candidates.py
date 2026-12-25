"""比较跨处方来源的排序策略。所有用药信号只取自当前折的训练处方。"""
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn.functional import normalize


def symptom_ratio(features, train_ids, target_ids, n):
    def rate(ids):
        counts = np.zeros(n)
        for u in ids:
            counts[features[u]] += 1
        return (counts + 1) / (len(ids) + 1)

    return np.clip(rate(target_ids) / rate(train_ids), 0.15, 10.0)


def recipe_groups(ids, labels):
    groups = defaultdict(list)
    for u in sorted(ids):
        groups[tuple(sorted(labels[u]))].append(u)
    return groups


def group_partition(ids, labels, features, ratio, seed, target_like, fraction=0.15):
    # 同一药品集合整体留出。输入分布相似的验证更重视测试中较多见的症状。
    rng = np.random.default_rng(seed)
    groups = recipe_groups(ids, labels)
    keys = list(groups)
    rates = np.ones(len(keys))
    if target_like:
        rates = np.array(
            [np.mean([np.exp(np.log(ratio[features[u]]).mean()) for u in groups[k]]) for k in keys]
        ).clip(0.25, 4)
    order = np.argsort(rng.exponential(size=len(keys)) / rates)
    goal = round(fraction * len(ids))
    val = []
    for i in order:
        val.extend(groups[keys[i]])
        if len(val) >= goal:
            break
    return sorted(set(ids) - set(val)), sorted(val)


def _order(scores):
    return np.argsort(-scores, axis=1, kind="stable")[:, :5]


def candidate_scores(
    features, labels, train, query, names, num_items, ratio, advanced=True, raw=False
):
    # 按症状组合汇总训练处方，但每条处方独立贡献；候选用相同排序规则。
    pat = lambda u: tuple(sorted(features[u]))
    known = sorted({pat(u) for u in train})
    qpat = sorted({pat(u) for u in query})
    pi = {v: i for i, v in enumerate(known)}
    qi = {v: i for i, v in enumerate(qpat)}
    qrows = np.array([qi[pat(u)] for u in query])
    r = np.array([pi[pat(u)] for u in train])
    n, m = len(names), num_items

    def incidence(patterns):
        matrix = np.zeros((len(patterns), n), np.float32)
        for i, p in enumerate(patterns):
            matrix[i, list(p)] = 1
        return matrix

    x, v = incidence(known), incidence(qpat)
    y = np.zeros((len(train), m), np.float32)
    recipes = []
    for i, u in enumerate(train):
        ids = tuple(sorted(labels[u]))
        y[i, list(ids)] = 1
        recipes.append(ids)
    size = y.sum(1)
    pcounts = np.bincount(r, minlength=len(known))
    groups = Counter(recipes)
    xy = Counter(zip(r, recipes))
    dup = np.array([1 / xy[(p, k)] for p, k in zip(r, recipes)], np.float32)
    recipe_dup = np.array([1 / groups[k] for k in recipes], np.float32)

    def mat(arr):
        return torch.from_numpy(np.asarray(arr, dtype=np.float32))

    xmat, vmat = mat(x), mat(v)
    yn = mat(y)
    yfreq = yn.sum(0)
    # 平滑的药品条件频率，可由同一处方其他药品传播到未匹配的药品。
    graph = yn.T @ yn
    graph.fill_diagonal_(0)
    degrees = graph.sum(1).clamp_min(1)
    transition = graph / degrees[:, None]
    # 语义近邻只使用发布的症状名称，不引入外部处方。
    sem = normalize(names - names.mean(0), dim=1)
    name_sim = sem @ sem.T
    name_sim.fill_diagonal_(0)
    name_sim = name_sim.clamp_min(0).pow(6)
    qseen = np.array([pi.get(p, -1) for p in qpat])
    ratio_train = np.array([np.exp(np.log(ratio[features[u]]).mean()) for u in train])
    # 以其他处方记录的症状频率观察药品与目标域症状的关联，得分采取平滑。
    affinity = ((mat(ratio_train) @ yn + 35) / (yfreq + 35)).clamp(0.6, 2.2)
    # 借助相同药方其他记录建立剂型/来源近似权重，避免单条记录作用无限放大。
    out = {}

    def smooth(weight, alpha=5, semantic=False, subset=False, herb_prior=None):
        weight = np.asarray(weight, np.float32)
        grouped = torch.zeros(len(known), m)
        grouped.index_add_(0, torch.from_numpy(r), yn * mat(weight[:, None]))
        totals = mat(np.bincount(r, weights=weight, minlength=len(known)))
        freq = grouped.sum(0) / totals.sum()
        support = xmat.T @ totals
        single = (xmat.T @ grouped + alpha * freq) / (support[:, None] + alpha)
        if semantic:
            pool = (name_sim @ single) / name_sim.sum(1, keepdim=True).clamp_min(1e-9)
            strength = 12 / (support + 12)
            single = single * (1 - strength[:, None]) + pool * strength[:, None]
        back = (vmat @ single) / vmat.sum(1, keepdim=True)
        if subset:
            # 多症状记录也借用训练中完整出现的真子集，可跨不同完整组合累积证据。
            lengths = xmat.sum(1)
            overlaps = vmat @ xmat.T
            proper = (
                (overlaps == lengths[None, :])
                & (lengths[None, :] >= 2)
                & (lengths[None, :] < vmat.sum(1)[:, None])
            )
            weights = proper.float() * (lengths[None, :] - 1).clamp_min(0).square()
            back = (weights @ grouped + 5 * back) / (weights @ totals[:, None] + 5)
        match = torch.from_numpy(qseen.clip(0))
        exists = mat((qseen >= 0)[:, None])
        score = (grouped[match] * exists + alpha * back) / (totals[match, None] * exists + alpha)
        if herb_prior is not None:
            score = score * herb_prior
        return score

    standard = smooth(np.ones(len(train)))
    out["original"] = standard
    out["dedup"] = smooth(np.sqrt(dup * recipe_dup))
    out["length_positive"] = smooth(np.clip(size / 6.5, 0.25, 3))
    out["length_negative"] = smooth(10 / (5 + size), alpha=2)
    out["robust_freq"] = smooth(
        np.sqrt(dup * recipe_dup) * np.sqrt(size / 6.5), alpha=12, semantic=True, subset=True
    )
    out["prior_transfer"] = standard * affinity.pow(0.8)
    out["subset_semantic"] = smooth(np.ones(len(train)), alpha=5, semantic=True, subset=True)
    # 第二路线：在症状名称、处方中的药品分布两种空间中检索相关症状。
    pos = torch.zeros(len(known), m)
    pos.index_add_(0, torch.from_numpy(r), yn)
    sj = xmat.T @ pos
    contextual = normalize(sj / (yfreq + 3).sqrt(), dim=1)
    sim = (0.6 * (contextual @ contextual.T) + 0.4 * (sem @ sem.T)).clamp_min(0).pow(5)
    sim.fill_diagonal_(0)
    freq_s = (sj + 6 * yfreq / len(train)) / ((xmat.T @ mat(pcounts))[:, None] + 6)
    near = (vmat @ (sim @ freq_s / sim.sum(1, keepdim=True).clamp_min(1e-9))) / vmat.sum(
        1, keepdim=True
    )
    out["symptom_graph"] = 0.75 * standard + 0.25 * near
    # 药品共方图传播，以及只用前几味高分药作锚点的传播。
    gs = standard @ transition
    for name, score in [("herb_graph", gs), ("adaptive_graph", gs * affinity)]:
        out[name] = 0.65 * standard + 0.35 * score * (
            standard.sum(1, keepdim=True) / score.sum(1, keepdim=True).clamp_min(1e-6)
        )
    out["popular_prior"] = standard * (yfreq / yfreq.max() + 0.005).pow(0.2)
    out["long_graph"] = 0.65 * out["length_positive"] + 0.35 * out["herb_graph"]
    out["domain_graph"] = 0.5 * out["robust_freq"] + 0.5 * out["adaptive_graph"]
    # 大规模多标签朴素贝叶斯。每种症状对药品贡献的是相对全局基率的证据。
    freq = (yfreq + 0.1) / (len(train) + 1)
    loglift = torch.log((freq_s + 0.0001) / (freq + 0.0001))
    nb = freq[None, :] * torch.exp((vmat @ loglift) / vmat.sum(1, keepdim=True).sqrt())
    out["bayes"] = 0.45 * standard + 0.55 * nb
    if advanced:
        out.update(
            advanced_candidates(
                xmat, vmat, yn, r, qseen, pcounts, dup, recipe_dup, standard, freq, nb, near
            )
        )
        out.update(retrieval_candidates(xmat, vmat, yn, r, dup, recipe_dup, standard, nb))
    if raw:
        return out, qrows
    return {k: _order(a.numpy())[qrows] for k, a in out.items()}


def retrieval_candidates(x, v, y, rows, dup, recipe_dup, old, nb):
    """全症状包含关系检索，以及基于用药的处方簇生成模型。"""
    r = torch.from_numpy(rows)
    counts = torch.bincount(r, minlength=len(x)).float()
    pos = torch.zeros(len(x), y.shape[1])
    pos.index_add_(0, r, y)
    lx = x.sum(1)
    lv = v.sum(1, keepdim=True)
    overlap = v @ x.T
    freq = y.mean(0)
    weighted = torch.from_numpy((dup * recipe_dup) ** 0.25)
    pos_w = torch.zeros_like(pos)
    pos_w.index_add_(0, r, y * weighted[:, None])
    wsum = torch.zeros_like(counts)
    wsum.index_add_(0, r, weighted)
    # 完全包含所有查询症状的历史样本优先，并允许小样本时回退。
    sup = (overlap == lv).float() / lx[None, :].sqrt()
    smooth = 8.0
    subset = (sup @ pos_w + smooth * nb) / (sup @ wsum[:, None] + smooth)
    idf = (len(y) / (x.T @ counts + 1)).log().clamp_min(0.25)
    intersect = (v * idf) @ x.T
    sim = intersect / ((v @ idf[:, None]).sqrt() * (x @ idf).sqrt()[None, :]).clamp_min(1e-6)
    kernel = sim.pow(4)
    retrieve = (kernel @ pos_w + 5 * freq) / (kernel @ wsum[:, None] + 5)
    hierarchical = 0.45 * nb + 0.35 * subset + 0.2 * retrieve
    result = {
        "superset": subset,
        "overlap_knn": retrieve,
        "hierarchical": hierarchical,
        "hierarchical_exact": 0.75 * hierarchical + 0.25 * old,
    }
    # 药品共同出现的处方簇。预测时只能看到症状，簇概率通过训练处方学习。
    # 对稀有药采用有限的逆频率权重，采用低维投影以控制 CPU 计算量。
    ys = normalize(y / (freq + 0.005).pow(0.25)[None, :], dim=1)
    cov = ys.T @ ys
    _, basis = torch.linalg.eigh(cov)
    emb = normalize(ys @ basis[:, -64:], dim=1)
    rng = np.random.default_rng(742)
    initial = rng.choice(len(y), 192, replace=False)
    centers = emb[initial]
    for _ in range(12):
        near = (emb @ centers.T).argmax(1)
        agg = torch.zeros_like(centers)
        agg.index_add_(0, near, emb)
        centers = normalize(agg + 0.01 * centers, dim=1)
    sim = emb @ centers.T
    affinity = (sim * 15).softmax(1)
    # 每个簇用训练内多条处方的平均用药表示。
    cluster_n = affinity.sum(0)
    cluster_y = (affinity.T @ y + 3 * freq) / (cluster_n[:, None] + 3)
    by_pattern = torch.zeros(len(x), len(centers))
    by_pattern.index_add_(0, r, affinity)
    prior = (cluster_n + 0.01) / (len(y) + 0.01 * len(centers))
    c_single = (x.T @ by_pattern + 8 * prior) / ((x.T @ counts)[:, None] + 8)
    cp = (prior.log() + v @ (c_single / prior).clamp_min(1e-7).log() / lv.sqrt()).softmax(1)
    cluster_pred = cp @ cluster_y
    result["latent_recipe"] = cluster_pred
    result["latent_bayes"] = 0.3 * cluster_pred + 0.5 * hierarchical + 0.2 * old
    # Shrink directly observed drug associations towards probabilities from similar drug sets.
    result["latent_log_bayes"] = hierarchical.clamp_min(1e-7).pow(0.8) * cluster_pred.clamp_min(
        1e-7
    ).pow(0.2)
    return result


def advanced_candidates(x, v, y, rows, matched, support, dup, recipe_dup, old, prior, nb, near):
    """分症状数建模的贝叶斯条件概率、稀疏多标签逻辑回归及混合模型。"""
    r = torch.from_numpy(rows)
    length = x.sum(1)
    query_len = v.sum(1, keepdim=True)
    counts = torch.from_numpy(support).float()
    out = {}

    def empirical(weights):
        group = torch.zeros(len(x), y.shape[1])
        group.index_add_(0, r, y * weights[:, None])
        totals = torch.zeros(len(x))
        totals.index_add_(0, r, weights)
        return group, totals

    raw, totals = empirical(torch.ones(len(r)))

    def conditional(group, mass):
        freq = (group.sum(0) + 0.1) / (mass.sum() + 1)
        single = (x.T @ group + 4 * freq) / ((x.T @ mass)[:, None] + 4)
        logratio = (single.clamp_min(1e-7) / freq).log()
        scores = freq * (v @ logratio / query_len.sqrt()).exp()
        length_scores = []
        for lower, upper in [(1, 1), (2, 2), (3, 4), (5, 100)]:
            mask = (length >= lower) & (length <= upper)
            pool = (group[mask].sum(0) + 100 * freq) / (mass[mask].sum() + 100)
            length_scores.append((pool / freq).clamp(0.15, 5))
        which = (
            torch.where(query_len <= 2, query_len - 1, torch.where(query_len <= 4, 2, 3))
            .long()
            .flatten()
        )
        return scores, scores * torch.stack(length_scores)[which].sqrt()

    _, by_length = conditional(raw, totals)
    # 降低同一药方反复收录的权重，使新处方的药品估计更平滑。
    dedup_w = torch.from_numpy((dup * recipe_dup) ** 0.25)
    ng, nm = empirical(dedup_w)
    dedup_nb, dedup_len = conditional(ng, nm)
    ix = torch.from_numpy(matched.clip(0))
    present = torch.tensor(matched >= 0)[:, None]
    exact = (ng[ix] * present) / (nm[ix, None] * present).clamp_min(1)
    # 新组合主要依靠跨组合证据，小样本完整匹配只做部分修正。
    confidence = (nm[ix, None] * present) / (nm[ix, None] * present + 35)
    partial = dedup_len * (1 - 0.45 * confidence) + exact * (0.45 * confidence)
    out.update(
        bayes_only=nb,
        bayes_shrunk=0.2 * old + 0.8 * nb,
        length_bayes=0.25 * old + 0.75 * by_length,
        robust_bayes=0.2 * old + 0.8 * dedup_nb,
        recipe_bayes=partial,
        smooth_bayes=0.85 * partial + 0.15 * near,
    )
    # 每种药训练一个独立的逻辑回归，利用同一症状组合下的阳性数合并似然。
    # 稀疏乘法和手工计算梯度只用于加速，未读取预测处方的用药情况。
    xs = x.to_sparse().coalesce()
    xt = xs.t().coalesce()
    qx = v.to_sparse().coalesce()

    def logistic(group, mass, reg):
        baseline = (group.sum(0) + 0.1) / (mass.sum() + 1)
        intercept = torch.logit(baseline)
        weight = torch.zeros(x.shape[1], y.shape[1])
        bias = torch.zeros_like(intercept)
        accumulator = torch.zeros_like(weight)
        bacc = torch.zeros_like(bias)
        for _ in range(65):
            predicted = (torch.sparse.mm(xs, weight) + bias + intercept).sigmoid()
            residual = mass[:, None] * predicted - group
            dw = torch.sparse.mm(xt, residual) + reg * weight
            db = residual.sum(0) + reg * bias
            accumulator.addcmul_(dw, dw)
            bacc.addcmul_(db, db)
            weight.addcdiv_(dw, accumulator.sqrt() + 1e-6, value=-0.7)
            bias.addcdiv_(db, bacc.sqrt() + 1e-6, value=-0.7)
        return (torch.sparse.mm(qx, weight) + intercept + bias).sigmoid()

    lr = logistic(raw, counts, 2.0)
    out["logistic"] = lr
    out["logistic_bayes"] = 0.45 * lr + 0.55 * partial
    out["logistic_exact"] = 0.4 * lr + 0.4 * partial + 0.2 * old
    return out
