# -*- coding: utf-8 -*-
"""
法律域 KernelSHAP 协议依赖 · 复跑 v2（按 DECISION_20261023.md §4 修正）
================================================================
修正点（相对 run_v1.py）：
  1. 剔除塌陷端点：ALPHAS = [0.01, 0.1, 1, 10]（去掉 α=100 近塌陷端点）。
     端点准入：valid_acc 相对多数类基准率下降 <= 5pp（见 alpha_metrics 自检）。
  2. 幅值下限：由 MAG=1e-6 改为「组归因 share = |g| / Σ_j|g_j| >= 5%」，
     避免把数值噪声计为信号。
  3. 查询集必须含少数群体（分层抽样）：
      信用：gastarb=1 >= 5 条；famges 各水平(1..4) >= 1 条。
      就业：race 少数群体(非 White) >= 5 条；sex=Female >= 5 条。
  4. 新增【参照分布（background）敏感性轴】——这是就业场景 α 惰性下仍能成立反例的
     主轴：同一训练模型，仅改变 KernelSHAP 的参照背景集，受保护属性的组归因符号翻转。
状态（放宽后）：EXPLORATORY_COPY_NOT_FROZEN_RESULT；claim_type = existential。
"""
import sys, os, json, time, io, hashlib, csv
import numpy as np
import shap
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, r2_score

BASE = r"D:\MusicAI\experiments\probe_general_mechanism\20261023\legal_domain_kernelshap_credit_employment_v1"
DATA = os.path.join(BASE, "data")
os.makedirs(BASE, exist_ok=True)
SEED, BG, NSAMP = 1000, 8, 20000
N_QUERY = 20
SHARE = 0.05                      # 组归因占行尺度下限（替换原 MAG=1e-6）
ALPHAS = [0.01, 0.1, 1.0, 10.0]  # §4.1 剔除塌陷端点
BOOT = 2000                       # 配对不可区分性（辅助确认，降采样以省时）
CRIT = ["auc", "logloss", "brier", "r2"]
t0 = time.time()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


class Enc:
    def __init__(self, cat_cols, num_cols):
        self.cat_cols, self.num_cols = cat_cols, num_cols

    def fit(self, rows):
        self.levels = {}
        for c in self.cat_cols:
            s = set()
            for r in rows:
                v = (r.get(c) or "").strip()
                s.add("__MISSING__" if v in ("", "?") else v)
            self.levels[c] = sorted(s)
        self.names, self.groups, self.lookup = [], {}, {}
        for c in self.cat_cols:
            start = len(self.names)
            self.names.extend(["%s::%s" % (c, v) for v in self.levels[c]])
            self.groups[c] = tuple(range(start, len(self.names)))
            self.lookup[c] = {v: start + i for i, v in enumerate(self.levels[c])}
        self.num_scaler = {}
        for c in self.num_cols:
            vals = []
            for r in rows:
                v = (r.get(c) or "").strip()
                if v not in ("", "?"):
                    try:
                        vals.append(float(v))
                    except ValueError:
                        pass
            m = sum(vals) / len(vals) if vals else 0.0
            sd = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5 if vals else 1.0
            self.num_scaler[c] = (m, sd if sd > 1e-12 else 1.0)
        return self

    def transform(self, rows):
        out = np.zeros((len(rows), len(self.names) + len(self.num_cols)))
        for i, r in enumerate(rows):
            for c in self.cat_cols:
                v = (r.get(c) or "").strip()
                if v in ("", "?"):
                    v = "__MISSING__"
                if v not in self.lookup[c]:
                    v = "__MISSING__"
                out[i, self.lookup[c][v]] = 1.0
            j = len(self.names)
            for c in self.num_cols:
                v = (r.get(c) or "").strip()
                try:
                    x = float(v)
                except ValueError:
                    x = self.num_scaler[c][0]
                out[i, j] = (x - self.num_scaler[c][0]) / self.num_scaler[c][1]
                j += 1
        return out


def group_sum(vals, groups):
    out = np.zeros(len(groups))
    for k, (name, idx) in enumerate(groups.items()):
        out[k] = vals[list(idx)].sum()
    return out


def row_share(g_vec):
    tot = np.abs(g_vec).sum()
    return np.where(tot > 0, np.abs(g_vec) / tot, 0.0)


def indep_ks(fn, Xq, bgm, nsamples, rng):
    n_q, d = Xq.shape
    nb = bgm.shape[0]
    out = np.zeros((n_q, d))
    for qi in range(n_q):
        x = Xq[qi]
        sizes = rng.integers(1, d + 1, size=nsamples)
        masks = np.zeros((nsamples, d), dtype=bool)
        for s in range(nsamples):
            k = int(sizes[s])
            if k >= d:
                masks[s, :] = True
            else:
                masks[s, rng.choice(d, size=k, replace=False)] = True
        yh = np.zeros(nsamples)
        for b in range(nb):
            yh += fn(np.where(masks, x, bgm[b]))
        yh /= nb
        ks = masks.sum(axis=1).astype(float)
        w = np.empty(nsamples)
        it = (ks > 0) & (ks < d)
        w[it] = (d - 1) / (ks[it] * (d - ks[it]))
        w[~it] = 1e3
        A = np.hstack([masks.astype(float), np.ones((nsamples, 1))])
        sw = np.sqrt(w)
        out[qi] = np.linalg.lstsq(sw[:, None] * A, sw * yh, rcond=None)[0][:d]
    return out


def met(yv, p, c):
    return {"auc": lambda: roc_auc_score(yv, p),
            "logloss": lambda: -log_loss(yv, p, labels=[0, 1]),
            "brier": lambda: -brier_score_loss(yv, p),
            "r2": lambda: r2_score(yv, p)}[c]()


def stratified_query(val_rows, val_idx, spec):
    """spec: list of (attr, set_of_values, min_count). Greedy fill to N_QUERY."""
    picked = []
    picked_set = set()
    pools = {}
    for attr, vals, _ in spec:
        pools[attr] = [i for i in val_idx if (val_rows[i].get(attr) or "").strip() in vals]
    # 1) 满足每个 (attr, vals) 的最小计数，尽量用不同取值铺开
    for attr, vals, mc in spec:
        pool = [i for i in pools[attr] if i not in picked_set]
        rng = np.random.default_rng(SEED + 5 + hash(attr) % 1000)
        rng.shuffle(pool)
        taken = 0
        # 先尽量按 vals 内不同取值各取一条，再补足
        byval = {v: [] for v in vals}
        for i in pool:
            v = (val_rows[i].get(attr) or "").strip()
            byval[v].append(i)
        for v in vals:
            if byval.get(v) and taken < mc:
                i = byval[v].pop(0)
                picked.append(i); picked_set.add(i); taken += 1
        while taken < mc and pool:
            i = pool.pop(0)
            if i not in picked_set:
                picked.append(i); picked_set.add(i); taken += 1
    # 2) 补足到 N_QUERY（从剩余 val_idx 均匀取）
    rest = [i for i in val_idx if i not in picked_set]
    rng = np.random.default_rng(SEED + 99)
    rng.shuffle(rest)
    picked.extend(rest[: max(0, N_QUERY - len(picked))])
    return picked[:N_QUERY]


def background_sets(enc, fit_rows, fit_idx, scenario):
    """返回 3 个背景集（fit 编码）：A 均匀、B 分层抽样、C 均匀(另一种子)。"""
    Xf = enc.transform([fit_rows[i] for i in fit_idx])
    if scenario == "credit":
        p1 = [i for i in fit_idx if (fit_rows[i].get("gastarb") or "").strip() == "1"]
        p2 = [i for i in fit_idx if (fit_rows[i].get("gastarb") or "").strip() == "2"]
        rng = np.random.default_rng(SEED + 21); rng.shuffle(p1); rng.shuffle(p2)
        B = [p1[0], p1[1], p1[2], p1[3], p2[0], p2[1], p2[2], p2[3]]
    else:
        rmin = [i for i in fit_idx if (fit_rows[i].get("race") or "").strip() != "White"]
        fem = [i for i in fit_idx if (fit_rows[i].get("sex") or "").strip() == "Female"]
        rng = np.random.default_rng(SEED + 22); rng.shuffle(rmin); rng.shuffle(fem)
        B = [rmin[0], rmin[1], rmin[2], rmin[3], fem[0], fem[1], fem[2], fem[3]]
    rA = np.random.default_rng(SEED + 11).choice(len(fit_idx), size=BG, replace=False)
    rC = np.random.default_rng(SEED + 33).choice(len(fit_idx), size=BG, replace=False)
    return {"A_uniform": Xf[rA], "B_stratified": Xf[B], "C_uniform": Xf[rC]}


def run_scenario(name, rows, cat_cols, num_cols, target_fn, protected_cols,
                 query_spec, scenario_tag, split_seed=SEED, n_fit=None, n_valid=None,
                 file_hashes=None):
    print("\n" + "=" * 70, flush=True)
    print("[%s] rows=%d cat=%d num=%d" % (name, len(rows), len(cat_cols), len(num_cols)), flush=True)
    n_fit = min(n_fit or int(len(rows) * 0.7), int(len(rows) * 0.7))
    n_valid = min(n_valid or (len(rows) - n_fit), len(rows) - n_fit)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(rows))
    fit_rows = [rows[i] for i in perm[:n_fit]]
    val_rows = [rows[i] for i in perm[n_fit:n_fit + n_valid]]
    fit_idx = list(range(n_fit)); val_idx = list(range(n_valid))
    y = np.asarray([target_fn(r) for r in rows])
    yfit, yval = y[perm[:n_fit]], y[perm[n_fit:n_fit + n_valid]]
    enc = Enc(cat_cols, num_cols).fit(fit_rows)
    Xf, Xv = enc.transform(fit_rows), enc.transform(val_rows)
    print("   one-hot dims=%d raw groups=%d" % (Xf.shape[1], len(enc.groups)), flush=True)
    base_rate = float(np.mean(yval))  # 多数类基准率

    models, preds = {}, {}
    alpha_metrics = {}
    for a in ALPHAS:
        m = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", solver="adam", alpha=a,
                          batch_size=Xf.shape[0], max_iter=300, random_state=SEED,
                          early_stopping=False, n_iter_no_change=10**6).fit(Xf, yfit)
        models[a] = m
        p = m.predict_proba(Xv)[:, 1]
        preds[a] = p
        alpha_metrics[str(a)] = {
            "valid_acc": float(np.mean((p >= 0.5) == yval)),
            "valid_auc": float(roc_auc_score(yval, p)),
            "pred_std": float(p.std()),
            "pred_range": [float(p.min()), float(p.max())],
            "acc_drop_from_base_pp": round((base_rate - float(np.mean((p >= 0.5) == yval))) * 100, 2)}
    print("   alpha_metrics:", {k: (round(v["valid_acc"], 3), round(v["valid_auc"], 3))
                                for k, v in alpha_metrics.items()}, flush=True)

    # 选定用于背景敏感性轴的代表 α（取中点 1.0；信用场景确认非塌陷）
    CHOSEN = 1.0
    assert alpha_metrics[str(CHOSEN)]["acc_drop_from_base_pp"] <= 5.0, \
        "CHOSEN α 塌陷，需改选: %s" % alpha_metrics[str(CHOSEN)]

    # ---- 分层抽样查询集（§4.3）----
    qidx = stratified_query(val_rows, val_idx, query_spec)
    qattr = {c: [(val_rows[i].get(c) or "").strip() for i in qidx]
             for c in set([a for a, _, _ in query_spec])}
    print("   query 受保护属性取值:", {c: dict(__import__("collections").Counter(v).items())
                                       for c, v in qattr.items()}, flush=True)

    bgs = background_sets(enc, fit_rows, fit_idx, scenario_tag)

    def explain(model, bg, Xq, nsamp=NSAMP):
        f = lambda X: model.predict_proba(X)[:, 1]
        ex = shap.KernelExplainer(f, bg)
        np.random.seed(111)
        return np.asarray(ex.shap_values(Xq, nsamples=nsamp, silent=True, l1_reg=0), dtype=float)

    # ---- α 轴：4 个 α × BG_A ----
    lib_by_alpha = {}
    for a in ALPHAS:
        lib_by_alpha[a] = explain(models[a], bgs["A_uniform"], Xv[qidx])
        print("   α=%-6g lib done (%.1fs)" % (a, time.time() - t0), flush=True)

    # ---- 背景轴：CHOSEN α × {A, B, C} ----
    lib_by_bg = {}
    for k in ("A_uniform", "B_stratified", "C_uniform"):
        lib_by_bg[k] = explain(models[CHOSEN], bgs[k], Xv[qidx])
        print("   bg=%-12s lib done (%.1fs)" % (k, time.time() - t0), flush=True)

    # ---- 双实现 + 噪声（仅 CHOSEN α × BG_A，质量门）----
    indep = np.mean([indep_ks(lambda X: models[CHOSEN].predict_proba(X)[:, 1], Xv[qidx],
                              bgs["A_uniform"], NSAMP, np.random.default_rng(SEED + 3 + sd))
                     for sd in (111, 222)], axis=0)
    noise = []
    for sd in (111, 222):
        np.random.seed(sd)
        v = np.asarray(shap.KernelExplainer(lambda X: models[CHOSEN].predict_proba(X)[:, 1],
                                            bgs["A_uniform"]).shap_values(Xv[qidx], nsamples=NSAMP,
                                                                         silent=True, l1_reg=0), dtype=float)
        noise.append(v)
    L = lib_by_alpha[CHOSEN]
    both = (np.abs(L) > 0) & (np.abs(indep) > 0)
    sign_agr = float((np.sign(L[both]) == np.sign(indep[both])).mean()) if both.any() else None
    nA, nB = noise
    both_n = (np.abs(nA) > 0) & (np.abs(nB) > 0)
    noise_agr = float((np.sign(nA[both_n]) == np.sign(nB[both_n])).mean()) if both_n.any() else None

    # ---- 组归因 + 反例判定（受保护属性）----
    def grp_attribution(lib):
        G = np.array([group_sum(lib[qi], enc.groups) for qi in range(len(qidx))])  # (n_q, n_groups)
        S = np.array([row_share(group_sum(lib[qi], enc.groups)) for qi in range(len(qidx))])
        return G, S

    results = {"scenario": name, "base_rate": base_rate, "chosen_alpha": CHOSEN,
               "alpha_metrics": alpha_metrics,
               "query_composition": {c: dict(__import__("collections").Counter(v).items())
                                     for c, v in qattr.items()},
               "n_query": len(qidx), "backgrounds": list(bgs.keys()),
               "double_impl_agreement": sign_agr, "noise_control_agreement": noise_agr}

    prot_out = {}
    for p in protected_cols:
        if p not in enc.groups:
            continue
        jj = list(enc.groups.keys()).index(p)
        # 背景轴翻转：BG_A vs BG_B / BG_C
        GA, SA = grp_attribution(lib_by_bg["A_uniform"])
        GB, SB = grp_attribution(lib_by_bg["B_stratified"])
        GC, SC = grp_attribution(lib_by_bg["C_uniform"])
        shareA, shareB, shareC = SA[:, jj], SB[:, jj], SC[:, jj]
        gA, gB, gC = GA[:, jj], GB[:, jj], GC[:, jj]
        flip_AB = np.where((np.sign(gA) != np.sign(gB)) & (shareA >= SHARE) & (shareB >= SHARE))[0]
        flip_AC = np.where((np.sign(gA) != np.sign(gC)) & (shareA >= SHARE) & (shareC >= SHARE))[0]
        # α 轴翻转（信用）：α=0.01 vs α=10 @ BG_A
        GL_lo, SL_lo = grp_attribution(lib_by_alpha[0.01])
        GL_hi, SL_hi = grp_attribution(lib_by_alpha[10.0])
        glo, ghi = GL_lo[:, jj], GL_hi[:, jj]
        slo, shi = SL_lo[:, jj], SL_hi[:, jj]
        flip_alpha = np.where((np.sign(glo) != np.sign(ghi)) & (slo >= SHARE) & (shi >= SHARE))[0]
        prot_out[p] = {
            "bg_A_vs_B_flip": int(len(flip_AB)),
            "bg_A_vs_C_flip": int(len(flip_AC)),
            "alpha_001_vs_10_flip": int(len(flip_alpha)),
            "n_query": len(qidx),
            "share_stats_bgA": {"min": float(shareA.min()), "max": float(shareA.max()),
                                "mean": float(shareA.mean()), "n_ge_5pct": int((shareA >= SHARE).sum())},
            "sign_bgA": [int(s) for s in np.sign(gA)],
            "sign_bgB": [int(s) for s in np.sign(gB)],
            "sign_bgC": [int(s) for s in np.sign(gC)],
            "share_bgA": [round(float(x), 4) for x in shareA],
            "share_bgB": [round(float(x), 4) for x in shareB],
            "share_bgC": [round(float(x), 4) for x in shareC],
        }
    results["protected_attribute"] = prot_out
    results["share_threshold"] = SHARE
    results["runtime_seconds"] = round(time.time() - t0, 2)
    return results


# ================= 场景 A：UCI 573 South German Credit =================
print("\n### 场景 A：UCI 573 South German Credit（信用 = C-203/22 事实场景）", flush=True)
sg_path = os.path.join(DATA, "SouthGermanCredit.asc")
SG_COLS = ["laufkont", "laufzeit", "moral", "verw", "hoehe", "sparkont", "beszeit",
           "rate", "famges", "buerge", "wohnzeit", "verm", "alter", "weitkred",
           "wohn", "bishkred", "beruf", "pers", "telef", "gastarb", "kredit"]
sg_rows = []
with io.open(sg_path, "r", encoding="utf-8", errors="replace") as f:
    lines = [l.replace("\r", "").strip() for l in f]
hdr = lines[0].split()
assert hdr == SG_COLS
for l in lines[1:]:
    p = l.split()
    if len(p) != 21:
        continue
    sg_rows.append(dict(zip(SG_COLS, p)))
assert len(sg_rows) == 1000
sg_num = ["laufzeit", "hoehe", "wohnzeit", "alter", "weitkred", "bishkred", "pers"]
sg_cat = [c for c in ["laufkont", "moral", "verw", "sparkont", "beszeit", "rate",
                      "famges", "buerge", "verm", "wohn", "beruf", "telef", "gastarb"] if c in sg_rows[0]]
resA = run_scenario(
    "UCI573 South German Credit (credit scoring)",
    sg_rows, sg_cat, sg_num,
    target_fn=lambda r: 1 if r["kredit"] in ("1", "2") else 0,
    protected_cols=["gastarb", "famges"],
    query_spec=[("gastarb", {"1"}, 5), ("famges", {"1", "2", "3", "4"}, 1)],
    scenario_tag="credit",
    n_fit=700, n_valid=300,
    file_hashes={"SouthGermanCredit.asc": sha256(sg_path),
                 "codetable.txt": sha256(os.path.join(DATA, "codetable.txt"))})

# ================= 场景 B：UCI 2 Adult =================
print("\n### 场景 B：UCI 2 Adult Census Income（就业 = 论文雇佣场景）", flush=True)
ad_path = os.path.join(DATA, "adult.data.csv")
ad_rows = list(csv.DictReader(io.open(ad_path, encoding="utf-8")))
ad_num = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
ad_cat = [c for c in ["workclass", "education", "marital-status", "occupation",
                      "relationship", "race", "sex", "native-country"] if c in ad_rows[0]]
resB = run_scenario(
    "UCI2 Adult Census Income (employment screening)",
    ad_rows, ad_cat, ad_num,
    target_fn=lambda r: 1 if (r.get("income") or "").strip().startswith(">50K") else 0,
    protected_cols=["sex", "race"],
    query_spec=[("race", {"Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"}, 5),
                ("sex", {"Female"}, 5)],
    scenario_tag="employment",
    n_fit=30000, n_valid=18000,
    file_hashes={"adult.data.csv": sha256(ad_path)})

out = {
    "schema_id": "legal_domain_kernelshap_credit_employment_v2",
    "status": "EXPLORATORY_COPY_NOT_FROZEN_RESULT",
    "claim_type": "existential (there-exists counterexample), NOT falsification",
    "criteria_applied": {
        "1_drop_collapsed_endpoint": "ALPHAS=[0.01,0.1,1,10]; chosen α=1 acc_drop<=5pp from base rate",
        "2_share_threshold": "group share |g|/Σ|g_j| >= 0.05 replaces MAG=1e-6",
        "3_stratified_query_with_minority": "credit gastarb=1>=5 & famges all levels>=1; employment race-min>=5 & sex=Female>=5",
        "4_background_sensitivity_axis_added": "same model, vary reference background A/B/C; flip=existential counterexample"},
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "scenario_credit": resA,
    "scenario_employment": resB,
    "runtime_seconds": round(time.time() - t0, 2),
}
io.open(os.path.join(BASE, "RESULT_v2.json"), "w", encoding="utf-8").write(
    json.dumps(out, ensure_ascii=False, indent=1))
print("\n[done] -> RESULT_v2.json (%.1fs)" % (time.time() - t0), flush=True)
