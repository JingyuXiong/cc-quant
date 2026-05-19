#!/usr/bin/env python3
"""收益聚类：用收益率相关性重新划分行业——识别跨行业公司"""
import time, json, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
from collections import Counter
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
# Use new Qlib data (2023-2026) for recent clustering
QLIB_DIR = PROJECT_ROOT / "data" / "qlib_data_cn_1d_latest"
if not QLIB_DIR.exists() or not (QLIB_DIR / "features").exists():
    QLIB_DIR = Path.home() / ".qlib" / "qlib_data" / "cn_data"  # fallback
FUND_DIR = PROJECT_ROOT / "data" / "fundamentals"
OUT_DIR = PROJECT_ROOT / "data" / "cluster"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("[0] Loading returns (2025-2026)...", flush=True)
t0 = time.time()

cal = pd.read_csv(QLIB_DIR / "calendars" / "day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")

sd = int((dates < pd.Timestamp("2024-01-01")).sum())
ed = len(cal)

feat_dirs = sorted(d for d in (QLIB_DIR / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks = [d.name for d in stocks_dirs]
n = len(stocks)
n_days = ed - sd

arr = np.full((n_days, n), np.nan, dtype=np.float32)
for i, d in enumerate(stocks_dirs):
    raw = np.fromfile(d / "close.day.bin", dtype=np.float32)
    ss = len(cal) - len(raw)
    ds = max(0, sd - ss); de = min(len(raw), ed - ss)
    a_s = max(0, ss - sd); a_e = a_s + (de - ds)
    if a_e > a_s: arr[a_s:a_e, i] = raw[ds:de]

close = pd.DataFrame(arr, index=dates[sd:ed], columns=stocks).replace(0, np.nan)
ret = close.pct_change().dropna(how="all")
print(f"[1] {ret.shape[1]} stocks, {ret.shape[0]} days ({time.time()-t0:.0f}s)")

# Correlation → distance → clustering
print("[2] Correlation matrix...", flush=True)
t0 = time.time()
corr = ret.corr().values
corr = np.nan_to_num(corr, nan=0)
dist = 1 - corr
dist = (dist + dist.T) / 2  # ensure symmetry
np.fill_diagonal(dist, 0)
print(f"    {time.time()-t0:.0f}s")

print("[3] Hierarchical clustering (Ward)...", flush=True)
Z = linkage(squareform(dist), method="ward")
N_CLUSTERS = 25
labels = fcluster(Z, N_CLUSTERS, criterion="maxclust")
stock_labels = dict(zip(stocks, labels))
print(f"    {N_CLUSTERS} clusters")

# Compare with CSRC
print("[4] Comparing with traditional industry...", flush=True)
ind = pd.read_parquet(FUND_DIR / "industry.parquet")
# Normalize codes: baostock sh.600000 → Qlib sh600000 / vice versa
ind["code_norm"] = ind["code"].str.replace(".", "", regex=False)
ind_map = dict(zip(ind["code_norm"], ind["industry"]))

cluster_stats = []
for cid in sorted(set(labels)):
    members = [s for s, l in stock_labels.items() if l == cid]
    trad = [ind_map.get(s, "?") for s in members]
    trad_letters = [t[0] if t and t != "?" else "?" for t in trad]
    cnt = Counter(trad_letters)
    top = cnt.most_common(3)
    cluster_stats.append({
        "cluster_id": int(cid), "size": int(len(members)),
        "top_industries": [(k, v) for k, v in top],
        "concentration": top[0][1] / len(members) if top else 0,
        "is_mixed": len(top) > 1 and top[0][1] / len(members) < 0.7,
        "sample_stocks": members[:10],
    })

cluster_stats.sort(key=lambda x: x["concentration"])
print("\n" + "=" * 70)
print("收益聚类结果")
print("=" * 70)

mixed_count = 0
for cs in cluster_stats:
    ist = ", ".join([f"{k}({v})" for k, v in cs["top_industries"][:3]])
    tag = "⚠️ 跨行业" if cs["is_mixed"] else ""
    print(f"\nCluster {cs['cluster_id']:2d} ({cs['size']:3d}只) [{cs['concentration']:.0%}] {tag}")
    print(f"  行业: {ist}")
    if cs["is_mixed"]:
        mixed_count += 1
        names = [ind[ind["code_norm"]==s]["code_name"].values[0] if s in ind["code_norm"].values else s
                 for s in cs["sample_stocks"][:5]]
        print(f"  样本: {', '.join(names)}")

print(f"\n{'='*70}")
print(f"跨行业集群: {mixed_count}/{N_CLUSTERS}")
if mixed_count == 0:
    print("传统行业分类已足够 —— 或数据样本不够多，可用更多日线再试")

# Save
output = {
    "timestamp": datetime.now().isoformat(),
    "n_stocks": len(stocks), "n_clusters": N_CLUSTERS,
    "method": "ward_hierarchical",
    "date_range": f"{ret.index[0].strftime('%Y-%m-%d')} ~ {ret.index[-1].strftime('%Y-%m-%d')}",
    "mixed_clusters": mixed_count,
    "clusters": cluster_stats,
    "stock_to_cluster": {str(s): int(l) for s, l in stock_labels.items()},
}
with open(OUT_DIR / f"clusters_{datetime.now().strftime('%Y%m%d')}.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

df_map = pd.DataFrame([
    {"code": s, "cluster": int(l), "traditional": ind_map.get(s, "?"),
     "name": ind[ind["code_norm"]==s]["code_name"].values[0] if s in ind["code_norm"].values else ""}
    for s, l in stock_labels.items()
])
df_map.to_csv(OUT_DIR / "cluster_mapping.csv", index=False)
print(f"\nSaved: cluster_mapping.csv + clusters_*.json")
