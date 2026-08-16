#!/usr/bin/env python3
"""
make_tables.py — rebuild every table in the paper from the released result
files. Reads only results/*.csv; runs no model and needs no GPU.

    python make_tables.py            print all tables
    python make_tables.py grid       one table by name
"""
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parent / 'results'
pd.set_option('display.width', 200)


def grid():
    """Silhouette over the hyperparameter grid, and the effect of each factor."""
    p = pd.read_csv(RES / 'faithful_phys.csv')
    a = pd.read_csv(RES / 'faithful_all.csv')
    print("seven observables:")
    print(p.pivot_table(index='n_heads', columns='latent_dim',
                        values='silhouette').round(3).to_string())
    print(f"  best {p.silhouette.max():.4f}   mean {p.silhouette.mean():.4f}\n")
    print("with the observation time and archived label appended:")
    print(a.pivot_table(index='n_heads', columns='latent_dim',
                        values='silhouette').round(3).to_string())
    print(f"  best {a.silhouette.max():.4f}   mean {a.silhouette.mean():.4f}\n")

    m = p.merge(a, on=['n_heads', 'latent_dim'], suffixes=('_p', '_a'))
    d = m.silhouette_p - m.silhouette_a
    print(f"paired difference (seven minus nine): {d.mean():+.4f}, "
          f"seven wins {int((d > 0).sum())}/{len(d)}")
    print(f"  Wilcoxon p = {stats.wilcoxon(m.silhouette_p, m.silhouette_a).pvalue:.4g}"
          f"   paired t p = {stats.ttest_rel(m.silhouette_p, m.silhouette_a).pvalue:.4g}\n")

    piv = p.pivot_table(index='n_heads', columns='latent_dim', values='silhouette')
    lat = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    hd = stats.friedmanchisquare(*[piv.loc[r].values for r in piv.index])
    print(f"Friedman, latent dimension: chi2 = {lat.statistic:.2f}, p = {lat.pvalue:.4g}")
    print(f"Friedman, attention heads : chi2 = {hd.statistic:.2f}, p = {hd.pvalue:.4g}")


def ksweep():
    """Cluster-count sweep, ten seeds per k."""
    k = pd.read_csv(RES / 'faithful_ksweep10.csv')
    print(k.groupby('k').silhouette.agg(['mean', 'std', 'count']).round(4).to_string())
    print(f"\nKruskal-Wallis across k: p = "
          f"{stats.kruskal(*[v.values for _, v in k.groupby('k').silhouette]).pvalue:.4g}")
    for kk in (2, 4, 5):
        x = k[k.k == 3].silhouette.values
        y = k[k.k == kk].silhouette.values
        print(f"  k=3 vs k={kk}: Welch p = "
              f"{stats.ttest_ind(x, y, equal_var=False).pvalue:.4g}")


def baselines():
    """Dimensionality-reduction baselines, silhouette in their own embedding."""
    b = pd.read_csv(RES / 'faithful_baselines.csv')
    print(b.pivot_table(index='reduction', columns='clustering',
                        values='silhouette').round(4).to_string())
    p = pd.read_csv(RES / 'faithful_phys.csv')
    print(f"\nbest baseline {b.silhouette.max():.4f}   "
          f"Solar-CDC best {p.silhouette.max():.4f}")
    x, y = p.silhouette.values, b.silhouette.values
    u = stats.mannwhitneyu(x, y)
    print(f"Solar-CDC {x.mean():.4f}+-{x.std(ddof=1):.4f} (n={len(x)})   "
          f"baselines {y.mean():.4f}+-{y.std(ddof=1):.4f} (n={len(y)})")
    print(f"Mann-Whitney p = {stats.mannwhitneyu(x, y, alternative='greater').pvalue:.3g}"
          f"   Cliff's delta = {2 * u.statistic / (len(x) * len(y)) - 1:.3f}")


def external():
    """Agreement with the published O7+/O6+ taxonomy, and the control."""
    d = pd.read_csv(RES / 'external_check.csv')
    print(d.to_string(index=False))
    for tag, sub in [('Solar-CDC, seven', d[d.method.str.contains('16 heads')]),
                     ('Solar-CDC, six (control)', d[d.method.str.contains('without')])]:
        print(f"\n{tag}: NMI {sub.nmi.mean():.3f}+-{sub.nmi.std():.3f}   "
              f"ARI {sub.ari.mean():.3f}+-{sub.ari.std():.3f}   "
              f"acc {sub.acc.mean():.3f}+-{sub.acc.std():.3f}")


def clusters():
    """Per-cluster plasma properties of the two reported runs."""
    for tag in ('boundary', 'ejecta'):
        print(f"[{tag}]")
        print(pd.read_csv(RES / f'final_{tag}_stats.csv').round(3).to_string(index=False))
        print()


def scan():
    """Cluster composition across configurations and seeds."""
    d = pd.read_csv(RES / 'top_config_scan.csv')
    print(d[['n_heads', 'latent_dim', 'seed', 'silhouette',
             'o7_1', 'o7_2', 'o7_3', 'n1', 'n2', 'n3',
             'boundary_cluster']].to_string(index=False))
    print(f"\nruns resolving a cluster in [0.145, 0.20]: "
          f"{int(d.boundary_cluster.sum())} of {len(d)}")


TABLES = dict(grid=grid, ksweep=ksweep, baselines=baselines,
              external=external, clusters=clusters, scan=scan)

if __name__ == '__main__':
    want = sys.argv[1:] or list(TABLES)
    for name in want:
        if name not in TABLES:
            print(f"unknown table {name!r}; choose from {', '.join(TABLES)}")
            continue
        print("=" * 72)
        print(name.upper(), "--", TABLES[name].__doc__.strip())
        print("=" * 72)
        TABLES[name]()
        print()
