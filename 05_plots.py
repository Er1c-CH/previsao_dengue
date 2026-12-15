import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

OUT_DIR = "/home/claude/dengue_forecast"
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

long_df = pd.read_parquet(f"{OUT_DIR}/erros_long_format.parquet")
state_by_origin = pd.read_csv(f"{OUT_DIR}/metricas_estado_por_janela.csv")
state_summary = pd.read_csv(f"{OUT_DIR}/metricas_estado_resumo.csv")
agg_level = pd.read_csv(f"{OUT_DIR}/metricas_por_nivel.csv")

TIPO_COLOR = {"Hierárquico": "#2166ac", "Global": "#e08214", "Baseline": "#7a7a7a"}

# Lista curada de modelos para os gráficos principais (evita poluição visual com 30+ variantes)
CURATED = [
    "SNaive (bruto)",              # baseline
    "Naive (bruto)",               # baseline
    "ARIMA-Hier (BottomUp)",
    "ETS-Hier (BottomUp)",
    "ETS-Hier (MinTrace-Shrink)",
    "ARIMA-Hier (MinTrace-Shrink)",
    "LightGBM-Global",
    "NHITS-Global",
    "SARIMA-Global",
    "ETS-Global",
    "Prophet-Global",
]

# ============================================================
# FIGURA 1: Boxplot RMSSE (Estado) entre as 5 janelas - modelos curados
# ============================================================
fig1, ax1 = plt.subplots(figsize=(12, 7))
data, colors, labels = [], [], []
order = (
    state_by_origin[state_by_origin["modelo"].isin(CURATED)]
    .groupby("modelo")["RMSSE"].mean().sort_values().index.tolist()
)
for modelo in order:
    sub = state_by_origin[state_by_origin["modelo"] == modelo]
    data.append(sub["RMSSE"].values)
    tipo = sub["tipo"].iloc[0]
    colors.append(TIPO_COLOR[tipo])
    labels.append(modelo)

bp = ax1.boxplot(data, vert=False, patch_artist=True, labels=labels, widths=0.6,
                  medianprops=dict(color="black"))
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.75)

ax1.axvline(1.0, color="red", ls="--", lw=1, alpha=0.7)
ax1.text(1.0, len(labels) + 0.4, "RMSSE=1 (equivalente ao SeasonalNaive)",
          color="red", fontsize=8, ha="center")
ax1.set_xlabel("RMSSE (por janela de teste)")
ax1.set_title("Distribuição do RMSSE no Estado (PE) — 5 janelas de teste (2021–2025)", fontweight="bold", loc="left")
legend_elems = [Patch(facecolor=c, label=t, alpha=0.75) for t, c in TIPO_COLOR.items()]
ax1.legend(handles=legend_elems, loc="lower right", frameon=False)
ax1.spines[["top", "right"]].set_visible(False)
fig1.tight_layout()
fig1.savefig(f"{OUT_DIR}/fig1_boxplot_rmsse_estado.png", bbox_inches="tight")
plt.close(fig1)
print("Salvo fig1_boxplot_rmsse_estado.png")

# ============================================================
# FIGURA 2: RMSSE por nível hierárquico (Estado / Mesorregião / Município) - barras agrupadas
# ============================================================
fig2, axes = plt.subplots(1, 3, figsize=(17, 6.5), sharey=False)
niveis = ["Estado", "Mesorregião", "Município"]
for ax, nivel in zip(axes, niveis):
    sub = agg_level[(agg_level["nivel"] == nivel) & (agg_level["modelo"].isin(CURATED))].sort_values("RMSSE")
    colors = [TIPO_COLOR[t] for t in sub["tipo"]]
    ax.barh(sub["modelo"], sub["RMSSE"], color=colors)
    ax.axvline(1.0, color="red", ls="--", lw=1, alpha=0.7)
    ax.set_title(nivel, fontweight="bold")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(sub["RMSSE"]):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=7.5)

legend_elems = [Patch(facecolor=c, label=t) for t, c in TIPO_COLOR.items()]
fig2.legend(handles=legend_elems, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig2.suptitle("RMSSE por nível da hierarquia (médias entre séries e janelas de teste)", fontweight="bold", y=1.12)
fig2.tight_layout()
fig2.savefig(f"{OUT_DIR}/fig2_rmsse_por_nivel.png", bbox_inches="tight")
plt.close(fig2)
print("Salvo fig2_rmsse_por_nivel.png")

# ============================================================
# FIGURA 3: Série real vs melhores modelos na última janela (teste 2025) - contexto temporal
# ============================================================
last_origin = "origin_2025"
sub_test = long_df[(long_df["origin"] == last_origin) & (long_df["nivel"] == "Estado")]
Y_rec = pd.read_parquet(f"{OUT_DIR}/Y_rec_all_origins.parquet")
Y_glob = pd.read_parquet(f"{OUT_DIR}/Y_hat_global_all_origins.parquet")
Y_test = pd.read_parquet(f"{OUT_DIR}/Y_test_all_origins.parquet")

state_rec = Y_rec[(Y_rec["unique_id"] == "Pernambuco") & (Y_rec["origin"] == last_origin)].sort_values("ds")
state_glob = Y_glob[(Y_glob["unique_id"] == "Pernambuco") & (Y_glob["origin"] == last_origin)].sort_values("ds")
state_real = Y_test[(Y_test["unique_id"] == "Pernambuco") & (Y_test["origin"] == last_origin)].sort_values("ds")

plot_series = {
    "Real": state_real.set_index("ds")["y"],
    "SNaive (baseline)": state_glob.set_index("ds")["SNaive_Global"],
    "ETS-Hier (BottomUp)": state_rec.set_index("ds")["AutoETS/BottomUp"],
    "ARIMA-Hier (BottomUp)": state_rec.set_index("ds")["AutoARIMA/BottomUp"],
    "LightGBM-Global": state_glob.set_index("ds")["LightGBM_Global"],
    "NHITS-Global": state_glob.set_index("ds")["NHITS_Global"],
}

fig3, ax3 = plt.subplots(figsize=(12, 6.5))
styles = {
    "Real": dict(color="black", lw=3, marker="o", ms=6, zorder=10),
    "SNaive (baseline)": dict(color="#7a7a7a", lw=1.6, marker="x", ms=5, ls="--"),
    "ETS-Hier (BottomUp)": dict(color="#2166ac", lw=2.2, marker="s", ms=5),
    "ARIMA-Hier (BottomUp)": dict(color="#67a9cf", lw=1.8, marker="s", ms=4),
    "LightGBM-Global": dict(color="#e08214", lw=2, marker="^", ms=5),
    "NHITS-Global": dict(color="#b35806", lw=1.8, marker="^", ms=4),
}
for name, series in plot_series.items():
    ax3.plot(series.index, series.values, label=name, **styles[name])

ax3.set_title("Real vs. modelos selecionados — Estado de PE, janela de teste 2025", fontweight="bold", loc="left")
ax3.set_ylabel("Casos de dengue")
ax3.set_xticks(state_real["ds"])
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b/%y"))
plt.setp(ax3.get_xticklabels(), rotation=0, fontsize=8)
ax3.legend(loc="upper left", frameon=False, fontsize=9)
ax3.spines[["top", "right"]].set_visible(False)
fig3.tight_layout()
fig3.savefig(f"{OUT_DIR}/fig3_serie_temporal_2025.png", bbox_inches="tight")
plt.close(fig3)
print("Salvo fig3_serie_temporal_2025.png")

# ============================================================
# FIGURA 4: Tabela-resumo visual (heatmap) MASE médio por modelo x janela - Estado
# ============================================================
pivot_mase = state_by_origin[state_by_origin["modelo"].isin(CURATED)].pivot(
    index="modelo", columns="origin", values="MASE"
)
pivot_mase = pivot_mase.reindex(order)
origin_order = ["origin_2021", "origin_2022", "origin_2023", "origin_2024", "origin_2025"]
pivot_mase = pivot_mase[origin_order]

fig4, ax4 = plt.subplots(figsize=(9, 7))
im = ax4.imshow(pivot_mase.values, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1.5)
ax4.set_xticks(range(len(origin_order)))
ax4.set_xticklabels([o.replace("origin_", "") for o in origin_order])
ax4.set_yticks(range(len(pivot_mase.index)))
ax4.set_yticklabels(pivot_mase.index)
for i in range(pivot_mase.shape[0]):
    for j in range(pivot_mase.shape[1]):
        val = pivot_mase.values[i, j]
        if not np.isnan(val):
            ax4.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if val > 0.9 else "black")
ax4.set_title("MASE por modelo e janela de teste — Estado de PE\n(verde = melhor; vermelho = pior; <1 supera o SeasonalNaive)",
               fontweight="bold", loc="left")
fig4.colorbar(im, ax=ax4, label="MASE", shrink=0.8)
fig4.tight_layout()
fig4.savefig(f"{OUT_DIR}/fig4_heatmap_mase_janelas.png", bbox_inches="tight")
plt.close(fig4)
print("Salvo fig4_heatmap_mase_janelas.png")

print("\nMelhor modelo médio (Estado, RMSSE):", state_summary.iloc[0]["modelo"], round(state_summary.iloc[0]["RMSSE_mean"], 3))
