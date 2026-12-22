"""Publication-style static figures from study outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

from src.evaluation import METHODS, exposure_counts, gini, lorenz

INK = "#182c3b"
MUTED = "#486170"
ACCENT = "#087d78"
COLORS = ["#718696", "#bb542f", "#245b87", ACCENT]
SHORT = ("Random", "Most\nPopular", "Item CF", "Popularity\nRerank")
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#b9cbd1", "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": "#e4ecee", "axes.grid": True,
    "axes.axisbelow": True, "grid.linewidth": .7, "figure.facecolor": "white",
}


def save(fig, folder, filename, title, caption, *, left=.08, top=.82):
    fig.suptitle(title, x=.075, y=.965, ha="left", fontsize=19, fontweight="bold")
    fig.text(.075, .038, caption, ha="left", color=MUTED, fontsize=9)
    fig.subplots_adjust(left=left, right=.96, top=top, bottom=.19, wspace=.38, hspace=.60)
    target = Path(folder) / filename
    fig.savefig(target, dpi=165, facecolor="white")
    plt.close(fig)
    return target


def percentage(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(PercentFormatter(1, decimals=0))


def distribution_figures(folder, users, movies, genres):
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.0))
        for ax, values, title, label in [
            (axs[0], users, "Ratings per user", "Number of ratings (log scale)"),
            (axs[1], movies.ratings[movies.ratings.gt(0)], "Ratings per rated movie", "Number of ratings (log scale)"),
        ]:
            ax.hist(values, bins=np.geomspace(values.min(), values.max() + 1, 23),
                    color=ACCENT, edgecolor="white", linewidth=.6)
            ax.set(xscale="log", title=title, xlabel=label, ylabel="Count")
        axs[2].hist(movies.mean_rating.dropna(), bins=np.linspace(.5, 5, 19),
                    color=COLORS[2], edgecolor="white", linewidth=.7)
        axs[2].set(title="Mean rating per rated movie", xlabel="Mean rating (stars)", ylabel="Movies")
        first = save(fig, folder, "01_rating_distributions.png", "MovieLens rating distributions",
                     "Full snapshot. The two movie histograms omit 18 catalog titles with zero ratings.")

        fig, ax = plt.subplots(figsize=(8.2, 5))
        for vals, name, color in [
            (movies.ratings, "All catalog titles", ACCENT),
            (movies.ratings[movies.ratings.gt(0)], "Rated titles only", COLORS[2]),
        ]:
            x, y = lorenz(vals)
            ax.plot(x, y, label=f"{name}  |  Gini {gini(vals):.4f}", color=color,
                    linewidth=2.3, linestyle="--" if name == "Rated titles only" else "-")
        ax.plot([0, 1], [0, 1], "--", color=COLORS[0], linewidth=1, label="Equal rating counts")
        ax.set(xlabel="Cumulative share of movies", ylabel="Cumulative share of rating records",
               xlim=(0, 1), ylim=(0, 1))
        percentage(ax, "x")
        percentage(ax)
        ax.legend(loc="upper left", frameon=False)
        second = save(fig, folder, "02_historical_lorenz.png", "Concentration of historical ratings",
                      "Movies are ordered from the fewest to the most ratings. The two observed curves nearly overlap.",
                      left=.135)

        fig, ax = plt.subplots(figsize=(9, 6.9))
        bars = ax.barh(genres.index[::-1], genres.values[::-1], color=COLORS[2])
        for label, bar in zip(genres.index[::-1], bars):
            if label in {"IMAX", "(no genres listed)"}:
                bar.set_color(COLORS[0])
        ax.set(xlabel="Movies with label", xlim=(0, 4900))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        for bar, count in zip(bars, genres.values[::-1]):
            ax.text(count + 55, bar.get_y() + bar.get_height() / 2, f"{count:,}", va="center", fontsize=8)
        fig.suptitle("Genre and format labels in the catalog", x=.21, y=.965, ha="left",
                     fontsize=19, fontweight="bold")
        fig.text(.21, .065, "Multiple labels can apply to one title. IMAX is a format label.",
                 color=MUTED, fontsize=9)
        fig.subplots_adjust(left=.21, right=.95, top=.88, bottom=.15)
        third = Path(folder) / "03_catalog_genres.png"
        fig.savefig(third, dpi=165)
        plt.close(fig)
    return first, second, third


def result_figures(folder, main_metrics, model, rankings, sweep, groups):
    data = main_metrics[main_metrics.k.eq(10)].set_index("method").loc[list(METHODS)]
    n = int(data.users.iloc[0])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
        for ax, (key, label) in zip(axes, [("precision", "Precision@10"), ("recall", "Recall@10"),
                                          ("ndcg", "NDCG@10")]):
            bars = ax.bar(SHORT, data[key], color=COLORS, width=.64)
            ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8, color=INK)
            ax.set(title=label, ylim=(0, data[key].max() * 1.22))
        accuracy = save(fig, folder, "04_test_accuracy.png", "Offline retrieval accuracy",
                        f"Primary chronological-by-user test  |  {n} evaluated users  |  relevance threshold of 4 stars")

        fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))
        for ax, (key, label) in zip(axes, [("catalog_coverage", "Catalog coverage"),
                                          ("long_tail_share", "Long-tail positions")]):
            bars = ax.bar(SHORT, data[key], color=COLORS, width=.64)
            ax.bar_label(bars, labels=[f"{value:.1%}" for value in data[key]], padding=3, fontsize=9)
            ax.set(title=label, ylim=(0, max(.1, data[key].max() * 1.18)))
            percentage(ax)
        coverage = save(fig, folder, "05_test_coverage_tail.png", "Long-tail exposure and catalog coverage",
                        "Primary test at K=10. The long tail is the catalog outside the top 20% by training rating count.")

        fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.3, 4.55))
        hist = model.counts
        x, y = lorenz(hist)
        ax.plot(x, y, linestyle="--", color=INK, linewidth=1.5,
                label=f"Training ratings ({gini(hist):.3f})")
        for method, color in zip(METHODS, COLORS):
            counts = exposure_counts((items[:10] for items in rankings[method].values()), len(hist))
            x, y = lorenz(counts)
            ax.plot(x, y, color=color, linewidth=2, label=f"{method} ({gini(counts):.3f})")
        ax.plot([0, 1], [0, 1], color="#a7bac4", linewidth=.75)
        ax.set(title="Lorenz curves (Gini in legend)", xlabel="Cumulative share of movies",
               ylabel="Cumulative share of counts", xlim=(0, 1), ylim=(0, 1))
        percentage(ax, "x")
        percentage(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=8)
        positions = np.arange(3)
        for i, (method, color) in enumerate(zip(METHODS, COLORS)):
            shares = data.loc[method, ["head1_share", "head5_share", "head10_share"]].to_numpy(float)
            bx.bar(positions + (i - 1.5) * .19, shares, color=color, width=.17)
        bx.set(title="Exposure going to popular movies", ylim=(0, 1.07),
               ylabel="Share of recommendation positions", xticks=positions,
               xticklabels=["Top 1%", "Top 5%", "Top 10%"])
        percentage(bx)
        concentration = save(fig, folder, "06_exposure_concentration.png",
                             "Where recommendation exposure concentrates",
                             "Primary test at K=10. Zero-position movies count in Gini. Training ratings and simulated exposure are different measurements.")

        fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.2))
        selected = sweep.loc[sweep.selected].iloc[0]
        for ax, key, label, prop in [
            (axes[0, 0], "ndcg", "NDCG@10", False), (axes[0, 1], "long_tail_share", "Long-tail positions", True),
            (axes[0, 2], "catalog_coverage", "Catalog coverage", True),
            (axes[1, 0], "head1_share", "Top 1% positions", True), (axes[1, 1], "exposure_gini", "Exposure Gini", False),
        ]:
            ax.plot(sweep["lambda"], sweep[key], "o-", color=COLORS[2], markersize=4)
            ax.scatter(selected["lambda"], selected[key], s=68, color=ACCENT, edgecolor="white", zorder=4)
            ax.set(title=label, xlabel="Popularity penalty (λ)")
            if prop:
                percentage(ax)
        axes[0, 0].axhline(selected.ndcg_floor, color=COLORS[1], ls="--", lw=1.4, label="95% of CF NDCG")
        axes[0, 0].legend(loc="lower left", frameon=False, fontsize=8)
        ax = axes[1, 2]
        ax.plot(sweep.long_tail_share, sweep.ndcg, "o-", color=COLORS[2], markersize=4)
        ax.scatter(selected.long_tail_share, selected.ndcg, s=68, color=ACCENT, edgecolor="white", zorder=4)
        ax.annotate(f"Selected λ={selected['lambda']:g}", (selected.long_tail_share, selected.ndcg),
                    xytext=(23, 9), textcoords="offset points", color=ACCENT, fontsize=8,
                    arrowprops={"arrowstyle": "-", "color": ACCENT, "lw": .7})
        ax.set(title="Accuracy–long-tail trade-off", xlabel="Long-tail positions", ylabel="NDCG@10")
        percentage(ax, "x")
        tradeoff = save(fig, folder, "07_validation_tradeoff.png", "What changes as the popularity penalty grows?",
                        "Primary validation only. The selected weight maximizes tail share among settings retaining at least 95% of baseline NDCG@10.")

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
        positions = np.arange(3)
        counts = groups[groups.method.eq(METHODS[0])].users
        labels = [f"{name}\n(n={size})" for name, size in zip(("Lower", "Middle", "Higher"), counts)]
        for ax, key, title in [(axes[0], "popularity_gap", "Recommendation minus history"),
                               (axes[1], "ndcg", "Retrieval accuracy by group")]:
            for i, (method, color) in enumerate(zip(METHODS, COLORS)):
                vals = groups[groups.method.eq(method)][key]
                ax.bar(positions + (i - 1.5) * .19, vals, width=.17, color=color, label=method)
            ax.axhline(0, color=MUTED, linewidth=.6)
            ax.set(title=title, xticks=positions, xticklabels=labels)
        axes[0].set(ylabel="Gap in normalized log popularity")
        axes[1].set(ylabel="NDCG@10")
        handles, names = axes[1].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper left", bbox_to_anchor=(.067, .918),
                   ncol=4, frameon=False, fontsize=9)
        group_chart = save(fig, folder, "08_user_preference_groups.png",
                           "Popularity gaps by training preference",
                           "Primary test at K=10. Groups are training users ranked by the mean popularity of their 4+ star titles.",
                           top=.78)
    return accuracy, coverage, concentration, tradeoff, group_chart


def tail_mechanism_figure(folder, exposure):
    labels = ["Item CF", "Popularity rerank"]
    tail = exposure.tail_positions.to_numpy()
    unlinked = exposure.tail_positions_without_profile_link.to_numpy()
    linked = tail - unlinked
    with plt.rc_context(STYLE):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.2, 4.5))
        ax.bar(labels, linked, width=.54, color=COLORS[2], label="Profile co-like link")
        ax.bar(labels, unlinked, bottom=linked, width=.54, color="#bd663b", label="No profile co-like link")
        for i, (total, above, below) in enumerate(zip(tail, unlinked, linked)):
            ax.text(i, total + 21, f"{total:,} total", ha="center", fontsize=9)
            if above > 40:
                ax.text(i, below + above / 2, f"{above:,} without a link",
                        ha="center", va="center", color="white", fontsize=9)
        ax.set(title="Long-tail recommendation positions", ylabel="Positions", ylim=(0, 1170))
        ax.legend(loc="upper left", frameon=False, fontsize=8)

        x = np.arange(2)
        for i, color in enumerate([COLORS[2], ACCENT]):
            row = exposure.iloc[i]
            values = [row.unique_movies, row.unique_tail_movies]
            bars = bx.bar(x + (i - .5) * .28, values, width=.25, color=color, label=labels[i])
            bx.bar_label(bars, padding=3, fontsize=9)
        bx.set(title="Distinct movies recommended", ylabel="Movies",
               xticks=x, xticklabels=["Full training catalog", "Long-tail movies"], ylim=(0, 960))
        bx.legend(loc="upper right", frameon=False, fontsize=8)
        return save(
            fig, folder, "09_tail_exposure_mechanism.png", "The long tail gained slots and lost titles",
            "Per-user retrospective test, K=10. The five most-exposed tail movies took 497 of 965 reranked tail positions.",
        )
