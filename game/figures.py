"""Figures 1-7."""

import matplotlib

matplotlib.use("Agg")  # only saves files
from .model import ROOT
from .theory import width as equilibrium_width, welfare as gain
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

out = ROOT / "figures"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#364957",
        "axes.labelcolor": "#172f40",
        "text.color": "#172f40",
        "xtick.color": "#263c4b",
        "ytick.color": "#263c4b",
        "pdf.fonttype": 42,
        "axes.labelsize": 13,
    }
)
blue, green, orange, gray = "#006b9e", "#008562", "#b75103", "#606971"


def start():
    fig, ax = plt.subplots(figsize=(5.15, 3.4))
    fig.subplots_adjust(left=0.16, bottom=0.205, right=0.96, top=0.955)
    ax.tick_params(length=3, labelsize=11)
    ax.grid(axis="y", color="#e7ecef", lw=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, n):
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / (n + "." + ext),
            dpi=180,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def timeline():
    fig, ax = plt.subplots(figsize=(12, 2.15))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    ax.set(xlim=(0, 5), ylim=(0, 1))
    ax.axis("off")
    labels = [
        ("Post contracts", "Providers set prices\nand cancellation fees."),
        ("Book", "Reserve neither, one,\nor both services."),
        (
            "Early signal $Z$",
            "Update beliefs and\nrelease bookings at\nthe early fees.",
        ),
        ("Optional query $Y$", "Pay for information\nor rely on the\nearly signal."),
        (
            "Consume",
            "Observe late offers,\nchoose a service or exit,\nand pay late fees.",
        ),
    ]
    for i, (title, body) in enumerate(labels):
        color = blue if i == 0 else green
        x = i + 0.5
        ax.plot(x, 0.69, "o", ms=9, color=color)
        if i < 4:
            ax.annotate(
                "",
                (x + 0.94, 0.69),
                (x + 0.05, 0.69),
                arrowprops=dict(arrowstyle="->", color="#8da0ab"),
            )
        ax.text(x, 0.53, title, ha="center", weight="bold", size=13)
        ax.text(x, 0.429, body, ha="center", va="top", size=11)
    for left, right, label, color in [
        (0, 1, "Stage 1. Providers commit", blue),
        (
            1,
            5,
            "Stage 2. Consumers book, learn, and choose under fixed contracts",
            green,
        ),
    ]:
        ax.text(
            (left + right) / 2,
            0.86,
            label,
            color=color,
            ha="center",
            weight="bold",
            size=11,
        )
        ax.plot([left + 0.025, right - 0.025], [0.808, 0.808], color=color, lw=1)
    save(fig, "timeline")


def benchmark():
    # L = sigma = 1
    w0 = np.sqrt(5) - 2
    fee = (1 - w0) ** 2 / 4
    fig, a = start()
    x = np.sort(np.r_[np.linspace(-1, 1, 1001), -w0, w0])
    G = (1 - abs(x)) ** 2 / 4
    a.fill_between(x, G, fee, where=abs(x) <= w0, color="#badff0")
    a.vlines([-w0, w0], 0, fee, ls=":", color=blue, lw=1.2)
    a.plot(x, G, color=blue, lw=2)
    a.axhline(fee, color=orange, lw=1.7, ls="--")
    a.scatter([-w0, w0], [fee, fee], color=blue, s=19, zorder=5)
    a.text(0.965, fee + 0.012, r"$f^*\simeq 0.146$", ha="right", color=orange)
    a.text(-0.59, 0.083, r"$G(s)$", color=blue, fontsize=14)
    a.annotate(
        "",
        xy=(w0, 0.047),
        xytext=(-w0, 0.047),
        arrowprops=dict(arrowstyle="<->", color="#172f40"),
    )
    a.text(0, 0.055, "Book both", ha="center", fontsize=11)
    a.set(
        xlim=(-1, 1),
        ylim=(0, 0.27),
        xticks=[-1, -0.5, -w0, 0, w0, 0.5, 1],
        xticklabels=[r"$-1$", r"$-0.5$", r"$-w^*$", "0", r"$w^*$", "0.5", "1"],
        xlabel=r"Initial relative preference $s$",
        ylabel="Option value or fee",
    )
    save(fig, "booking-value")
    k = np.sort(np.r_[np.linspace(0, 0.5, 1001) ** 2, 1 / 12])
    w = equilibrium_width(k)

    def W(u):
        return gain(u, k)

    assert np.allclose(W(1), 1 / 12 - k) and np.all(
        W(w) <= W(1 - 2 * np.sqrt(k)) + 1e-13
    )
    assert abs(W(w)[0] * 12 - 0.55417528) < 1e-8
    for welfare, name in [(False, "overlap-width"), (True, "welfare-gain")]:
        fig, a = start()
        for width, color, style, label in [
            (np.ones_like(k), gray, ":", r"Full refund ($f=0$)"),
            (1 - 2 * np.sqrt(k), green, "-", r"Efficient ($f=K$)"),
            (w, orange, "--", r"Equilibrium ($f=f^*$)"),
        ]:
            a.plot(
                k,
                W(width) if welfare else width,
                color=color,
                ls=style,
                lw=2.1,
                label=label,
            )
        a.set(
            xlim=(0, 0.25),
            xticks=np.arange(0, 0.26, 0.05),
            xlabel=r"Resource cost per cancellation $K$",
        )
        a.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        if welfare:
            a.set(ylim=(-0.18, 0.102), ylabel="Welfare gain per AI user")
            a.axhline(0, color="#324353", lw=0.9, zorder=1)
            a.axvline(1 / 12, ymin=0.43, color="#566977", ls=(0, (4, 4)), lw=1.05)
            a.scatter([1 / 12], [0], s=24, color=gray, zorder=5)
            a.text(0.094, 0.069, r"$K=\sigma/12$", fontsize=13)
            a.legend(
                loc="lower left",
                frameon=True,
                edgecolor="white",
                fontsize=10.7,
                handlelength=2.2,
                facecolor="white",
                framealpha=0.96,
            )
        else:
            a.set(ylim=(0, 1.09), ylabel=r"Overlap half-width $w$")
            a.text(0.244, 0.901, r"Full refund ($f=0$)", color=gray, ha="right")
            a.text(0.095, 0.49, r"Efficient ($f=K$)", color=green)
            a.text(0.027, 0.262, r"Equilibrium ($f=f^*$)", color=orange)
        save(fig, name)


def learning():
    # h=c=1, K=1/50, alpha=1/2, H=.3
    S, L, g = 2.5, 2.25, 2 / 9
    fig, a = start()
    a.plot([-S, -2, 2, S], [0, g, g, 0], color=blue, lw=2.4, label="Trapezoidal")
    a.plot([-L, -L, L, L], [0, g, g, 0], color=orange, ls="--", lw=1.8, label="Uniform")
    a.set(
        xlim=(-2.68, 2.68),
        ylim=(0, 0.252),
        xlabel=r"Initial preference $s$",
        ylabel="Probability density",
        xticks=[-2, -1, 0, 1, 2],
        yticks=[0, 0.05, 0.1, 0.15, 0.2],
    )
    a.vlines([-2, 2], 0, g, ls=":", lw=1, color=gray)
    a.annotate(
        "",
        xy=(2, 0.18),
        xytext=(-2, 0.18),
        arrowprops=dict(arrowstyle="<->", color=gray),
    )
    a.text(0, 0.156, r"Common density $g=2/9$", ha="center")
    a.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.31),
        frameon=True,
        edgecolor="white",
        framealpha=1,
    )
    save(fig, "preference-density")
    tau = np.unique(np.r_[np.linspace(0, 0.23, 501), 1 / 150])
    u = equilibrium_width(tau + 0.02)
    F = (1 - u) ** 2 / 4
    f = F - tau

    idx = np.where(tau == 1 / 150)[0][0]
    assert np.allclose(
        [u[idx], f[idx], F[idx], u[idx] / L, u[idx] / (2 * L)],
        [0.2, 23 / 150, 0.16, 4 / 45, 2 / 45],
    )
    assert np.all(np.diff(f) < 0) and np.all(np.diff(F) > 0)
    for outcome in [0, 1]:
        fig, a = start()
        a.set(
            xlim=(0, 0.23),
            xticks=[0, 0.05, 0.1, 0.15, 0.2, 0.23],
            xlabel=r"Management and query cost $\tau=e+\kappa$",
        )
        a.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        if outcome == 0:
            a.plot(tau, F, color=orange, ls="--", lw=2.2)
            a.plot(tau, f, color=blue, lw=2.2)
            a.text(0.014, 0.211, r"Effective cost $F^*=f^*+\tau$", color=orange)
            a.text(0.012, 0.063, r"Posted fee $f^*$", color=blue)
            a.set(ylim=(0, 0.266), ylabel="Cost or fee per double booking")
            a.axhline(0.02, lw=1, ls=":", color=gray)
            a.text(0.009, 0.025, r"$K=0.02$", color=gray, fontsize=10.5)
            save(fig, "fee-response")
        else:
            a.plot(tau, 100 * u / L, color=green, lw=2.2)
            a.plot(tau, 50 * u / L, color=blue, ls="--", lw=2.2)
            a.set(
                ylim=(0, 10.15),
                yticks=np.arange(0, 11, 2),
                yticklabels=[str(i) + "%" for i in range(0, 11, 2)],
                ylabel="Share booking twice",
            )
            a.text(0.09, 7.65, "AI users", color=green)
            a.text(0.026, 1.33, "All consumers", color=blue)
            for r, col in [(100, green), (50, blue)]:
                a.scatter(
                    tau[idx],
                    r * u[idx] / L,
                    color=col,
                    s=33,
                    zorder=4,
                    edgecolors="white",
                )
            save(fig, "learning-overlap")


def main():
    out.mkdir(exist_ok=True)
    timeline()
    benchmark()
    learning()


if __name__ == "__main__":
    main()
