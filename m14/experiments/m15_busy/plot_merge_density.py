"""Plot the two preselected M15 congestion episodes plus the common exit-flow predictions."""

import matplotlib
import numpy as np
from merge_density_rollouts import OUT, REPO

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    folder = REPO / "_progress/figures/m15_merge_density"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9aa7ab",
            "text.color": "#19282a",
            "axes.labelcolor": "#314748",
        }
    )
    fig, axes = plt.subplots(
        2, 5, figsize=(15.3, 6.3), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.17]}
    )
    fig.subplots_adjust(
        left=0.055, right=0.985, top=0.79, bottom=0.19, hspace=0.61, wspace=0.28
    )
    fig.text(0.055, 0.961, "Three-lane merge congestion", fontsize=21, weight="bold")
    fig.text(
        0.055,
        0.912,
        "Frozen M15 controller   ·   density at 19 detectors   ·   30-second intervals",
        fontsize=11,
    )
    names = [
        "SUMO",
        "Original DeepONet",
        "Boundary-only correction",
        "With lagged detector",
        "Downstream exit flow",
    ]
    for j, h in enumerate(names):
        axes[0, j].set_title(h, weight="bold", fontsize=11.8, pad=22)
    for row, (split, profile, seed, title) in enumerate(
        [("policy_test", 6, 100, "ID"), ("policy_ood", 7, 101, "OOD")]
    ):
        z = np.load(OUT / f"pred_{split}.npz")
        (i,) = np.where((z["profile"] == profile) & (z["seed"] == seed))[0]
        p = np.load(OUT / f"corrected_{split}.npy")[i]
        o = np.load(OUT / f"observer_{split}.npy")[i]
        for j, v in enumerate((z["y"][i], z["rho"][i], p, o)):
            ax = axes[row, j]
            im = ax.imshow(
                v,
                aspect="auto",
                origin="lower",
                extent=(0, 60, 0.05, 1.95),
                vmin=0,
                vmax=40,
                cmap="Blues",
                interpolation="nearest",
            )
            ax.axhline(1.3, color="#474c4e", lw=0.7, ls=(0, (4, 3)))
            ax.set_xlim(0, 60)
            ax.set_yticks([0.5, 1, 1.5])
            if j == 0:
                ax.set_ylabel("Position (km)")
            else:
                ax.tick_params(labelleft=False)
            if j == 3:
                ax.axhline(1.2, color="#dc9749", lw=0.9, ls=(0, (2, 2)))
            ax.text(0, 1.035, f"Peak {v.max():.1f}", transform=ax.transAxes, size=9)
        ax = axes[row, 4]
        t = (np.arange(120) + 0.5) / 2
        ax.plot(t, z["q"][i], color="#26353a", lw=1.1)
        ax.plot(t, z["qhat"][i], color="#07887b", lw=1.6)
        ax.set(xlim=(0, 60), ylim=(0, 6600), yticks=[0, 2000, 4000, 6000])
        ax.set_ylabel("veh/h")
        ax.grid(alpha=0.18)
        flow_pct = (
            100 * np.linalg.norm(z["q"][i] - z["qhat"][i]) / np.linalg.norm(z["q"][i])
        )
        ax.text(
            0, 1.035, f"Relative L2 {flow_pct:.1f}%", transform=ax.transAxes, size=9
        )
        for ax in axes[row]:
            ax.set_xticks([0, 15, 30, 45, 60])
            if row == 1:
                ax.set_xlabel("Time (min)")
        fig.text(
            0.055,
            axes[row, 0].get_position().y0 - 0.057 if row == 0 else 0.065,
            f"{title}   ·   profile {profile}, traffic seed {seed}",
            weight="bold",
            fontsize=10.1,
        )
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([0.055, 0.022, 0.16, 0.015]),
        orientation="horizontal",
        ticks=[0, 10, 20, 30, 40],
    )
    cb.outline.set_visible(False)
    fig.text(0.225, 0.025, "Density (veh/km/lane)", va="center", fontsize=9)
    fig.legend(
        [
            Line2D([], [], color="#474c4e", ls="--"),
            Line2D([], [], color="#dc9749", ls=":"),
            Line2D([], [], color="#26353a"),
            Line2D([], [], color="#07887b"),
        ],
        [
            "Merge (1.3 km)",
            "Lagged detector (1.2 km)",
            "SUMO exit flow",
            "All three model flow curves",
        ],
        loc="center right",
        bbox_to_anchor=(0.987, 0.03),
        ncol=4,
        frameon=False,
        fontsize=9.3,
    )
    fig.savefig(
        folder / "held_out_fields.png", dpi=165, bbox_inches="tight", pad_inches=0.13
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
