"""Flow matching noising path x_t = (1 - t) * x_0 + t * eps (data -> noise) for a 2D Gaussian mixture.

Heatmap: exact p_t; dots: samples carried along the path; arrows (optional): marginal velocity u_t.
Everything is configured in the GUI:

  - t slider / mouse wheel: move along the path
  - click an ellipse centre to select a gaussian, drag it to move its mean (while t < 0.9)
  - sliders: mean, std devs (sx, sy) and rotation of the selected gaussian, i.e. Sigma = R diag(sx^2, sy^2) R^T
  - add / remove buttons: change the number of gaussians (ellipses show the 1-sigma contour of each p_t component)

    uv run python -m approximation.fm_gaussian [-n 3]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.widgets import Button, CheckButtons, Slider


def rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class Component:
    def __init__(
        self, mean: list[float], sx: float = 0.3, sy: float = 0.3, theta: float = 0.0
    ):
        self.mean = np.asarray(mean, dtype=float)
        self.sx, self.sy, self.theta = sx, sy, theta

    @property
    def factor(self) -> np.ndarray:  # shape: (2, 2)
        return rotation(self.theta) @ np.diag([self.sx, self.sy])

    @property
    def cov(self) -> np.ndarray:  # shape: (2, 2)
        return self.factor @ self.factor.T


class GaussianMixture2D:
    """Equally weighted mixture of 2D Gaussians N(mean_k, Sigma_k)."""

    def __init__(self, components: list[Component]):
        self.components = components

    @property
    def means(self) -> np.ndarray:
        return np.stack([c.mean for c in self.components])

    @property
    def covs(self) -> np.ndarray:
        return np.stack([c.cov for c in self.components])

    def path_components(self, t):
        """Components of p_t: x_t | k ~ N((1-t) mu_k, (1-t)^2 Sigma_k + t^2 I)."""
        return (1 - t) * self.means, (1 - t) ** 2 * self.covs + t**2 * np.eye(2)

    def _responsibilities(self, x, t):
        m, S = self.path_components(t)
        d = x[:, None, :] - m[None]  # (P, K, 2)
        quad = np.einsum("pki,kij,pkj->pk", d, np.linalg.inv(S), d)
        log_p = (
            -np.log(len(m))
            - np.log(2 * np.pi)
            - 0.5 * np.linalg.slogdet(S)[1]
            - 0.5 * quad
        )
        return np.exp(log_p), m, S, d

    def density(self, x, t):
        return self._responsibilities(x, t)[0].sum(-1)

    def velocity(self, x, t):
        """u_t(x) = E[eps - x_0 | x_t = x]; per component Cov(eps - x_0, x_t) = t I - (1-t) Sigma."""
        p, _, S, d = self._responsibilities(x, t)
        r = p / p.sum(-1, keepdims=True)
        gain = (t * np.eye(2) - (1 - t) * self.covs) @ np.linalg.inv(S)  # (K, 2, 2)
        v_k = -self.means[None] + np.einsum("kij,pkj->pki", gain, d)
        return (r[..., None] * v_k).sum(1)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "-n", "--num", type=int, default=3, help="initial number of gaussians"
    )
    p.add_argument(
        "--radius", type=float, default=2.5, help="circle radius for the initial means"
    )
    p.add_argument("--particles", type=int, default=400)
    p.add_argument(
        "--extent", type=float, default=4.5, help="plot covers [-extent, extent]^2"
    )
    p.add_argument("--grid", type=int, default=120, help="heatmap resolution")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    e, g = args.extent, args.grid
    rng = np.random.default_rng(args.seed)
    angles = 2 * np.pi * np.arange(args.num) / args.num
    mix = GaussianMixture2D(
        [Component([args.radius * np.cos(a), args.radius * np.sin(a)]) for a in angles]
    )

    # fixed randomness, so that edits move the samples instead of resampling them
    u = rng.random(args.particles)  # picks the component
    z = rng.standard_normal((args.particles, 2))  # x_0 = mean + L z
    eps = rng.standard_normal((args.particles, 2))

    axis = np.linspace(-e, e, g)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)  # y outer, x inner
    arrows = np.linspace(-e * 0.9, e * 0.9, 18)
    arrow_pts = np.stack(np.meshgrid(arrows, arrows), -1).reshape(-1, 2)
    cell = arrows[1] - arrows[0]

    state = {"sel": 0, "peak": 1.0, "max_speed": 1.0, "syncing": False, "drag": False}

    fig = plt.figure(figsize=(8, 10.5))
    ax = fig.add_axes((0.08, 0.38, 0.84, 0.57))
    ax.set_title(r"$x_t = (1-t)\,x_0 + t\,\epsilon$   (data $\to$ noise)")
    ax.set_aspect("equal")
    heat = ax.imshow(
        np.zeros((g, g)), origin="lower", extent=(-e, e, -e, e), cmap="inferno",
        interpolation="bilinear",
    )  # fmt: skip
    dots = ax.scatter(
        np.zeros(args.particles), np.zeros(args.particles), s=6, c="white", alpha=0.7
    )
    quiv = ax.quiver(
        arrow_pts[:, 0], arrow_pts[:, 1], np.zeros(len(arrow_pts)), np.zeros(len(arrow_pts)),
        angles="xy", scale_units="xy", scale=1, color="#ff7878", width=0.003, visible=False,
    )  # fmt: skip
    ax.set_xlim(-e, e)
    ax.set_ylim(-e, e)
    ellipses: list[Ellipse] = []
    centres = ax.scatter([], [], s=30, c="cyan", zorder=5)

    def make_slider(y, label, lo, hi, val):
        return Slider(fig.add_axes([0.2, y, 0.55, 0.025]), label, lo, hi, valinit=val)

    s_t = make_slider(0.31, "t", 0, 1, 0)
    s_mx = make_slider(0.25, "mean x", -e, e, 0)
    s_my = make_slider(0.21, "mean y", -e, e, 0)
    s_sx = make_slider(0.17, "std x", 0.05, 2, 0.3)
    s_sy = make_slider(0.13, "std y", 0.05, 2, 0.3)
    s_th = make_slider(0.09, "rotation", -np.pi / 2, np.pi / 2, 0)
    b_add = Button(fig.add_axes((0.08, 0.02, 0.18, 0.045)), "add gaussian")
    b_rem = Button(fig.add_axes((0.28, 0.02, 0.18, 0.045)), "remove selected")
    toggle = CheckButtons(
        fig.add_axes((0.62, 0.015, 0.3, 0.055)), ["vector field"], [False]
    )
    sel_sliders = (s_mx, s_my, s_sx, s_sy, s_th)

    def rescale():  # fix colour / arrow scales so that they stay comparable across t
        ts = np.linspace(0, 1, 11)
        state["peak"] = max(mix.density(grid, t).max() for t in ts)
        state["max_speed"] = max(
            np.linalg.norm(mix.velocity(arrow_pts, t), axis=-1).max() for t in ts
        )
        heat.set_clim(0, state["peak"])

    def sync_sliders():
        c = mix.components[state["sel"]]
        state["syncing"] = True
        for s, v in zip(sel_sliders, (*c.mean, c.sx, c.sy, c.theta)):
            s.set_val(v)
        state["syncing"] = False

    def draw(rescale_first=False):
        if rescale_first:
            rescale()
        t = s_t.val
        comps = mix.components
        k = np.minimum(
            np.searchsorted(np.arange(1, len(comps) + 1) / len(comps), u),
            len(comps) - 1,
        )
        factors = np.stack([c.factor for c in comps])
        x0 = mix.means[k] + np.einsum("pij,pj->pi", factors[k], z)
        heat.set_data(mix.density(grid, t).reshape(g, g))
        dots.set_offsets((1 - t) * x0 + t * eps)

        m, S = mix.path_components(t)
        while len(ellipses) < len(comps):
            ellipses.append(ax.add_patch(Ellipse((0, 0), 1, 1, fill=False, zorder=4)))
        while len(ellipses) > len(comps):
            ellipses.pop().remove()
        for i, (el, mi, Si) in enumerate(zip(ellipses, m, S)):
            w, v = np.linalg.eigh(Si)
            el.set_center(mi)
            el.set_width(2 * np.sqrt(w[1]))
            el.set_height(2 * np.sqrt(w[0]))
            el.set_angle(np.degrees(np.arctan2(v[1, 1], v[0, 1])))
            selected = i == state["sel"]
            el.set_edgecolor("cyan" if selected else "white")
            el.set_linewidth(2 if selected else 1)
            el.set_linestyle("-" if selected else "--")
        centres.set_offsets(m)
        centres.set_color(
            ["cyan" if i == state["sel"] else "white" for i in range(len(comps))]
        )

        show = toggle.get_status()[0]
        if show:
            uv = mix.velocity(arrow_pts, t) / state["max_speed"] * cell * 1.2
            quiv.set_UVC(uv[:, 0], uv[:, 1])
        quiv.set_visible(show)
        fig.canvas.draw_idle()

    def on_param(_):
        if state["syncing"]:
            return
        c = mix.components[state["sel"]]
        c.mean = np.array([s_mx.val, s_my.val])
        c.sx, c.sy, c.theta = s_sx.val, s_sy.val, s_th.val
        draw(rescale_first=True)

    def select(i):
        state["sel"] = i
        sync_sliders()
        draw()

    def add(_):
        mix.components.append(Component(list(rng.uniform(-e / 2, e / 2, 2))))
        select(len(mix.components) - 1)
        draw(rescale_first=True)

    def remove(_):
        if len(mix.components) > 1:
            del mix.components[state["sel"]]
            select(min(state["sel"], len(mix.components) - 1))
            draw(rescale_first=True)

    def on_press(ev):
        if ev.inaxes is not ax or ev.button != 1:
            return
        m, _ = mix.path_components(s_t.val)
        dist = np.hypot(*(m - [ev.xdata, ev.ydata]).T)
        if dist.min() < 0.04 * 2 * e:
            select(int(dist.argmin()))
            state["drag"] = True

    def on_motion(ev):
        t = s_t.val
        if state["drag"] and ev.inaxes is ax and t < 0.9:
            mx, my = np.clip([ev.xdata, ev.ydata], -e * (1 - t), e * (1 - t)) / (1 - t)
            s_mx.set_val(mx)  # triggers on_param
            s_my.set_val(my)

    def on_release(_):
        state["drag"] = False

    for s in sel_sliders:
        s.on_changed(on_param)
    s_t.on_changed(lambda _: draw())
    toggle.on_clicked(lambda _: draw())
    b_add.on_clicked(add)
    b_rem.on_clicked(remove)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect(
        "scroll_event",
        lambda ev: s_t.set_val(min(1, max(0, s_t.val + 0.02 * np.sign(ev.step)))),
    )

    sync_sliders()
    draw(rescale_first=True)
    plt.show()


if __name__ == "__main__":
    main()
