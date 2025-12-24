from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation



BoundaryType = Literal["dirichlet", "neumann"] 
ICType = Literal["uniform", "hotspot", "gaussian"]


@dataclass
class Heat1DConfig:
    L: float
    alpha: float
    dx: float
    dt: float
    T: float
    bc_type: BoundaryType
    left_value: float = 0.0
    right_value: float = 0.0


def stability_ratio(alpha: float, dt: float, dx: float) -> float:
    """Compute r = alpha*dt/dx^2."""
    return alpha * dt / (dx * dx)


def check_stability(alpha: float, dt: float, dx: float) -> tuple[bool, float]:
    """Return (is_stable, r) under the common explicit stability rule r <= 0.5."""
    r = stability_ratio(alpha, dt, dx)
    return (r <= 0.5), r


def _apply_boundary(u: np.ndarray, cfg: Heat1DConfig) -> None:
    """Apply boundary conditions in-place to u."""
    if cfg.bc_type == "dirichlet":
        u[0] = cfg.left_value
        u[-1] = cfg.right_value
    elif cfg.bc_type == "neumann":
        if len(u) < 3:
            raise ValueError("Neumann BC needs at least 3 grid points.")
        u[0] = u[1]
        u[-1] = u[-2]
    else:
        raise ValueError(f"Unknown bc_type: {cfg.bc_type}")


def make_initial_condition(
    x: np.ndarray,
    ic_type: ICType,
    base_temp: float = 0.0,
    hot_temp: float = 100.0,
    center: Optional[float] = None,
    width: float = 0.1,
) -> np.ndarray:
    """
    Initial condition u(x,0).
      - uniform : u=base_temp everywhere
      - hotspot : u=hot_temp in a segment around center (half-width = width*L), else base_temp
      - gaussian: u=base + (hot-base)*exp(-0.5*((x-center)/sigma)^2), sigma = width*L
    """
    x = np.asarray(x, dtype=float)
    L = float(x[-1] - x[0])

    if center is None:
        center = x[0] + 0.5 * L
    if width <= 0:
        raise ValueError("width must be positive.")

    u0 = np.full_like(x, fill_value=base_temp, dtype=float)

    if ic_type == "uniform":
        return u0

    if ic_type == "hotspot":
        half = max(1e-12, width * L)
        mask = (x >= (center - half)) & (x <= (center + half))
        u0[mask] = hot_temp
        return u0

    if ic_type == "gaussian":
        sigma = max(1e-12, width * L)
        u0 = base_temp + (hot_temp - base_temp) * np.exp(-0.5 * ((x - center) / sigma) ** 2)
        return u0

    raise ValueError(f"Unknown ic_type: {ic_type}")


def solve_explicit(cfg: Heat1DConfig, u0: np.ndarray, store_every: int = 1) -> dict:
    """
    Solve 1D heat equation using explicit FDM.

    Returns dict:
      - x: spatial grid (Nx,)
      - t: stored time points (Ns,)
      - U: temperature snapshots (Ns, Nx)
      - r: stability ratio
    """

    if cfg.L <= 0 or cfg.dx <= 0 or cfg.dt <= 0 or cfg.T <= 0:
        raise ValueError("L, dx, dt, T must be positive.")
    if cfg.alpha <= 0:
        raise ValueError("alpha must be positive.")
    if store_every <= 0:
        raise ValueError("store_every must be >= 1.")

    Nx = int(round(cfg.L / cfg.dx)) + 1
    if Nx < 3:
        raise ValueError("Need at least 3 spatial points; reduce dx or increase L.")
    x = np.linspace(0.0, cfg.L, Nx)

    Nt = int(np.floor(cfg.T / cfg.dt)) + 1
    if Nt < 2:
        raise ValueError("Need at least 2 time steps; increase T or reduce dt.")

    u = np.asarray(u0, dtype=float).copy()
    if u.shape != (Nx,):
        raise ValueError(f"u0 shape must be ({Nx},), got {u.shape}")

    _apply_boundary(u, cfg)

    r = stability_ratio(cfg.alpha, cfg.dt, cfg.dx)

    times: list[float] = []
    snapshots: list[np.ndarray] = []

    def store(n: int) -> None:
        if n % store_every == 0:
            times.append(n * cfg.dt)
            snapshots.append(u.copy())

    store(0)

    u_new = u.copy()
    for n in range(1, Nt):
        u_new[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])

        _apply_boundary(u_new, cfg)

        u, u_new = u_new, u

        store(n)

    U = np.vstack(snapshots) if snapshots else u[None, :]
    return {"x": x, "t": np.array(times, dtype=float), "U": U, "r": r}


def save_final_to_csv(path: str, x: np.ndarray, u_final: np.ndarray) -> None:
    """Save final profile to CSV with columns: x,u."""
    data = np.column_stack([x, u_final])
    np.savetxt(path, data, delimiter=",", header="x,u", comments="")


def plot_final_profile(
    x: np.ndarray,
    U: np.ndarray,
    t: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    plt.figure()
    plt.plot(x, U[-1])
    plt.xlabel("x")
    plt.ylabel("Temperature u(x,t)")
    plt.title(f"Final temperature profile (t = {t[-1]:.6g})")
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


def plot_heatmap(
    x: np.ndarray,
    U: np.ndarray,
    t: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    plt.figure()
    extent = [float(x[0]), float(x[-1]), float(t[0]), float(t[-1])]
    plt.imshow(U, aspect="auto", origin="lower", extent=extent)
    plt.colorbar(label="Temperature")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("Temperature heatmap u(x,t)")
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


def animate_profile(
    x: np.ndarray,
    U: np.ndarray,
    t: np.ndarray,
    interval_ms: int = 50,
    save_path: Optional[str] = None,
) -> None:
    fig, ax = plt.subplots()
    (line,) = ax.plot(x, U[0])
    ax.set_xlabel("x")
    ax.set_ylabel("Temperature u(x,t)")
    ax.grid(True)

    y_min = float(np.min(U))
    y_max = float(np.max(U))
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0
    ax.set_ylim(y_min, y_max)

    def update(i: int):
        line.set_ydata(U[i])
        ax.set_title(f"t = {t[i]:.6g}")
        return (line,)

    anim = FuncAnimation(fig, update, frames=len(t), interval=interval_ms, blit=True)

    if save_path:
        fps = max(1, int(1000 / interval_ms))
        if save_path.lower().endswith(".gif"):
            anim.save(save_path, writer="pillow", fps=fps)
        else:
            # mp4 needs ffmpeg installed
            anim.save(save_path, fps=fps)

    plt.show()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="1D Heat Equation Simulator (Explicit FDM)")

    # core parameters
    p.add_argument("--L", type=float, default=1.0, help="Rod length")
    p.add_argument("--alpha", type=float, default=0.01, help="Thermal diffusivity")
    p.add_argument("--dx", type=float, default=0.01, help="Spatial step")
    p.add_argument("--dt", type=float, default=0.0005, help="Time step")
    p.add_argument("--T", type=float, default=0.1, help="Total simulation time")

    # boundary conditions
    p.add_argument("--bc", choices=["dirichlet", "neumann"], default="dirichlet",
                   help="Boundary condition")
    p.add_argument("--left", type=float, default=0.0, help="Left boundary value (dirichlet)")
    p.add_argument("--right", type=float, default=0.0, help="Right boundary value (dirichlet)")

    # initial conditions
    p.add_argument("--ic", choices=["uniform", "hotspot", "gaussian"], default="hotspot",
                   help="Initial condition type")
    p.add_argument("--base", type=float, default=0.0, help="Base temperature")
    p.add_argument("--hot", type=float, default=100.0, help="Hot temperature")
    p.add_argument("--center", type=float, default=None, help="Hotspot/gaussian center (0~L)")
    p.add_argument("--width", type=float, default=0.1, help="Width ratio relative to L")

    # storage / visualization
    p.add_argument("--store_every", type=int, default=5,
                   help="Store snapshot every N steps (for animation/heatmap)")
    p.add_argument("--plot", action="store_true", help="Plot final profile")
    p.add_argument("--heatmap", action="store_true", help="Plot heatmap")
    p.add_argument("--animate", action="store_true", help="Show animation")
    p.add_argument("--interval", type=int, default=50, help="Animation interval (ms)")

    # outputs
    p.add_argument("--csv", type=str, default=None, help="Save final profile to CSV path")
    p.add_argument("--savefig", type=str, default=None, help="Save final profile figure path")
    p.add_argument("--saveheat", type=str, default=None, help="Save heatmap figure path")
    p.add_argument("--saveanim", type=str, default=None, help="Save animation path (.gif or .mp4)")

    return p


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()

    args.plot = True
    args.heatmap = True
    args.animate = True

    cfg = Heat1DConfig(
        L=args.L,
        alpha=args.alpha,
        dx=args.dx,
        dt=args.dt,
        T=args.T,
        bc_type=args.bc,
        left_value=args.left,
        right_value=args.right,
    )

    ok, r = check_stability(cfg.alpha, cfg.dt, cfg.dx)
    if ok:
        print(f"[OK] Stability ratio r = alpha*dt/dx^2 = {r:.6g} (<= 0.5)")
    else:
        print(f"[WARNING] Stability ratio r = alpha*dt/dx^2 = {r:.6g} (> 0.5)")
        print("          Explicit scheme may diverge. Consider reducing dt or increasing dx.")

    Nx = int(round(cfg.L / cfg.dx)) + 1
    x = np.linspace(0.0, cfg.L, Nx)
    u0 = make_initial_condition(
        x=x,
        ic_type=args.ic,
        base_temp=args.base,
        hot_temp=args.hot,
        center=args.center,
        width=args.width,
    )

    result = solve_explicit(cfg, u0, store_every=max(1, args.store_every))
    x = result["x"]
    t = result["t"]
    U = result["U"]

    if args.csv:
        save_final_to_csv(args.csv, x, U[-1])
        print(f"[Saved] CSV -> {args.csv}")

    if args.plot:
        plot_final_profile(x, U, t, save_path=args.savefig)

    if args.heatmap:
        plot_heatmap(x, U, t, save_path=args.saveheat)

    if args.animate:
        animate_profile(x, U, t, interval_ms=max(1, args.interval), save_path=args.saveanim)


if __name__ == "__main__":
    main()