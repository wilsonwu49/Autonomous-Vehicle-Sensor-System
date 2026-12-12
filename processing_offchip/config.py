from collections import deque
from dataclasses import dataclass, replace
from functools import cached_property
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# TODO: adjust point cloud axis relative to radar + as defined by camera team
# add calibration values after testing 
# split this script into sep. files for modularity/ease

C = 299_792_458.0

# geometry of 12-element virtual array of TI AWR6843AOP (3 TX x 4 RX, TX-major)
AOP_X = np.array([-1, -1, 0, 0, -3, -3, -2, -2, -1, -1, 0, 0])
AOP_Y = np.array([-1, 0, -1, 0, -3, -2, -3, -2, -3, -2, -3, -2])
AOP_ROT = np.array([1, -1] * 6)  # 180 degree correction

# cfar
RANGE_CFAR = dict(mode="CASO", win=6, guard=4, threshold_db=15, cyclic=False)
DOPPLER_CFAR = dict(mode="CA", win=4, guard=2, threshold_db=15, cyclic=True)

#NOTE this whole thing assumes lanes, noninterleaved
@dataclass(frozen=True)
class RadarConfig:
    file: str = "10ft.bin"

    fs_ksps: float = 12499          
    samples: int = 128               
    slope: float = 60               
    idle_us: float = 12
    ramp_end_us: float = 18.25
    start_ghz: float = 60.0
    chirps: int = 192               # includes tx!
    rx: int = 4
    tx: int = 3
    tx_ids: str = "0,1,2"           
    frame_period_ms: float = 33.3

    # optional overrides for after calibration
    range_per_bin: float | None = None   # meters
    vel_per_bin: float | None = None     # m/s; 0 means show Doppler bins

    # file layout
    skip: int = 0                        # frames to skip at start of file

    # processing"
    angle ="bartlett"
    clutter: str = "off"                 # "on" or "off"
    edge_bins: int = 5
    cov_frames: int = 10

    def __post_init__(self):
        if self.tx <= 0 or self.chirps % self.tx:
            raise SystemExit(f"chirps ({self.chirps}) must be divisible by tx ({self.tx})")
        if self.rx != 4:
            raise SystemExit("MIMO geometry assumes rx 4!")
        try:
            ids = [int(t) for t in self.tx_ids.split(",")]
        except ValueError:
            raise SystemExit(f"tx-ids must be comma-separated integers, got '{self.tx_ids}'")
        if len(ids) != self.tx:
            raise SystemExit(f"tx-ids lists {len(ids)} TX but tx is {self.tx}")
        if len(set(ids)) != len(ids) or not all(0 <= t <= 2 for t in ids):
            raise SystemExit(f"tx-ids must be distinct values from 0, 1, 2; got {ids}")

    # unit conversions
    @cached_property
    def tx_id_list(self):
        return [int(t) for t in self.tx_ids.split(",")]

    @cached_property
    def fs(self):
        return self.fs_ksps * 1e3

    @cached_property
    def slope_hz(self):
        return self.slope * 1e12

    @cached_property
    def T_c(self):
        return (self.idle_us + self.ramp_end_us) * 1e-6

    @cached_property
    def lam(self):
        return C / (self.start_ghz * 1e9)

    @cached_property
    def loops(self):
        return self.chirps // self.tx

    @cached_property
    def T_slow(self):
        return self.T_c * self.tx

    @cached_property
    def frame_bytes(self):
        return 4 * self.samples * self.chirps * self.rx   # complex int16 = 4 bytes

    # theoretical limits (ignore the window; calibration overrides below)
    @cached_property
    def res_range_theory(self):
        return C * self.fs / (2 * self.slope_hz * self.samples)

    @cached_property
    def res_vel_theory(self):
        return self.lam / (2 * self.loops * self.T_slow)

    @cached_property
    def range_max(self):
        return 0.9 * (C * self.fs / (2 * self.slope_hz))

    @cached_property
    def velocity_max(self):
        return 0.9 * (self.lam / (4 * self.T_slow))

    @cached_property
    def range_bin_m(self):
        return self.range_per_bin if self.range_per_bin is not None else self.res_range_theory

    @cached_property
    def vel_bin_ms(self):
        if self.vel_per_bin is None:
            return self.res_vel_theory
        return self.vel_per_bin or None

    def summary(self):
        print(f"Predicted ideal resolution of range: {self.res_range_theory * 100:.2f} cm")
        print(f"Predicted ideal resolution of vel: {self.res_vel_theory:.3f} m/s")
        print(f"Predicted max range: {self.range_max:.2f} m")
        print(f"Predicted max vel: {self.velocity_max:.2f} m/s")


def geometry(cfg):
    # keep only the 4-channel block of each TX that was used, in chirp order
    idx = np.concatenate([np.arange(t * 4, t * 4 + 4) for t in cfg.tx_id_list])
    return AOP_X[idx], AOP_Y[idx], AOP_ROT[idx]


def setup(cfg):
    cfg.summary()
    X, Y, rot = geometry(cfg)

    az_grid = np.arange(-60, 61, 1.0)
    el_grid = np.arange(-30, 31, 1.0)
    AZ, EL = np.meshgrid(az_grid, el_grid)
    A = steering_vector(AZ, EL, X, Y)

    AA = (A.conj()[:, None, :] * A[None, :, :]).reshape(len(X) ** 2, -1)   # (144, directions)

    return SimpleNamespace(
        cfg=cfg,
        X=X,
        Y=Y,
        rot=rot,
        az_grid=az_grid,
        el_grid=el_grid,
        AZ=AZ,
        EL=EL,
        A=A,
        AA=AA,
        history=deque(maxlen=max(1, cfg.cov_frames)),
    )

def begin_processing(b):
    raw = np.memmap(b.cfg.file, dtype=np.int16, mode="r")
    n_frames = (raw.size * 2) // b.cfg.frame_bytes - b.cfg.skip
    print(f"{n_frames} frames in {b.cfg.file}")

    results = []
    for n in range(n_frames):
        cube = read_frame(b, raw, n)
        if not np.any(cube):
            print(f"frame {n} is all zeros, skipping")
            continue
        rfft = range_fft(cube)

        #plot
        
        if b.cfg.clutter == "on":
            rfft = clutter_removal(rfft)

        range_profile = 20 * np.log10(np.mean(np.abs(rfft), axis=(0, 1)) + 1e-12)
        dfft = doppler_fft(rfft)
        dfft = tdm_correction(dfft, b.cfg)
        b.history.append(dfft) 

        # cfar on range dopp
        power_db = detection_matrix(dfft)          # (doppler, range)
        dets = detect(power_db, b)

        # capon for every range bin, doppler bins as snapshots -> (range, el, az)
        if b.cfg.angle == "capon":
            P = capon_all_bins(dfft, b)
        else:
            P = bartlett_all_bins(dfft, b)

        heatmap = P.max(axis=1) 

        # point cloud: one point per detection, angle from its range bin's Capon map
        points = []
        for d, r, snr in dets:
            az, el = pick_angle(P[r], dfft[d, :, r], b)
            x, y, z = to_xyz(r * b.cfg.range_bin_m, az, el)
            v = (d - b.cfg.loops // 2) * (b.cfg.vel_bin_ms or 1)   # bins if vel_per_bin=0
            points.append([x, y, z, v, snr])
        points = np.array(points).reshape(-1, 5) 
        
        results.append(SimpleNamespace(frame=n, range_profile=range_profile,
                                        power_db=power_db, dets=dets, points=points, heatmap=heatmap))  # columns: x, y, z, velocity, snr

    return results


def read_frame(b,raw,n):
    cfg = b.cfg
    words = cfg.frame_bytes // 2
    start = words * (cfg.skip + n)
    chunk = raw[start:start + words]
    if chunk.size < words:
        raise IndexError(f"frame {n} is past the end of the file")

    p = np.asarray(chunk, dtype=np.float32).reshape(-1, 4)
    iq = np.empty(p.shape[0] * 2, dtype=np.complex64)
    iq[0::2] = p[:, 0] + 1j * p[:, 2]
    iq[1::2] = p[:, 1] + 1j * p[:, 3]

    # (chirps, rx, samples) -> (loops, tx*rx, samples), TX-major
    cube = iq.reshape(cfg.loops, cfg.tx * cfg.rx, cfg.samples)
    return cube * b.rot[None, :, None].astype(np.float32)   # 180 degree correction

# --------------------------- RANGE -------------------------#
def range_fft(x):
    return np.fft.fft(x * np.hamming(x.shape[2]).astype(np.float32), axis=2)

def clutter_removal(rfft):
    return rfft - rfft.mean(axis=0, keepdims=True)

#---------------------------- DOPPLER-------------------------#

def doppler_fft(rfft):
    windowed = rfft * np.hamming(rfft.shape[0])[:, None, None]
    return np.fft.fftshift(np.fft.fft(windowed, axis=0), axes=0)

# each TX fires later within a loop, so a moving target picks up an extra phase
# per TX slot. Every Doppler bin has a known velocity, so remove it bin by bin.
def tdm_correction(dfft, cfg):
    k = np.repeat(np.arange(cfg.tx), cfg.rx)          
    d = np.arange(cfg.loops) - cfg.loops // 2         
    phase = np.exp(-2j * np.pi * np.outer(d, k) / (cfg.tx * cfg.loops)).astype(np.complex64)
    return dfft * phase[:, :, None]

# range-Doppler map for CFAR: magnitude in dB, averaged over the virtual antennas
def detection_matrix(dfft):
    return np.mean(20 * np.log10(np.abs(dfft) + 1e-12), axis=1)

#---------------------------ANGLE----------------------------#

# calculates the expected phase response of every radar antenna element for a 
# signal arriving from a particular azimuth and elevation angle, or a grid of them
# returns: complex valued matrix whre aach column is a steering vector for one particular directio
def steering_vector(az_deg, el_deg, x, y):
    az = np.deg2rad(np.asarray(az_deg)).ravel()
    el = np.deg2rad(np.asarray(el_deg)).ravel()
    u = np.sin(az) * np.cos(el)
    v = np.sin(el)
    return np.exp(1j * np.pi * (x[:, None] * u[None, :] + y[:, None] * v[None, :])).astype(np.complex64)

def capon_spectrum(snaps, s):
    # snaps: (12 virtual channels, N snapshots)
    R = snaps @ snaps.conj().T / snaps.shape[1]
    R += 1e-3 * np.trace(R).real / len(R) * np.eye(len(R))      # diagonal loading
    denom = np.sum(s.A.conj() * np.linalg.solve(R, s.A), axis=0).real
    return (1.0 / np.maximum(denom, 1e-12)).reshape(s.EL.shape)   # (61 el, 121 az)

def capon_all_bins(dfft, s):
    x = dfft.transpose(2, 1, 0)                                   # (range, virt, snaps)
    n = x.shape[1]
    R = x @ x.conj().transpose(0, 2, 1) / x.shape[2]              # (range, 12, 12)
    load = np.maximum(1e-3 * np.trace(R, axis1=1, axis2=2).real / n, 1e-9)
    Rinv = np.linalg.inv(R + load[:, None, None] * np.eye(n, dtype=R.dtype))
    denom = (Rinv.reshape(len(R), -1) @ s.AA).real                # a^H R^-1 a, all directions
    return (1.0 / np.maximum(denom, 1e-12)).reshape(len(R), *s.EL.shape)   # (range, el, az)

# a range bin's Capon map can hold several targets (same range, different speeds).
# this cell's own 12 channels give a rough direction; take the strongest Capon
# response within 15 degrees of it
def pick_angle(P, x, s):
    guess = np.abs(s.A.conj().T @ x).reshape(P.shape)
    gi, gj = np.unravel_index(np.argmax(guess), P.shape)
    near = (np.abs(s.EL - s.EL[gi, gj]) <= 15) & (np.abs(s.AZ - s.AZ[gi, gj]) <= 15)
    i, j = np.unravel_index(np.argmax(np.where(near, P, 0)), P.shape)
    return np.radians(s.AZ[i, j]), np.radians(s.EL[i, j])

# conventional beamforming (Bartlett): P = a^H R a for every direction
# same matrix trick as capon_all_bins, but with R instead of R^-1
def bartlett_all_bins(dfft, s):
    x = dfft.transpose(2, 1, 0)                                   # (range, virt, snaps)
    R = x @ x.conj().transpose(0, 2, 1) / x.shape[2]              # (range, 12, 12)
    P = (R.reshape(len(R), -1) @ s.AA).real                       # a^H R a, all directions
    return np.maximum(P, 1e-12).reshape(len(R), *s.EL.shape)      # (range, el, az)

# bartlett angle for one detection: steer the beam over the grid using only
# this cell's 12 channels and take the strongest direction 
def bartlett_angle(x, s):
    i, j = np.unravel_index(np.argmax(np.abs(s.A.conj().T @ x)), s.EL.shape)
    return np.radians(s.AZ[i, j]), np.radians(s.EL[i, j])

#---------------------------CFAR----------------------------#
def cfar_noise(m, mode, win, guard, cyclic, axis=-1, **_):
    m = np.moveaxis(np.asarray(m, dtype=np.float64), axis, -1)
    n = m.shape[-1]
    reach = win + guard
    if cyclic:
        padded = np.concatenate([m[..., -reach:], m, m[..., :reach]], axis=-1)
    else:
        padded = np.pad(m, [(0, 0)] * (m.ndim - 1) + [(reach, reach)])
    csum = np.concatenate([np.zeros(m.shape[:-1] + (1,)), np.cumsum(padded, axis=-1)], axis=-1)
    j = np.arange(n) + reach
    left = (csum[..., j - guard] - csum[..., j - guard - win]) / win
    right = (csum[..., j + guard + 1 + win] - csum[..., j + guard + 1]) / win
    noise = {"CA": (left + right) / 2, "CASO": np.minimum(left, right), "CAGO": np.maximum(left, right)}[mode]
    if not cyclic:
        i = np.arange(n)
        noise = np.where(i < reach, right, np.where(i >= n - reach, left, noise))
    return np.moveaxis(noise, -1, axis)

#--------------------
def to_xyz(r, az, el):
    return r * np.cos(el) * np.sin(az),  r * np.cos(el) * np.cos(az),  r * np.sin(el)

def detect(power_db, s):
    p = power_db
    range_noise = cfar_noise(p, **RANGE_CFAR, axis=1)
    doppler_noise = cfar_noise(p, **DOPPLER_CFAR, axis=0)
    hit = ((p >= range_noise + RANGE_CFAR["threshold_db"])
           & (p >= np.roll(p, 1, axis=1)) & (p >= np.roll(p, -1, axis=1))
           & (p >= doppler_noise + DOPPLER_CFAR["threshold_db"])
           & (p >= np.roll(p, 1, axis=0)) & (p >= np.roll(p, -1, axis=0)))
    edge = s.cfg.edge_bins
    hit[:, :edge] = False
    hit[:, p.shape[1] - edge:] = False
    d, b = np.nonzero(hit)
    return list(zip(d, b, p[d, b] - range_noise[d, b]))

#---------------------------ANIMATION----------------------------#
def animate(b, results):
    cfg = b.cfg
    rb = cfg.range_bin_m
    ranges = np.arange(cfg.samples) * rb
    step = cfg.vel_bin_ms or 1                         # m/s per Doppler bin, or 1 to show bins
    v_axis = (np.arange(cfg.loops) - cfg.loops // 2) * step

    # fixed limits over the whole recording, so frames are comparable
    pmax = max(r.power_db.max() for r in results)
    profiles = np.array([r.range_profile for r in results])
    hmax = max(10 * np.log10(r.heatmap.max()) for r in results)

    # top row: range profile, range-Doppler, range-azimuth
    # bottom row: three 2D slices of the point cloud
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained")
    ax_r, ax_rd, ax_h = axes[0]
    ax_xy, ax_xz, ax_yz = axes[1]

    # range profile
    line, = ax_r.plot(ranges, results[0].range_profile)
    ax_r.set(xlim=(0, ranges[-1]), ylim=(profiles.min() - 3, profiles.max() + 3),
             xlabel="Range (m)", ylabel="Magnitude (dB)", title="Range profile")
    ax_r.grid(True)

    # range-Doppler map, detections as red circles
    img = ax_rd.imshow(results[0].power_db.T, origin="lower", aspect="auto", cmap="viridis",
                       vmin=pmax - 50, vmax=pmax,
                       extent=[v_axis[0] - step / 2, v_axis[-1] + step / 2, -rb / 2, ranges[-1] + rb / 2])
    circles = ax_rd.scatter([], [], s=120, facecolors="none", edgecolors="red", linewidths=1.5)
    ax_rd.set(xlabel="Velocity (m/s)" if cfg.vel_bin_ms else "Doppler bin", ylabel="Range (m)",
              title="Range-Doppler map (red = CFAR detections)")
    fig.colorbar(img, ax=ax_rd, label="Magnitude (dB)")

    # range-azimuth heatmap (max over elevation), detections as white x
    heat = ax_h.imshow(10 * np.log10(results[0].heatmap), origin="lower", aspect="auto", cmap="turbo",
                       vmin=hmax - (40 if cfg.angle == "capon" else 15), vmax=hmax,   # Bartlett beams are broad
                       extent=[b.az_grid[0] - 0.5, b.az_grid[-1] + 0.5, -rb / 2, ranges[-1] + rb / 2])
    marks = ax_h.scatter([], [], marker="x", s=60, c="white", linewidths=1.5)
    ax_h.set(xlabel="Azimuth (deg)", ylabel="Range (m)",
             title=f"{cfg.angle.capitalize()} range-azimuth heatmap")
    fig.colorbar(heat, ax=ax_h, label=f"{cfg.angle.capitalize()} power (dB)")

    # point cloud slices: one dot per detection, coloured by velocity
    vmax = cfg.velocity_max
    rmax = ranges[-1]
    xlim, ylim, zlim = (-rmax / 2, rmax / 2), (0, rmax), (-rmax / 3, rmax / 3)
    slices = [  # (axis, column for horizontal, column for vertical, labels, limits, title)
        (ax_xy, 0, 1, ("x (m)", "y (m)"), (xlim, ylim), "Top view (x-y)"),
        (ax_xz, 0, 2, ("x (m)", "z (m)"), (xlim, zlim), "Front view (x-z)"),
        (ax_yz, 1, 2, ("y (m)", "z (m)"), (ylim, zlim), "Side view (y-z)"),
    ]
    clouds = []
    for ax, i, j, (lx, ly), (lim_a, lim_b), name in slices:
        sc = ax.scatter(np.empty(0), np.empty(0), c=np.empty(0), cmap="coolwarm",
                        vmin=-vmax, vmax=vmax, s=40, edgecolors="k")
        ax.set(xlim=lim_a, ylim=lim_b, xlabel=lx, ylabel=ly, title=name)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        clouds.append((sc, i, j))
    ax_xy.plot(0, 0, marker="^", c="k", ms=8)            # radar position
    ax_xz.plot(0, 0, marker="^", c="k", ms=8)
    ax_yz.plot(0, 0, marker=">", c="k", ms=8)
    fig.colorbar(clouds[0][0], ax=[ax_xy, ax_xz, ax_yz], label="Velocity (m/s)", shrink=0.8)

    title = fig.suptitle("")
    def update(i):
        r = results[i]
        line.set_ydata(r.range_profile)
        img.set_data(r.power_db.T)
        if r.dets:
            d, rbin = np.array([(d, rbin) for d, rbin, _ in r.dets]).T
            circles.set_offsets(np.column_stack([(d - cfg.loops // 2) * step, rbin * rb]))
        else:
            circles.set_offsets(np.empty((0, 2)))
        heat.set_data(10 * np.log10(r.heatmap))

        pts = r.points if len(r.points) else np.empty((0, 4))
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        marks.set_offsets(np.column_stack([np.degrees(np.arctan2(x, y)), np.sqrt(x**2 + y**2 + z**2)]))
        for sc, a, c in clouds:
            sc.set_offsets(pts[:, [a, c]])
            sc.set_array(pts[:, 3])

        title.set_text(f"Frame {r.frame}   |   {len(r.dets)} detections")
        return (line, img, circles, heat, marks, *(sc for sc, _, _ in clouds), title)

    anim = FuncAnimation(fig, update, frames=len(results), interval=cfg.frame_period_ms)
    plt.show()
    return anim

def main():
    cfg = RadarConfig()
    b = setup(cfg)

    results = begin_processing(b)
    animate(b, results)


if __name__ == "__main__":
    main()