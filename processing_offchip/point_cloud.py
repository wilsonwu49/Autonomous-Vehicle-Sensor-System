# python radar_mimo.py <capture.bin> [--start N] [--angle capon|fft] [--clutter on|off] [--capon-frames N] [--fps F] [--save out.mp4|out.gif]
#   capture: --chirps --samples --slope --fs-ksps --idle-us --ramp-end-us --start-ghz --tx --tx-ids --rx --frame-period-ms --range-per-bin --vel-per-bin
#   file:    --iq-order qi|iq|lanes|lane1  --rx-layout noninterleaved|interleaved  --skip N
#   other:   --y-layout yours|ti  --edge-bins N  --help

import argparse
import os
from collections import deque
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

C = 299_792_458.0

AOP_X = np.array([-1, -1, 0, 0, -3, -3, -2, -2, -1, -1, 0, 0])
AOP_Y = np.array([-1, 0, -1, 0, -3, -2, -3, -2, -3, -2, -3, -2])
AOP_ROT = np.array([1, -1] * 6) 
RANGE_CFAR = dict(mode="CASO", win=8, guard=4, threshold_db=15, cyclic=False)
DOPPLER_CFAR = dict(mode="CA", win=4, guard=2, threshold_db=15, cyclic=True)

CONFIG = SimpleNamespace(

    file="12_4_recording.bin",

    # capture configuration
    fs_ksps=10000,
    samples=256,
    slope=60,                 # MHz/us
    idle_us=100,
    ramp_end_us=60,
    start_ghz=60.0,
    chirps=128,               # total chirps per frame (including TX cycles)
    rx=4,
    tx=1,
    tx_ids="0",              # TX antennas in chirp order
    frame_period_ms=40,

    # these are optional overrides for after calibration
    range_per_bin=None,       # optional override in meters
    vel_per_bin=None,         # optional override in m/s; 0 means show Doppler bins

    #file layout
    iq_order="lanes",        # "qi", "iq", "lanes", or "lane1"
    rx_layout="noninterleaved",  # "noninterleaved" or "interleaved"
    skip=0,                   # number of frames to skip at start of file

    # processing
    angle="capon",           # "bartlett", "capon", or "fft"
    clutter="off",           # "on" or "off"
    cov_frames=10,            # frames pooled for covariance estimation
    y_layout="ti",
    edge_bins=5,

    # display / output
    polar="scan",            # "scan" or "pattern"
    start=0,                  # first frame to display
    fps=20,
    save=None,                #  "point_cloud.mp4" or "point_cloud.gif"
)

# unit conversion and verification after input in the config struct for use in rest of script
def derive(a):
    #safeguards
    if a.chirps % a.tx:
            raise SystemExit(f"chirps ({a.chirps}) must be divisible by tx ({a.tx})")
    if a.chirps * T_c > a.frame_period_ms * 1e-3:
            print("WARNING: chirps don't fit in the frame period; check frame period or chirp # (multiply it by tx)")
    if a.samples / fs > a.ramp_end_us * 1e-6:
            print("WARNING: ADC sampling time exceeds rampEndTime; check samples or ramp")
    
    slope = a.slope * 1e12
    fs = a.fs_ksps * 1e3
    T_c = (a.idle_us + a.ramp_end_us) * 1e-6
    lam = C / (a.start_ghz * 1e9)

    loops = a.chirps // a.tx
    T_slow = T_c * a.tx

    # theoretical resolutions
    range_theory = C * fs / (2 * slope * a.samples)
    vel_theory = lam / (2 * loops * T_slow)

    # experimentally calibrated resolutions, if available
    range_cal = a.range_per_bin
    vel_cal = a.vel_per_bin

    return {
        "loops": loops,
        "range_theory": range_theory,
        "vel_theory": vel_theory,
        "range_per_bin": range_cal if range_cal is not None else range_theory,
        "vel_per_bin": vel_cal if vel_cal is not None else vel_theory,
    }

def geometry(a):
    # AOP_X/Y/ROT hold all 12 virtual channels (3 TX x 4 RX), TX-major.
    # keep only the 4-channel block of each TX that was used, in chirp order

    # safeguards
    try:
        tx_ids = [int(t) for t in a.tx_ids.split(",")]
    except ValueError:
        raise SystemExit(f"tx-ids must be comma-separated integers, got '{a.tx_ids}'")
    if a.rx != 4:
        raise SystemExit("MIMO geometry assumes rx 4!")
    if len(tx_ids) != a.tx:
        raise SystemExit(f"tx-ids lists {len(tx_ids)} TX but tx is {a.tx}")
    if len(set(tx_ids)) != len(tx_ids) or not all(0 <= t <= 2 for t in tx_ids):
        raise SystemExit(f"--tx-ids must be distinct values from 0, 1, 2; got {tx_ids}")
    idx = np.concatenate([np.arange(t * 4, t * 4 + 4) for t in tx_ids])

    return AOP_X[idx], AOP_Y[idx], AOP_ROT[idx]

def setup(a):
    d = derive(a)
    X, Y, rot = geometry(a)
    pad = 2 if a.iq_order == "lane1" else 1
    frame_bytes = 4 * a.samples * a.chirps * a.rx * pad
    # define grid for scannign across angles
    az_grid = np.arange(-60, 61, 1.0)
    el_grid = np.arange(-30, 31, 1.0)
    AZ, EL = np.meshgrid(az_grid, el_grid)

    # an object containing the calcukated + required info for processing
    return SimpleNamespace(
        #og config, derived config, antenna geomtry
        a=a, d=d, X=X, Y=Y, w=rot.astype(np.complex64),

        #raw data -> memmap allows me to not have t load it all into ram
        frame_bytes=frame_bytes,
        raw=np.memmap(a.file, dtype=np.int16, mode="r"),
        n_frames=os.path.getsize(a.file) // frame_bytes - a.skip,

        # angle grids, steering vector
        az_grid=az_grid, el_grid=el_grid, AZ=AZ, EL=EL,
        A=steering_vector(AZ, EL, X, Y),

        #non capon angle stuff
        sin_axis=2 * np.fft.fftshift(np.fft.fftfreq(32)),
        beam_az=np.arange(-90, 90.5, 0.5),

        #capon covariance history: the queue is the size of a.capon frames
        history=deque(maxlen=max(1, a.capon_frames)),
    )

# 1. read a frame
# input: the outputfrom setup for s, and 
def load_frame(s, n):
    a = s.a
    words = s.frame_bytes // 2
    start = words * (a.skip + n)
    raw = np.asarray(s.raw[start:start + words], dtype=np.float32)

    # read according to iq order 
    # REMOVE WHEN THIS IS SOLIDIFIED PERMANENTLY
    if a.iq_order == "lane1":
        p = raw[0::2].reshape(-1, 2)
        iq = p[:, 0] + 1j * p[:, 1]
    elif a.iq_order == "qi":
        p = raw.reshape(-1, 2)
        iq = p[:, 1] + 1j * p[:, 0]
    elif a.iq_order == "iq":
        p = raw.reshape(-1, 2)
        iq = p[:, 0] + 1j * p[:, 1]
    else:
        p = raw.reshape(-1, 4)
        iq = np.empty(p.shape[0] * 2, dtype=np.complex64)
        iq[0::2] = p[:, 0] + 1j * p[:, 2]
        iq[1::2] = p[:, 1] + 1j * p[:, 3]
    iq = iq.astype(np.complex64)
    if a.rx_layout == "noninterleaved":
        return iq.reshape(a.chirps, a.rx, a.samples)
    return iq.reshape(a.chirps, a.samples, a.rx).transpose(0, 2, 1)

# 2, 3 range-Doppler

#reshapes radar cube 
def to_virtual(frame, s):
    x = frame.reshape(s.d["loops"], s.a.tx * s.a.rx, s.a.samples)
    return x * s.w[None, :, None]

def range_fft(x):
    return np.fft.fft(x * np.hamming(x.shape[2]), axis=2)

# removes signal components that remain approximately constant across chirps, 
# such as reflections from stationary objects
# besr used for moving objects, as it removes them. when calibrating range, turn off.
def clutter_removal(rfft):
    return rfft - rfft.mean(axis=0, keepdims=True)

def doppler_fft(rfft):
    windowed = rfft * np.hamming(rfft.shape[0])[:, None, None]
    return np.fft.fftshift(np.fft.fft(windowed, axis=0), axes=0)

# produces the heat map from the doppler fft radar cube
# collapses the data across virtual antennas for visualization
def detection_matrix(rd):
    return np.mean(20 * np.log10(np.abs(rd) + 1e-12), axis=1)


# 4. angle 

# calculates the expected phase response of every radar antenna element for a 
# signal arriving from a particular azimuth and elevation angle, or a grid of them
# returns: complex valued matrix whre aach column is a steering vector for one particular directio
def steering_vector(az_deg, el_deg, x, y):
    az = np.deg2rad(np.asarray(az_deg)).ravel()
    el = np.deg2rad(np.asarray(el_deg)).ravel()
    u = np.sin(az) * np.cos(el)
    v = np.sin(el)
    return np.exp(1j * np.pi * (x[:, None] * u[None, :] + y[:, None] * v[None, :])).astype(np.complex64)

# phase correction for each virtual antenna based on the Doppler bin being processed
# they fire at diff times -> diff phase accumulates for moving targets -> need to align them for angle estimation

# WORKS FOR TDM not simultaneous firing
def doppler_phase(d, s):
    loops = s.d["loops"]
    tx = np.repeat(np.arange(s.a.tx), s.a.rx)
    return np.exp(-2j * np.pi * (d - loops // 2) * tx / (loops * s.a.tx)).astype(np.complex64)


# fft method for angle estimation : this will be the worst, it is a spatial fft (in essence 12 point)
# this is mostly for comparison
def fft_angle(values, s):
    rows, cols = s.Y - s.Y.min(), s.X - s.X.min()
    grid = np.zeros((rows.max() + 1, cols.max() + 1), dtype=complex)
    grid[rows, cols] = values
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(grid, s=(32, 32))))
    row, col = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    el = np.arcsin(s.sin_axis[row])
    az = np.arcsin(np.clip(s.sin_axis[col] / np.cos(el), -1, 1))
    return az, el

# capon method for angle estimation
# uses the correlations between antenna measurements to suppress interference 
# and noise while preserving signals arriving from a tested direction.

# returns a 2D array aach element represents the capon response for one elevation/azimuth combination
def capon_spectrum(snaps, s):
    R = snaps @ snaps.conj().T / snaps.shape[1]
    R += 1e-3 * np.trace(R).real / len(R) * np.eye(len(R))
    denom = np.sum(s.A.conj() * np.linalg.solve(R, s.A), axis=0).real
    return (1.0 / np.maximum(denom, 1e-12)).reshape(s.EL.shape), R


# evalutes possible peaks in capon or bartlett spectrum based on neighbords and the floordb.
def local_peaks(P, floor_db=10):
    padded = np.pad(P, 1, constant_values=-np.inf)
    h, w = P.shape
    neighbors = np.max([padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                        for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)], axis=0)
    keep = (P >= neighbors) & (P >= P.max() / 10 ** (floor_db / 10))
    return list(zip(*np.nonzero(keep)))


def capon_angle(snaps, guess, s):
    P, R = capon_spectrum(snaps, s)
    g_az, g_el = np.degrees(guess)
    r, c = min(local_peaks(P), key=lambda rc: (s.AZ[rc] - g_az) ** 2 + (s.EL[rc] - g_el) ** 2)
    return np.radians(s.AZ[r, c]), np.radians(s.EL[r, c]), P, R


def beam_patterns(R, az, el, s):
    # Gain of the beamformer weights steered at (az, el), swept across azimuth at that elevation.
    #   Capon:        w = R^-1 a0 / (a0^H R^-1 a0)  -> unit gain at a0, nulls on other energy in R
    #   conventional: w = a0 / N                    -> plain delay-and-sum beam, same direction
    a0 = steering_vector(np.degrees(az), np.degrees(el), s.X, s.Y)[:, 0]
    A = steering_vector(s.beam_az, np.full_like(s.beam_az, np.degrees(el)), s.X, s.Y)
    w_capon = np.linalg.solve(R, a0)
    w_capon /= a0.conj() @ w_capon
    w_conv = a0 / len(a0)
    to_db = lambda w: 10 * np.log10(np.abs(w.conj() @ A) ** 2 + 1e-12)
    return to_db(w_capon), to_db(w_conv)

# 5. CFAR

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
        noise[..., :reach] = np.inf
        noise[..., n - reach:] = np.inf
    return np.moveaxis(noise, -1, axis)


def detect(power_db, s):
    p = power_db
    range_noise = cfar_noise(p, **RANGE_CFAR, axis=1)
    doppler_noise = cfar_noise(p, **DOPPLER_CFAR, axis=0)
    hit = ((p >= range_noise + RANGE_CFAR["threshold_db"])
           & (p >= np.roll(p, 1, axis=1)) & (p >= np.roll(p, -1, axis=1))
           & (p >= doppler_noise + DOPPLER_CFAR["threshold_db"])
           & (p >= np.roll(p, 1, axis=0)) & (p >= np.roll(p, -1, axis=0)))
    edge = s.a.edge_bins
    hit[:, :edge] = False
    hit[:, p.shape[1] - edge:] = False
    d, b = np.nonzero(hit)
    return list(zip(d, b, p[d, b] - range_noise[d, b]))


# 8. angle




# 9. xyz

def to_xyz(r, az, el):
    return r * np.cos(el) * np.sin(az), r * np.cos(el) * np.cos(az), r * np.sin(el)


# full chain

def point_cloud(frame, s):
    return process_frame(frame, s)[0]


def process_frame(frame, s):
    rfft = range_fft(to_virtual(frame, s))
    if s.a.clutter == "on":
        rfft = clutter_removal(rfft)
    s.history.append(rfft)
    rd = doppler_fft(rfft)
    power_db = detection_matrix(rd)

    loops, vel = s.d["loops"], s.d["vel_per_bin"]
    points, maps = [], []
    for d, b, snr in detect(power_db, s):
        comp = doppler_phase(d, s)
        az, el = fft_angle(rd[d, :, b] * comp, s)
        if s.a.angle == "capon":
            snaps = np.concatenate([h[:, :, b].T for h in s.history], axis=1) * comp[:, None]
            az, el, P, R = capon_angle(snaps, (az, el), s)
            maps.append((snr, b, P, az, el, R))
        x, y, z = to_xyz(b * s.d["range_per_bin"], az, el)
        v = (d - loops // 2) * vel if vel else d - loops // 2
        points.append([x, y, z, v, snr])
    best = max(maps, key=lambda m: m[0]) if maps else None
    return np.array(points).reshape(-1, 5), power_db, best


# display

def make_figure(s):
    rmax = s.a.samples * s.d["range_per_bin"]
    loops, vel = s.d["loops"], s.d["vel_per_bin"]
    step = vel if vel else 1.0
    v_axis = (np.arange(loops) - loops // 2) * step
    ranges = np.arange(s.a.samples) * s.d["range_per_bin"]
    v_label = "Radial velocity (m/s)" if vel else "Doppler bin"
    color = dict(cmap="Blues", vmin=0, vmax=50, edgecolors="k")

    fig = plt.figure(figsize=(17, 9))
    lay = fig.add_gridspec(2, 3)
    f = SimpleNamespace(fig=fig, ranges=ranges, color=color, title=fig.suptitle("", fontsize=14))

    f.ax_top = fig.add_subplot(lay[0, 0])
    f.top = f.ax_top.scatter([], [], c=[], **color)
    f.ax_top.plot(0, 0, "k^", markersize=10)
    f.ax_top.set(xlim=(-rmax / 2, rmax / 2), ylim=(0, rmax), xlabel="Sideways x (m)",
                 ylabel="Forward y (m)", title="Top-down", aspect="equal")
    fig.colorbar(f.top, ax=f.ax_top, label="SNR (dB)")

    f.ax_beam = fig.add_subplot(lay[0, 1], projection="polar")
    f.ax_beam.set_theta_zero_location("N")
    f.ax_beam.set_theta_direction(-1)          # +azimuth to the right, like +x in the top-down view
    f.ax_beam.set_thetamin(-90)
    f.ax_beam.set_thetamax(90)
    f.ax_beam.set_rlim(-40, 10)
    f.ax_beam.set_rticks([-30, -20, -10, 0])
    theta = np.radians(s.beam_az)
    f.beam_capon, = f.ax_beam.plot(theta, np.full_like(theta, np.nan), lw=2, label="Capon beam")
    f.beam_conv, = f.ax_beam.plot(theta, np.full_like(theta, np.nan), "--", lw=1, color="gray",
                                  label="conventional beam")
    f.beam_pick, = f.ax_beam.plot([], [], "r-", lw=1.5, label="picked angle")
    f.ax_beam.set_title("Beam (dB), strongest detection", pad=12)
    f.ax_beam.legend(loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)

    f.ax_3d = fig.add_subplot(lay[0, 2], projection="3d")
    f.ax_3d.set(xlim=(-rmax / 2, rmax / 2), ylim=(0, rmax), zlim=(-rmax / 3, rmax / 3),
                xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title="3D")

    f.ax_rd = fig.add_subplot(lay[1, 0])
    f.heat = f.ax_rd.imshow(np.zeros((s.a.samples, loops)), origin="lower", aspect="auto", cmap="Blues",
                            extent=[v_axis[0] - step / 2, v_axis[-1] + step / 2, 0, rmax])
    f.circles = f.ax_rd.scatter([], [], s=120, facecolors="none", edgecolors="red", linewidths=1.5)
    f.ax_rd.set(xlabel=v_label, ylabel="Range (m)", title="Range-Doppler (red = detections)")
    fig.colorbar(f.heat, ax=f.ax_rd, label="dB")

    f.ax_prof = fig.add_subplot(lay[1, 1])
    f.signal, = f.ax_prof.plot(ranges, np.zeros(s.a.samples), label="zero-velocity row")
    f.thresh, = f.ax_prof.plot(ranges, np.zeros(s.a.samples), "--", label="range CFAR threshold")
    f.hits = f.ax_prof.scatter([], [], marker="x", s=80, color="red", zorder=3, label="detections")
    f.ax_prof.set(xlim=(0, rmax), xlabel="Range (m)", ylabel="dB", title="Range profile, zero velocity")
    f.ax_prof.legend(loc="upper right")
    f.ax_prof.grid(True)

    f.ax_cap = fig.add_subplot(lay[1, 2])
    f.cap = f.ax_cap.imshow(np.zeros(s.EL.shape), origin="lower", aspect="auto", cmap="turbo",
                            vmin=-30, vmax=0, extent=[-60.5, 60.5, -30.5, 30.5])
    f.cap_pick, = f.ax_cap.plot([], [], "wx", markersize=12, mew=2)
    f.ax_cap.set(xlabel="Azimuth (deg)", ylabel="Elevation (deg)", title="Capon, strongest detection")
    fig.colorbar(f.cap, ax=f.ax_cap, label="dB")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return f


def draw(f, s, n):
    points, power_db, best = process_frame(load_frame(s, n), s)
    loops, vel = s.d["loops"], s.d["vel_per_bin"]
    r = np.linalg.norm(points[:, :3], axis=1)

    f.top.set_offsets(points[:, [0, 1]])
    f.top.set_array(points[:, 4])
    for old in list(f.ax_3d.collections):
        old.remove()
    f.ax_3d.scatter(points[:, 0], points[:, 1], points[:, 2], c=points[:, 4], **f.color)

    f.heat.set_data(power_db.T)
    f.heat.set_clim(power_db.max() - 50, power_db.max())
    f.circles.set_offsets(np.column_stack([points[:, 3], r]))

    row = power_db[loops // 2]
    threshold = cfar_noise(row, **RANGE_CFAR) + RANGE_CFAR["threshold_db"]
    f.signal.set_ydata(row)
    f.thresh.set_ydata(np.where(np.isinf(threshold), np.nan, threshold))
    static = points[:, 3] == 0
    bins = np.round(r[static] / s.d["range_per_bin"]).astype(int)
    f.hits.set_offsets(np.column_stack([r[static], row[bins]]))
    f.ax_prof.set_ylim(row.min() - 5, row.max() + 5)

    if best is not None:
        snr, b, P, az, el, R = best
        capon_db, conv_db = beam_patterns(R, az, el, s)
        f.beam_capon.set_ydata(capon_db)
        f.beam_conv.set_ydata(conv_db)
        f.beam_pick.set_data([az, az], [-40, 10])
        f.ax_beam.set_title(f"Beam (dB) at {b * s.d['range_per_bin']:.2f} m, "
                            f"az {np.degrees(az):.0f}°, cut at el {np.degrees(el):.0f}°", pad=12)
        f.cap.set_data(10 * np.log10(P / P.max()))
        f.cap_pick.set_data([np.degrees(az)], [np.degrees(el)])
        f.ax_cap.set_title(f"Capon, strongest detection ({b * s.d['range_per_bin']:.2f} m)")

    f.title.set_text(f"Frame {n + 1} / {s.n_frames}   ·   {len(points)} points   ·   angle: {s.a.angle}")


def main():
    a = CONFIG
    s = setup(a)
    f = make_figure(s)
    anim = FuncAnimation(f.fig, lambda n: draw(f, s, n), frames=range(a.start, s.n_frames),
                         interval=1000 / a.fps)
    if a.save:
        if not a.save.lower().endswith(".gif"):
            import imageio_ffmpeg
            plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        anim.save(a.save, fps=a.fps)
    else:
        plt.show()


if __name__ == "__main__":
    main()