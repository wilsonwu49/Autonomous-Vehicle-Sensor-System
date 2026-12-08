# calibration plan:

# calibration has to be done with the config that we are locked into.
# otherwise it will need ot be repeated: slope, sample rate, ADC timing and which TX antennas

# allow radar to heat up for 10-15 mins before beginning 

# RANGLE CAL
# clutter = off

# 1. put a reflector with a known range directly in front of radar with no angle
# ideally, put on a stand that is not a reflector (foam or cardboard, etc) and away from walls.
# 2. record this, for 200-250 frames for averaging later. Do a few known distances.
# 3. record the same scene with no reflector

#measurement should be r_true = k * r_measured + b. K should be 1, if not the config is wrong
# b should be a few centim

# ANGLE CAL
# tx = 3

# check angle sign convention by placing an object to the right and to thr left of the radar, and above/below
# rn it seems -10 off

# 1. per channel phase and gain. this is done with a target at 0 angle from the radar
# for a straight ahead target all 12 virt. antenna, all should see thr same phase
# 2. Line up an object and carefully measure angle relative to the perp line leading from radar sensor
# 3. record 250 frames, and do it a couple of times
# 4. Record again, but sweep the azimuth. Then again, but sweep the elevation do -40 to 40.

# measurement should be: sin(true) = a·sin(measured) + b

# VEL CAL
# there should not be much error here, vco is accurate. but the sign can be checked

# create CSV with true values in the followinf format:
# file,background,range_m,az_deg,el_deg

import argparse
import csv
import importlib.util
import json
import os
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAD = 16          # zero-padding factor for the fine range spectrum
rp = None         # the radar script, loaded in main()

# ------------------------------------------------------------------ helpers

def load_radar(path):
    spec = importlib.util.spec_from_file_location("radar_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# setup loading from rpoint cloud script
def make_state(file):
    a = SimpleNamespace(**vars(rp.CONFIG))
    a.file, a.clutter, a.skip = file, "off", 0
    a.cal_file = None
    return rp.setup(a)

#Coherent average over all chirp loops and frames -> (virtual channels, samples).
def average_static(file, max_frames):
    s = make_state(file)
    n = min(s.n_frames, max_frames)
    acc = 0
    for i in range(n):
        acc = acc + rp.to_virtual(rp.load_frame(s, i), s).mean(axis=0)
    return acc / n, s, n

#eak of the zero-padded range spectrum near r_guess.
# Returns (range in m, channel vector at the peak, SNR in dB).
def fine_range(avg, s, r_guess, search):
    ns = avg.shape[1]
    spec = np.fft.fft(avg * np.hamming(ns), n=ns * PAD, axis=1)
    power = np.sum(np.abs(spec) ** 2, axis=0)
    rpb = s.d["range_theory"]
    rng = np.arange(ns * PAD) / PAD * rpb
    ok = (np.abs(rng - r_guess) <= search) & (rng > s.a.edge_bins * rpb)
    if not ok.any():
        raise SystemExit(f"no range bins within {search} m of {r_guess} m")
    k = np.flatnonzero(ok)[np.argmax(power[ok])]
    snr = 10 * np.log10(power[k] / np.median(power))
    return rng[k], spec[:, k], snr

# single-target angle: maximise |a^H x| on a 1 deg grid, then refine to 0.05 deg
def estimate_angle(x, X, Y):
    def best(az, el):
        AZ, EL = np.meshgrid(az, el)
        p = np.abs(rp.steering_vector(AZ, EL, X, Y).conj().T @ x)
        i = np.argmax(p)
        return AZ.ravel()[i], EL.ravel()[i]
    az, el = best(np.arange(-90, 91, 1.0), np.arange(-60, 61, 1.0))
    return best(np.arange(az - 1.5, az + 1.55, 0.05), np.arange(el - 1.5, el + 1.55, 0.05))


def uv(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.sin(az) * np.cos(el), np.sin(el)


def from_uv(u, v):
    el = np.arcsin(np.clip(v, -1, 1))
    return np.degrees(np.arcsin(np.clip(u / np.cos(el), -1, 1))), np.degrees(el)


def fit_line(meas, true, min_spread):
    """true = scale * meas + offset. Offset only if the true values barely vary."""
    meas, true = np.asarray(meas, float), np.asarray(true, float)
    if len(true) >= 2 and np.ptp(true) >= min_spread:
        scale, offset = np.polyfit(meas, true, 1)
        return float(scale), float(offset)
    return 1.0, float(np.mean(true - meas))


def load_json(path):
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return {}


def save_json(path, cal):
    with open(path, "w") as fh:
        json.dump(cal, fh, indent=2)
    print(f"\nwrote {path}")


def config_stamp():
    c = rp.CONFIG
    keys = ("fs_ksps", "samples", "slope", "idle_us", "ramp_end_us", "start_ghz",
            "chirps", "tx", "tx_ids")
    return {k: getattr(c, k) for k in keys}


# ------------------------------------------------------------------ static mode
# ANGLE AND RANGE

def run_static(args):
    base = os.path.dirname(os.path.abspath(args.captures))
    path = lambda f: f if os.path.isabs(f) else os.path.join(base, f)
    with open(args.captures) as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("file") or "").strip()]
    if not rows:
        raise SystemExit("captures.csv has no rows")

    bg_cache, caps = {}, []
    for r in rows:
        avg, s, n = average_static(path(r["file"].strip()), args.max_frames)
        bg = (r.get("background") or "").strip()
        if bg:
            if bg not in bg_cache:
                bg_cache[bg] = average_static(path(bg), args.max_frames)[0]
            avg = avg - bg_cache[bg]
        r_true = float(r["range_m"])
        r_meas, x, snr = fine_range(avg, s, r_true, args.search)
        caps.append(dict(file=r["file"].strip(), bg=bool(bg), r_true=r_true,
                         az_true=float(r["az_deg"]), el_true=float(r["el_deg"]),
                         r_meas=r_meas, x=x, snr=snr, frames=n))
    X, Y = s.X, s.Y
    print(f"range bin {s.d['range_theory'] * 100:.2f} cm, {len(X)} virtual channels, "
          f"{len(caps)} captures, {sum(c['bg'] for c in caps)} with background subtraction\n")
    for c in caps:
        if c["snr"] < 20:
            print(f"WARNING: {c['file']}: reflector only {c['snr']:.0f} dB above the floor")

    # 1. range ----------------------------------------------------------------
    r_scale, r_off = fit_line([c["r_meas"] for c in caps], [c["r_true"] for c in caps], 0.5)

    # 2. channel phase / gain from boresight captures ----------------------------
    #    A target at az=0, el=0 should arrive with the same phase and amplitude on
    #    every virtual channel. Whatever differs is hardware: store 1/x per channel.
    bs = [c for c in caps if abs(c["az_true"]) < 1e-6 and abs(c["el_true"]) < 1e-6]
    if bs:
        per = []
        for c in bs:
            ci = 1.0 / c["x"]
            per.append(ci / ci[0])                    # reference: channel 0
        chan = np.mean(per, axis=0)
        chan /= np.mean(np.abs(chan))
        spread = np.degrees(np.std([np.angle(p / chan) for p in per], axis=0))
        print(f"channel correction from {len(bs)} boresight capture(s)")
        for k, cc in enumerate(chan):
            print(f"  ch{k:2d}  x={X[k]:+d} y={Y[k]:+d}  gain {abs(cc):5.2f}  "
                  f"phase {np.degrees(np.angle(cc)):+7.1f} deg"
                  + (f"   spread {spread[k]:4.1f} deg" if len(bs) > 1 else ""))
        if len(bs) > 1 and spread.max() > 10:
            print("  WARNING: boresight captures disagree by >10 deg: check alignment, multipath, warm-up")
    else:
        chan = np.ones(len(X), complex)
        print("WARNING: no capture at az=0, el=0 -> channel correction skipped")

    # 3. angle ------------------------------------------------------------------
    for c in caps:
        c["az_raw"], c["el_raw"] = estimate_angle(c["x"], X, Y)
        c["az_ch"], c["el_ch"] = estimate_angle(c["x"] * chan, X, Y)
    um, vm = uv(np.array([c["az_ch"] for c in caps]), np.array([c["el_ch"] for c in caps]))
    ut, vt = uv(np.array([c["az_true"] for c in caps]), np.array([c["el_true"] for c in caps]))
    u_scale, u_off = fit_line(um, ut, 0.2)
    v_scale, v_off = fit_line(vm, vt, 0.2)
    for c, u, v in zip(caps, um, vm):
        c["az_cal"], c["el_cal"] = from_uv(u_scale * u + u_off, v_scale * v + v_off)
        c["r_cal"] = r_scale * c["r_meas"] + r_off

    # report ----------------------------------------------------------------------
    print("\nper capture:  true / raw / calibrated")
    print(f"{'file':<20}{'SNR':>5} |{'range (m)':^24}|{'azimuth (deg)':^24}|{'elevation (deg)':^24}")
    for c in caps:
        print(f"{c['file'][:19]:<20}{c['snr']:5.0f} |"
              f"{c['r_true']:7.3f}{c['r_meas']:8.3f}{c['r_cal']:8.3f} |"
              f"{c['az_true']:7.1f}{c['az_raw']:8.1f}{c['az_cal']:8.1f} |"
              f"{c['el_true']:7.1f}{c['el_raw']:8.1f}{c['el_cal']:8.1f}")
    rr = np.array([c["r_cal"] - c["r_true"] for c in caps])
    ra = np.array([c["az_cal"] - c["az_true"] for c in caps])
    re = np.array([c["el_cal"] - c["el_true"] for c in caps])
    print(f"\nrange:      true = {r_scale:.4f} x measured {r_off:+.3f} m"
          f"residual rms {np.sqrt(np.mean(rr ** 2)) * 100:.1f} cm")
    print(f"azimuth:    u_true = {u_scale:.3f} x u {u_off:+.3f}"
          f"residual rms {np.sqrt(np.mean(ra ** 2)):.2f} deg")
    print(f"elevation:  v_true = {v_scale:.3f} x v {v_off:+.3f}"
          f"residual rms {np.sqrt(np.mean(re ** 2)):.2f} deg")
    if abs(r_scale - 1) > 0.02:
        print(f"WARNING: range scale {r_scale:.3f}: CONFIG slope / fs_ksps / samples may not match the radar")
    for name, sc in (("azimuth", u_scale), ("elevation", v_scale)):
        if sc < 0:
            print(f"WARNING: {name} is MIRRORED (scale < 0): check AOP_X/AOP_Y orientation or I/Q order")
        elif abs(sc - 1) > 0.15:
            print(f"WARNING: {name} scale {sc:.2f} is far from 1: check true angles / geometry")

    cal = load_json(args.out)
    cal.update({
        "config": config_stamp(),
        "range": {"scale": r_scale, "offset_m": r_off},
        "channel_cal": {"re": chan.real.tolist(), "im": chan.imag.tolist()},
        "angle": {"u_scale": u_scale, "u_offset": u_off, "v_scale": v_scale, "v_offset": v_off},
    })
    cal.setdefault("velocity", {"scale": 1.0})
    save_json(args.out, cal)
    plot_static(caps, chan, X, Y, os.path.splitext(args.out)[0] + "_static.png")


def plot_static(caps, chan, X, Y, png):
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    rt = np.array([c["r_true"] for c in caps])
    ax[0].plot(rt, [100 * (c["r_meas"] - c["r_true"]) for c in caps], "o", label="raw")
    ax[0].plot(rt, [100 * (c["r_cal"] - c["r_true"]) for c in caps], "s", label="calibrated")
    ax[0].set(xlabel="true range (m)", ylabel="error (cm)", title="Range error")
    for i, key in enumerate(("az", "el"), start=1):
        t = np.array([c[f"{key}_true"] for c in caps])
        ax[i].plot(t, [c[f"{key}_raw"] - c[f"{key}_true"] for c in caps], "o", label="raw")
        ax[i].plot(t, [c[f"{key}_cal"] - c[f"{key}_true"] for c in caps], "s", label="calibrated")
        ax[i].set(xlabel=f"true {'azimuth' if key == 'az' else 'elevation'} (deg)",
                  ylabel="error (deg)", title=f"{'Azimuth' if key == 'az' else 'Elevation'} error")
    k = np.arange(len(chan))
    ax[3].bar(k, np.degrees(np.angle(chan)))
    ax[3].set(xlabel="virtual channel", ylabel="phase correction (deg)",
              title="Channel phase correction", xticks=k)
    for a in ax[:3]:
        a.axhline(0, color="k", lw=0.8)
        a.grid(True)
        a.legend()
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    print(f"wrote {png}")


def main():
    global rp
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--radar", default=os.path.join(here, "point_cloud.py"),
                        help="radar script used for capture")
    common.add_argument("--out", default="radar_cal.json")
    common.add_argument("--max-frames", type=int, default=250)
    sub = p.add_subparsers(dest="mode", required=True)

    st = sub.add_parser("static", parents=[common], help="known-position reflector captures")
    st.add_argument("captures", help="CSV: file,background,range_m,az_deg,el_deg")
    st.add_argument("--search", type=float, default=0.4, help="look for the reflector within +/- this many m")

    args = p.parse_args()
    rp = load_radar(args.radar)
    run_static(args)


if __name__ == "__main__":
    main()
