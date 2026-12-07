"""Two-body ECI orbit + pinhole + assumed Lambert-sphere radiometry.

All science inputs are linear raw DN. Display PNGs are separate and clipped.
Dependencies: numpy, Pillow. No external orbit or rendering package needed.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import hashlib
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MU = 3.986004418e14  # chosen Earth two-body gravitational parameter, m^3/s^2
RE = 6378137.0  # spherical-Earth occultation radius, m (not an ellipsoid)
AU = 149597870700.0
HPLANCK = 6.62607015e-34
CLIGHT = 299792458.0
SEED = 20261103
UNITS = dict(width='pixel', height='pixel', pixel_pitch_m='m', focal_length_m='m',
    aperture_diameter_m='m', exposure_s='s', quantum_efficiency='1', transmission='1',
    effective_wavelength_m='m', read_noise_e_rms='electron_rms', dark_current_e_per_pixel_s='electron/pixel/s',
    gain_e_per_dn='electron/DN', bias_dn='DN', adc_bits='bit', full_well_e='electron', psf_sigma_px='pixel')


def unit(v):
    return np.asarray(v) / np.linalg.norm(v, axis=-1, keepdims=True)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])


def kepler(elements, t):
    """Elliptic orbital elements [a_m,e,i,RAAN,argperi,M0], radians, SI."""
    a, e, inc, node, peri, m0 = elements
    m = (m0 + np.sqrt(MU / a**3) * t + np.pi) % (2 * np.pi) - np.pi
    eccentric = m
    for _ in range(15):
        delta = (eccentric - e * np.sin(eccentric) - m) / (1 - e * np.cos(eccentric))
        eccentric -= delta
        if abs(delta) < 1e-14:
            break
    ce, se = np.cos(eccentric), np.sin(eccentric)
    q = np.sqrt(1 - e*e)
    pos = a * np.array([ce-e, q*se, 0.])
    vel = np.sqrt(MU/a) / (1-e*ce) * np.array([-se, q*ce, 0.])
    rotation = rz(node) @ rx(inc) @ rz(peri)
    return rotation @ pos, rotation @ vel


def rtn(elements, t):
    pos, vel = kepler(elements, t)
    radial = unit(pos)
    normal = unit(np.cross(pos, vel))
    transverse = np.cross(normal, radial)
    return np.column_stack([radial, transverse, normal])


def earth_blocks(start, end):
    """Finite segment intersects spherical Earth, including Sun-target rays."""
    d = np.asarray(end) - np.asarray(start)
    frac = np.clip(-np.dot(start, d) / np.dot(d, d), 0., 1.)
    return bool(np.linalg.norm(start + frac * d) <= RE)


def camera_rotation(reference, boresight_rtn, t, cam):
    basis = rtn(reference, t)
    z = unit(basis @ boresight_rtn)
    up = basis[:, 0]
    x = unit(np.cross(z, up))
    y = np.cross(z, x)
    r = np.vstack([x, y, z])
    phase = 0.7 if cam == 'A' else 2.1
    # Prescribed attitude kinematics. No claim of attitude-control dynamics.
    perturb = rz(1e-4*np.sin(.17*t+phase)) @ ry(1.5e-4*np.sin(.31*t+phase)) @ rx(1e-4*np.cos(.23*t+phase))
    return perturb @ r


def intrinsic(c):
    f = c['focal_length_m'] / c['pixel_pitch_m']
    return np.array([[f, 0., (c['width']-1)/2], [0., f, (c['height']-1)/2], [0., 0., 1.]])


def project(positions, center, rotation, k):
    q = (rotation @ (positions - center).T).T
    h = (k @ q.T).T
    return h[:, :2] / h[:, 2:], q[:, 2]


def phase_lambert(alpha):
    return np.maximum(0., (np.sin(alpha) + (np.pi-alpha)*np.cos(alpha))/np.pi)


def photoelectrons(distance, alpha, radius, albedo, irradiance, camera):
    """Geometric albedo, not surface reflectance. Effective-band approximation."""
    aperture = np.pi * camera['aperture_diameter_m']**2 / 4
    received_w = irradiance * albedo * (radius/distance)**2 * phase_lambert(alpha) * aperture
    return received_w * camera['transmission'] * camera['quantum_efficiency'] * camera['exposure_s'] * camera['effective_wavelength_m'] / (HPLANCK*CLIGHT)


def ndtr(vals):
    return np.array([.5*(1+math.erf(float(x)/math.sqrt(2))) for x in vals])


def add_psf(image, u, v, total, sigma):
    h, w = image.shape
    reach = int(np.ceil(6*sigma))
    if not np.isfinite(u+v) or u < -reach or v < -reach or u > w+reach or v > h+reach:
        return 0.
    xx = np.arange(max(0, int(np.floor(u))-reach), min(w, int(np.floor(u))+reach+1))
    yy = np.arange(max(0, int(np.floor(v))-reach), min(h, int(np.floor(v))+reach+1))
    px = ndtr((xx+.5-u)/sigma) - ndtr((xx-.5-u)/sigma)
    py = ndtr((yy+.5-v)/sigma) - ndtr((yy-.5-v)/sigma)
    stamp = total * np.outer(py, px)
    image[np.ix_(yy, xx)] += stamp
    return float(stamp.sum())


def sample_sensor(expected_e, c, rng):
    charge = np.minimum(rng.poisson(expected_e), c['full_well_e'])
    noisy_e = charge + rng.normal(0, c['read_noise_e_rms'], expected_e.shape)
    raw = np.rint(noisy_e / c['gain_e_per_dn'] + c['bias_dn'])
    return np.clip(raw, 0, 2**c['adc_bits']-1).astype(np.uint16)


def default_camera():
    # Representative hypothetical camera, not a reproduction of any product.
    width, pitch = 512, 13e-6
    return dict(width=width, height=512, pixel_pitch_m=pitch,
        focal_length_m=width*pitch/(2*np.tan(np.deg2rad(20.)/2)),
        aperture_diameter_m=.008, exposure_s=.050, quantum_efficiency=.60,
        transmission=.70, effective_wavelength_m=550e-9, read_noise_e_rms=3.,
        dark_current_e_per_pixel_s=.5, gain_e_per_dn=1., bias_dn=100.,
        adc_bits=16, full_well_e=30000., psf_sigma_px=.9)


def validate_camera(c):
    for key in default_camera():
        if key not in c or not isinstance(c[key], (int, float)) or not np.isfinite(c[key]):
            raise ValueError(f'Missing or nonfinite camera parameter: {key}')
    for key in ['width', 'height', 'adc_bits']:
        if c[key] != int(c[key]):
            raise ValueError(f'{key} must be integer')
        c[key] = int(c[key])
    if not (32 <= c['width'] <= 4096 and 32 <= c['height'] <= 4096 and 8 <= c['adc_bits'] <= 16):
        raise ValueError('Unsupported image dimensions or ADC bit depth')
    nonnegative = {'bias_dn', 'dark_current_e_per_pixel_s', 'read_noise_e_rms'}
    for key, value in c.items():
        if key in default_camera() and (value < 0 if key in nonnegative else value <= 0):
            raise ValueError(f'Invalid camera parameter: {key}')
    if c['quantum_efficiency'] > 1 or c['transmission'] > 1 or c['bias_dn'] >= 2**c['adc_bits']:
        raise ValueError('QE, transmission, or bias outside valid bounds')


def load_device(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if payload.get('status') != 'device_parameterized' or not payload.get('device_model'):
        raise ValueError('Device template is incomplete: status and device_model are required')
    result = {}
    for key in default_camera():
        entry = payload.get('parameters', {}).get(key, {})
        if entry.get('value') is None or not entry.get('source') or entry.get('unit') != UNITS[key]:
            raise ValueError(f'Device parameter needs value, unit and source: {key}')
        result[key] = entry['value']
    validate_camera(result)
    return result, payload


def build_scene(weak=False):
    rng = np.random.default_rng(SEED + (100 if weak else 0))
    ref = np.array([RE+600000., .001, np.deg2rad(51.6), np.deg2rad(20), np.deg2rad(30), .2])
    cams = {}
    for name, sign in [('A', -1), ('B', 1)]:
        cams[name] = ref.copy()
        cams[name][2] += sign * (2e-5 if weak else 3e-4)
    targets = []
    for j in range(8):
        el = ref.copy()
        el[0] += rng.uniform(-80 if weak else -1000, 80 if weak else 1000)
        el[1] += rng.uniform(-1e-6 if weak else -6e-5, 1e-6 if weak else 6e-5)
        el[2] += rng.uniform(-2e-5 if weak else -2e-4, 2e-5 if weak else 2e-4)
        el[5] += ((60000+(j-3.5)*120) if weak else rng.uniform(48000, 82000)) / ref[0]
        targets.append(el)
    targets = np.array(targets)
    centroid0 = np.mean([kepler(el, 0)[0] for el in targets], axis=0)
    bore = {cam: unit(rtn(ref, 0).T @ (centroid0-kepler(el, 0)[0])) for cam, el in cams.items()}
    # Chosen illumination geometry, not a real-date solar ephemeris.
    sun = AU * unit(rtn(ref, 0) @ np.array([.5, -1., .2]))
    return dict(reference=ref, cameras=cams, targets=targets, boresight=bore, sun=sun,
        radius_m=np.full(8, .5), geometric_albedo=np.full(8, .2),
        solar_band_irradiance_W_m2_at_1au=400., background_e_per_pixel_s=20.)


def instant(scene, cam, time, c):
    pos = np.array([kepler(el, time)[0] for el in scene['targets']])
    center, velocity = kepler(scene['cameras'][cam], time)
    rotation = camera_rotation(scene['reference'], scene['boresight'][cam], time, cam)
    uv, z = project(pos, center, rotation, intrinsic(c))
    distance = np.linalg.norm(pos-center, axis=1)
    tosun = scene['sun']-pos
    alpha = np.arccos(np.clip(np.sum(unit(tosun)*unit(center-pos), axis=1), -1, 1))
    sunlit = np.array([not earth_blocks(p, scene['sun']) for p in pos])
    clear = np.array([not earth_blocks(center, p) for p in pos])
    irradiance = scene['solar_band_irradiance_W_m2_at_1au'] * (AU/np.linalg.norm(tosun, axis=1))**2
    electrons = photoelectrons(distance, alpha, scene['radius_m'], scene['geometric_albedo'], irradiance, c)
    electrons *= sunlit * clear * (z > 0)
    in_fov = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < c['width']) & (uv[:, 1] >= 0) & (uv[:, 1] < c['height'])
    return dict(position=pos, center=center, velocity=velocity, rotation=rotation, uv=uv,
        distance=distance, phase=alpha, sunlit=sunlit, clear=clear, in_fov=in_fov, electrons=electrons)


def gaussian_nodes(c, count=5):
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return nodes * c['exposure_s']/2, weights/2


def expected_frame(scene, cam, time, c, count=5):
    image = np.full((c['height'], c['width']),
        (scene['background_e_per_pixel_s'] + c['dark_current_e_per_pixel_s'])*c['exposure_s'])
    totals = np.zeros(8)
    for offset, weight in zip(*gaussian_nodes(c, count)):
        it = instant(scene, cam, time+offset, c)
        totals += it['electrons'] * weight
        for uv, flux in zip(it['uv'], it['electrons']):
            add_psf(image, *uv, flux*weight, c['psf_sigma_px'])
    return image, totals


def generate(output, camera, frames=60, step_s=1., provenance=None):
    validate_camera(camera)
    if frames < 2 or step_s <= 0 or camera['exposure_s'] >= step_s:
        raise ValueError('Need >=2 frames and exposure shorter than sample interval')
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    output.mkdir(parents=True)
    run_type = 'device_parameterized_synthetic' if provenance else 'assumed_parameters'
    save_json(output/'run.json', {'run_type': run_type, 'seed': SEED, 'frames': frames,
        'step_s': step_s, 'frame': 'Earth-centered inertial Cartesian, SI; synthetic epoch t=0',
        'orbit_model': 'Earth point mass, independent elliptic Kepler propagation',
        'mu_m3_s2': MU, 'earth_sphere_radius_m': RE,
        'illumination': 'chosen fixed Sun position at 1 AU; not a calendar-date ephemeris',
        'target_model': 'unresolved uniform Lambert spheres; identical radius 0.5 m and geometric albedo 0.2',
        'no_background_stars': 'target-only observation benchmark by task assumption; not a full raw star-tracker sky',
        'device_provenance': provenance, 'software': {'python': sys.version, 'numpy': np.__version__}})
    reports, thumbnails = [], []
    for idx, name in enumerate(['diverse_geometry', 'short_exposure', 'weak_geometry']):
        scene = build_scene(weak=name == 'weak_geometry')
        c = camera.copy()
        if name == 'short_exposure':
            c['exposure_s'] /= 10
        folder = output / name
        truth = folder / 'evaluation_only'
        truth.mkdir(parents=True)
        public = folder / 'algorithm_input'
        k = intrinsic(c)
        save_json(public/'camera.json', {'K': k.tolist(), 'width': c['width'], 'height': c['height'],
            'distortion': [0., 0., 0., 0., 0.], 'exposure_s': c['exposure_s'],
            'pixel_convention': 'zero-based centers, u right, v down, camera +z forward',
            'gain_e_per_dn': c['gain_e_per_dn'], 'bias_dn': c['bias_dn'], 'adc_bits': c['adc_bits'],
            'time_convention': 'synchronized exposure midpoints, seconds since synthetic epoch',
            'no_position_attitude_or_identity_truth': True})
        save_json(truth/'physical_parameters.json', {'camera': c, 'run_type': run_type,
            'target_radius_m': scene['radius_m'].tolist(), 'geometric_albedo': scene['geometric_albedo'].tolist(),
            'solar_position_eci_m': scene['sun'].tolist(), 'band_irradiance_W_m2_at_1au': 400.,
            'background_e_per_pixel_s': scene['background_e_per_pixel_s'],
            'reference_elements': scene['reference'].tolist(), 'boresight_in_reference_RTN': {key: value.tolist() for key,value in scene['boresight'].items()},
            'attitude': 'prescribed reference-RTN tracking with small smooth rotations; no rigid-body dynamics',
            'short_exposure_note': 'controlled 10x exposure reduction; not an independently measured operating point' if name == 'short_exposure' else None})
        state = {'time_s': np.arange(frames)*step_s, 'target_elements': scene['targets'],
                 'reference_elements': scene['reference'], 'sun_eci_m': scene['sun']}
        rows, mappings, hashes = [], [], {}
        for cam in ['A', 'B']:
            rng = np.random.default_rng(SEED+idx*10+(0 if cam == 'A' else 1))
            labels = rng.permutation(8)+(101 if cam == 'A' else 201)
            mappings.extend([dict(camera=cam, local_truth_track_id=int(labels[j]), target_id=j+1) for j in range(8)])
            rawdir, viewdir = public/cam, folder/'view_8bit'/cam
            rawdir.mkdir(parents=True)
            viewdir.mkdir(parents=True)
            pos_all, vel_all, rot_all, timestamps = [], [], [], []
            for n, t in enumerate(state['time_s']):
                it = instant(scene, cam, t, c)
                expected, flux = expected_frame(scene, cam, t, c)
                raw = sample_sensor(expected, c, rng)
                p = rawdir/f'{n:04d}.png'
                Image.fromarray(raw).save(p)
                hashes[str(p.relative_to(folder)).replace('\\','/')] = hashlib.sha256(p.read_bytes()).hexdigest()
                # Same fixed display mapping across all scenes and frames; never normalize per frame.
                display = np.clip((raw.astype(float)-c['bias_dn'])*.5, 0, 255).astype(np.uint8)
                Image.fromarray(display).save(viewdir/p.name)
                if n == 0:
                    thumbnails.append((name, cam, Image.fromarray(display)))
                for j in range(8):
                    rows.append(dict(camera=cam, frame=n, time_s=float(t), target_id=j+1,
                        local_truth_track_id=int(labels[j]), u_px=float(it['uv'][j,0]), v_px=float(it['uv'][j,1]),
                        range_m=float(it['distance'][j]), phase_angle_rad=float(it['phase'][j]),
                        center_in_fov=int(it['in_fov'][j]), sunlit=int(it['sunlit'][j]), earth_clear=int(it['clear'][j]),
                        expected_electrons_before_sensor_crop=float(flux[j])))
                pos_all.append(it['center']); vel_all.append(it['velocity']); rot_all.append(it['rotation'])
                timestamps.append(dict(frame=n, exposure_midpoint_s=float(t), exposure_s=c['exposure_s'], filename=p.name))
            save_csv(rawdir/'timestamps.csv', timestamps)
            state[cam+'_position_eci_m'] = np.array(pos_all)
            state[cam+'_velocity_eci_m_s'] = np.array(vel_all)
            state[cam+'_R_eci_to_camera'] = np.array(rot_all)
            state[cam+'_elements'] = scene['cameras'][cam]
        target_states = [[kepler(el, t) for el in scene['targets']] for t in state['time_s']]
        state['target_position_eci_m'] = np.array([[x[0] for x in row] for row in target_states])
        state['target_velocity_eci_m_s'] = np.array([[x[1] for x in row] for row in target_states])
        np.savez_compressed(truth/'states.npz', **state)
        save_csv(truth/'observations.csv', rows)
        save_csv(truth/'identity_mapping.csv', mappings)
        save_json(truth/'image_sha256.json', hashes)
        baseline = np.linalg.norm(state['A_position_eci_m']-state['B_position_eci_m'], axis=1)
        report = dict(scene=name, images=2*frames, baseline_m_minmax=[float(baseline.min()),float(baseline.max())],
            range_m_minmax=[min(r['range_m'] for r in rows),max(r['range_m'] for r in rows)],
            source_e_minmax=[min(r['expected_electrons_before_sensor_crop'] for r in rows),max(r['expected_electrons_before_sensor_crop'] for r in rows)],
            fov_horizontal_deg=float(np.rad2deg(2*np.arctan(c['width']/(2*k[0,0])))),
            visible_observations=sum(r['center_in_fov']*r['sunlit']*r['earth_clear'] for r in rows), observation_rows=len(rows))
        reports.append(report)
        print(json.dumps(report), flush=True)
    make_preview(output, thumbnails)
    save_json(output/'generation_summary.json', reports)
    return reports


def make_preview(output, thumbnails):
    sheet = Image.new('RGB', (1050, 780), '#14212f')
    draw = ImageDraw.Draw(sheet)
    fontpath = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(fontpath), 19) if fontpath.exists() else ImageFont.load_default()
    for n, (name, cam, im) in enumerate(thumbnails):
        col, row = n//2, n%2
        x, y = col*350+5, row*365+45
        draw.text((x,y-28), f'{name} / {cam}', fill='white', font=font)
        sheet.paste(im.resize((340,340), Image.Resampling.NEAREST).convert('RGB'), (x,y))
    draw.text((8,751), 'Two-body ECI geometry | assumed optical parameters | fixed display stretch', font=font, fill='#9bd5da')
    sheet.save(output/'preview.png')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'data_assumed')
    parser.add_argument('--device-config', type=Path)
    parser.add_argument('--camera-config', type=Path, help='Assumed camera parameter JSON')
    parser.add_argument('--frames', type=int, default=60)
    parser.add_argument('--step-s', type=float, default=1.)
    args = parser.parse_args()
    if args.camera_config and args.device_config:
        parser.error('Choose either assumed camera config or device config')
    camera, provenance = default_camera(), None
    if args.camera_config:
        camera = json.loads(args.camera_config.read_text(encoding='utf-8-sig'))
    if args.device_config:
        camera, provenance = load_device(args.device_config)
    generate(args.output, camera, args.frames, args.step_s, provenance)


if __name__ == '__main__':
    main()
