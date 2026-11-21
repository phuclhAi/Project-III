"""Collect IR Lab results from an authorized ADB device; no device identifiers saved."""
from pathlib import Path
import argparse
import csv
import datetime
import io
import json
import os
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = 'vn.edu.ir.lab'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--serial', required=True, help='ADB transport, e.g. the wireless IP:port')
    parser.add_argument('--label', default='galaxy-a31')
    parser.add_argument('--screenshot', action='store_true', help='Capture only if IR Lab has window focus')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.label):
        parser.error('Label may contain only letters, digits, underscore and hyphen')
    os.environ['ANDROID_USER_HOME'] = str(ROOT / '.tools/android-user')
    base = [str(ROOT / '.tools/android-sdk/platform-tools/adb.exe'), '-s', args.serial]
    def adb(*command):
        return subprocess.run(base + list(command), capture_output=True, timeout=30)
    out = ROOT / 'artifacts/device-tests' / args.label
    out.mkdir(parents=True, exist_ok=True)
    result = adb('exec-out', 'run-as', PACKAGE, 'cat', 'files/benchmark.csv')
    if not result.stdout.startswith(b'timestamp_ms,'):
        print('No completed benchmark CSV yet.')
        return
    rows = list(csv.DictReader(io.StringIO(result.stdout.decode('utf-8'))))
    (out / 'benchmark.csv').write_bytes(result.stdout)
    metrics = []
    for row in rows:
        times = [float(row[f'run{i}_ms']) for i in (1, 2, 3)]
        if not all(value > 0 for value in times):
            raise ValueError('Invalid timing row')
        parity = re.search(r'Golden MAE=([0-9.eE+-]+), max=([0-9.eE+-]+), (PASS|FAIL)', row['parity'])
        mae, maximum = (float(parity[1]), float(parity[2])) if parity else (None, None)
        expected_path = ROOT / 'research/reports' / (Path(row['model']).name.removesuffix('.tflite') + '.json')
        expected = json.loads(expected_path.read_text(encoding='utf-8')) if expected_path.exists() else {}
        hash_matches = row['sha256'] == expected.get('tflite_sha256')
        metrics.append({
            'timestamp_ms': int(row['timestamp_ms']), 'model': row['model'], 'sha256': row['sha256'],
            'prompt': row['parity'].split('Golden MAE=')[0].strip() if 'Prompt=' in row['parity'] else None,
            'known_validated_model_hash_matches': hash_matches,
            'input_size': int(row['input_size']), 'threads': int(row['threads']),
            'inference_ms': times, 'mean_inference_ms': sum(times) / len(times),
            'min_inference_ms': min(times), 'app_pss_kb_at_report': int(row['app_pss_kb']),
            'golden_mae_rounded': mae, 'golden_max_abs_error_rounded': maximum,
            'golden_parity_passed': bool(parity and parity[3] == 'PASS' and mae <= 0.0005 and maximum <= 0.002 and hash_matches),
        })
    properties = {}
    for prop in ('ro.product.manufacturer', 'ro.product.model', 'ro.build.version.release', 'ro.build.version.sdk', 'ro.product.cpu.abilist'):
        properties[prop] = adb('shell', 'getprop', prop).stdout.decode().strip()
    power = adb('shell', 'dumpsys', 'power').stdout.decode('utf-8', errors='replace')
    wake = re.search(r'mWakefulness=(\w+)', power)
    windows = adb('shell', 'dumpsys', 'window').stdout.decode('utf-8', errors='replace')
    focus = next((line for line in windows.splitlines() if 'mCurrentFocus=' in line), '')
    foreground = PACKAGE in focus
    pid = adb('shell', 'pidof', PACKAGE).stdout.decode().strip().split()
    if pid:
        logs = adb('logcat', '-d', '--pid', pid[0], '-v', 'threadtime', '-s', 'IRLab:I', 'AndroidRuntime:E')
        (out / 'app-logcat.txt').write_bytes(logs.stdout)
    image = adb('exec-out', 'run-as', PACKAGE, 'cat', 'files/last-output.png').stdout
    if image.startswith(b'\x89PNG\r\n\x1a\n'):
        (out / 'last-output.png').write_bytes(image)
    screenshot_saved = False
    if args.screenshot and foreground:
        shot = adb('exec-out', 'screencap', '-p').stdout
        if shot.startswith(b'\x89PNG\r\n\x1a\n'):
            (out / 'screen.png').write_bytes(shot)
            screenshot_saved = True
    report = {
        'collected_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(),
        'device': properties, 'wakefulness_at_collection': wake[1] if wake else 'unknown',
        'app_has_window_focus_at_collection': foreground, 'screenshot_saved': screenshot_saved,
        'measurement_scope': 'CPU, 1 warmup and 3 timed inferences; excludes loading/preprocessing; one deterministic RGB golden input; PSS is whole app, not peak memory; parity values rounded by app',
        'runs': metrics,
    }
    (out / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
