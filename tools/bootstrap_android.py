"""Install a project-local Android toolchain; no system PATH changes."""
from pathlib import Path
import hashlib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / '.tools'

def download(url, filename, expected=None):
    target = TOOLS / 'downloads' / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        print('Downloading', url, flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, target.open('wb') as out:
            while data := response.read(1024 * 1024):
                out.write(data)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if expected and digest != expected:
        raise RuntimeError(f'Checksum mismatch for {target}: {digest}')
    print(filename, 'sha256', digest, flush=True)
    return target

def extract(archive, target, strip_prefix=''):
    target = target.resolve()
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            if strip_prefix and not entry.filename.startswith(strip_prefix):
                continue
            rel = entry.filename[len(strip_prefix):]
            dest = (target / rel).resolve()
            if not dest.is_relative_to(target):
                raise ValueError('Unsafe zip path')
            if entry.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(entry))

if __name__ == '__main__':
    sdk = TOOLS / 'android-sdk'
    if not (sdk / 'cmdline-tools/latest/bin/sdkmanager.bat').exists():
        archive = download(
            'https://dl.google.com/android/repository/commandlinetools-win-15859902_latest.zip',
            'commandlinetools-win-15859902_latest.zip',
            '90ae805d20434428bffcb699c290860f19bb5f66a67e6b330067e3de801fb04a')
        extract(archive, sdk / 'cmdline-tools/latest', 'cmdline-tools/')
    if not (TOOLS / 'gradle-8.10.2/bin/gradle.bat').exists():
        sha = urllib.request.urlopen(
            'https://downloads.gradle.org/distributions/gradle-8.10.2-bin.zip.sha256',
            timeout=30).read().decode().strip()
        archive = download('https://downloads.gradle.org/distributions/gradle-8.10.2-bin.zip',
                           'gradle-8.10.2-bin.zip', sha)
        extract(archive, TOOLS)
    print('Toolchain downloaded. Run tools/setup_android.ps1 next.', flush=True)
