"""Build the C++ kernels with MSVC on Windows and g++ on Linux."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def msvc_environment():
    if shutil.which('cl.exe') and os.environ.get('INCLUDE') and os.environ.get('LIB'):
        return os.environ.copy()
    finder = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if not finder.is_file():
        raise RuntimeError(
            'Install Visual Studio C++ Build Tools, or run in the x64 developer shell'
        )
    pattern = r'VC\Auxiliary\Build\vcvars64.bat'
    locations = subprocess.check_output(
        [str(finder), '-latest', '-products', '*', '-find', pattern], text=True
    )
    script = next((line for line in locations.splitlines() if line.strip()), None)
    if script is None:
        raise RuntimeError(
            'Install Visual Studio C++ Build Tools, or run in the x64 developer shell'
        )
    variables = subprocess.check_output(
        f'cmd.exe /d /c call "{script}" >nul && set', encoding='mbcs', errors='replace'
    )
    return dict(
        line.split('=', 1)
        for line in variables.splitlines()
        if '=' in line and not line.startswith('=')
    )


def build_backend(stem, directory, *, openmp=False):
    root = Path(__file__).resolve().parents[1]
    folder = root / 'build' / directory
    folder.mkdir(parents=True, exist_ok=True)
    source = root / 'native' / f'{stem}.cpp'
    if sys.platform == 'win32':
        env = msvc_environment()
        path = next(value for key, value in env.items() if key.upper() == 'PATH')
        compiler = shutil.which('cl.exe', path=path)
        if not compiler:
            raise RuntimeError('cl.exe was not found in the initialized MSVC environment')
        name, flags = f'{stem}.dll', ['/O2', '/std:c++17', '/LD', '/MT']
        if openmp:
            flags.append('/openmp')
        command = [compiler, *flags, str(source), '/Fe:' + name]
        identity = 'MSVC ' + Path(compiler).parents[3].name
    else:
        compiler = shutil.which('g++')
        if not compiler:
            raise RuntimeError('g++ is required')
        env = os.environ.copy()
        name, flags = f'lib{stem}.so', ['-O3', '-std=c++17', '-fPIC', '-shared']
        if openmp:
            flags.append('-fopenmp')
        command = [compiler, *flags, str(source), '-o', name]
        identity = subprocess.check_output([compiler, '--version'], text=True).splitlines()[0]
    subprocess.run(command, cwd=folder, env=env, check=True)
    # Git archives and checkouts can use different line endings on Windows.
    canonical_source = source.read_bytes().replace(b'\r\n', b'\n')
    record = {
        'compiler': identity,
        'flags': flags,
        'source_sha256': hashlib.sha256(canonical_source).hexdigest(),
        'library_sha256': hashlib.sha256((folder / name).read_bytes()).hexdigest(),
    }
    if stem == 'mi_backend':
        record.update(compiler=str(compiler), compiler_version=identity)
    (folder / 'build.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    kernels = {
        'comp': ('comp_backend', 'comp_native', False),
        'selectors': ('selector_backend', 'selector_native', True),
        'mi': ('mi_backend', 'mi_native', True),
    }
    parser.add_argument('kernel', choices=kernels, help='Native library to compile')
    args = parser.parse_args()
    stem, directory, openmp = kernels[args.kernel]
    build_backend(stem, directory, openmp=openmp)


if __name__ == '__main__':
    main()
