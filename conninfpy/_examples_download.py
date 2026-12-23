"""Verify and install explicitly supplied example archives without overwriting data."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
from typing import Optional, Sequence
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, build_opener
import zipfile

DATASETS = ('abide_1', 'ihb_open_close', 'china_open_close')
# Optional components may be absent from older archives; unknown names stay rejected.
OPTIONAL_COMPONENTS = ('visualization',)
COMPONENTS = DATASETS + OPTIONAL_COMPONENTS
_CHECKSUM = re.compile(r'^([0-9a-f]{64})  (.+)$')
_MAX_MEMBERS = 10000
_MAX_TOTAL = 8 * 1024**3
_MAX_ARCHIVE = 8 * 1024**3


def data_root() -> Path:
    """Dataset installation root; atlas and legacy caches are independent."""
    configured = os.environ.get('CONNINFPY_DATA')
    return Path(configured).expanduser() / 'datasets' if configured else Path.home() / '.cache' / 'conninfpy' / 'data' / 'datasets'


def _path(name: str) -> PurePosixPath:
    if not name or '\\' in name or '\x00' in name or name.startswith('/'):
        raise ValueError(f'Unsafe archive path: {name!r}')
    p = PurePosixPath(name)
    if any(part in ('', '.', '..') for part in name.split('/')) or re.match(r'^[A-Za-z]:', name):
        raise ValueError(f'Unsafe archive path: {name!r}')
    return p


def _sha(stream: object) -> str:
    digest = hashlib.sha256()
    while True:
        block = stream.read(1024 * 1024)  # type: ignore[attr-defined]
        if not block:
            break
        digest.update(block)
    return digest.hexdigest()


def _checksums(contents: bytes) -> dict[str, str]:
    if len(contents) > 4 * 1024 * 1024:
        raise ValueError('Checksum file is too large')
    result: dict[str, str] = {}
    for line in contents.decode('utf-8').splitlines():
        m = _CHECKSUM.fullmatch(line)
        if not m:
            raise ValueError('Invalid SHA256SUMS entry')
        name = m.group(2)
        _path(name)
        if name in result or name == 'SHA256SUMS':
            raise ValueError('Duplicate or recursive checksum entry')
        result[name] = m.group(1)
    if not result:
        raise ValueError('Empty SHA256SUMS')
    return result


def _selected(name: str, selected: set[str]) -> bool:
    return '/' not in name or name.split('/', 1)[0] in selected


def _validate_zip(z: zipfile.ZipFile) -> tuple[dict[str, zipfile.ZipInfo], dict[str, str]]:
    infos = z.infolist()
    if len(infos) > _MAX_MEMBERS or sum(i.file_size for i in infos) > _MAX_TOTAL:
        raise ValueError('Archive exceeds resource limits')
    by_name: dict[str, zipfile.ZipInfo] = {}
    seen: set[str] = set()
    for info in infos:
        name = info.filename
        _path(name)
        key = name.casefold()
        mode = info.external_attr >> 16
        if key in seen or info.is_dir() or info.flag_bits & 1 or (stat.S_IFMT(mode) not in (0, stat.S_IFREG)):
            raise ValueError(f'Unsafe or duplicate archive member: {name!r}')
        seen.add(key)
        by_name[name] = info
    if 'SHA256SUMS' not in by_name or by_name['SHA256SUMS'].file_size > 4 * 1024 * 1024:
        raise ValueError('Missing or oversized SHA256SUMS')
    manifest = z.read('SHA256SUMS')
    checks = _checksums(manifest)
    if set(by_name) != set(checks) | {'SHA256SUMS'}:
        raise ValueError('Archive members do not match SHA256SUMS')
    for name in checks:
        p = _path(name)
        if len(p.parts) > 1 and p.parts[0] not in COMPONENTS:
            raise ValueError(f'Unexpected component: {name!r}')
        with z.open(by_name[name]) as stream:
            if _sha(stream) != checks[name]:
                raise ValueError(f'Checksum mismatch: {name}')
    for dataset in DATASETS:
        if not any(n.startswith(dataset + '/') for n in checks):
            raise ValueError(f'Missing component: {dataset}')
    checks['SHA256SUMS'] = hashlib.sha256(manifest).hexdigest()
    return by_name, checks


def _verify_installed(dest: Path, selected: set[str]) -> None:
    sums = dest / 'SHA256SUMS'
    if sums.is_symlink() or not sums.is_file():
        raise ValueError('Installed SHA256SUMS not found or is a symlink')
    checks = _checksums(sums.read_bytes())
    for name, digest in checks.items():
        if not _selected(name, selected):
            continue
        p = dest / name
        for parent in (p, *p.parents):
            if parent == dest:
                break
            if parent.is_symlink():
                raise ValueError(f'Symlink in destination: {name}')
        if not p.is_file():
            raise ValueError(f'Missing installed file: {name}')
        with p.open('rb') as f:
            if _sha(f) != digest:
                raise ValueError(f'Installed checksum mismatch: {name}')
    for name in selected:
        if not any(n.startswith(name + '/') for n in checks):
            raise ValueError(f'No checksums for component: {name}')


def _components_in(checks: dict[str, str]) -> set[str]:
    """Supported components that actually carry members in a checksum manifest."""
    return {c for c in COMPONENTS if any(n.startswith(c + '/') for n in checks)}


def _installed_components(dest: Path) -> Optional[set[str]]:
    """Components of the installed manifest whose folder is present, or None without a manifest."""
    sums = dest / 'SHA256SUMS'
    if sums.is_symlink() or not sums.is_file():
        return None
    return {c for c in _components_in(_checksums(sums.read_bytes()))
            if (dest / c).is_dir() and not (dest / c).is_symlink()}


def install_archive(archive: Path, dest: Path, selected: Optional[set[str]] = None, verify_only: bool = False) -> None:
    """Verify an archive and install the selected components; None selects all available ones."""
    if selected is not None and (not selected or not selected <= set(COMPONENTS)):
        raise ValueError('Unknown or empty dataset selection')
    with zipfile.ZipFile(archive) as z:
        infos, checks = _validate_zip(z)
        available = _components_in(checks)
        if selected is None:
            selected = available
        missing = sorted(set(selected) - available)
        if missing:
            raise ValueError('Component not present in archive: ' + ', '.join(missing))
        if verify_only:
            return
        if dest.is_symlink():
            raise ValueError('Destination must not be a symlink')
        dest.mkdir(parents=True, exist_ok=True)
        # Never replace an existing component. Exact existing copies are reusable.
        for name in selected:
            p = dest / name
            if p.is_symlink():
                raise ValueError(f'Symlink destination: {name}')
            if p.exists():
                _verify_installed(dest, {name})
        roots = [n for n in infos if '/' not in n]
        for name in roots:
            target = dest / name
            if target.is_symlink():
                raise ValueError(f'Symlink destination: {name}')
            if target.exists():
                with target.open('rb') as f:
                    old = _sha(f)
                with z.open(infos[name]) as f:
                    new = _sha(f)
                if old != new:
                    raise ValueError(f'Existing file differs; refusing overwrite: {name}')
        with tempfile.TemporaryDirectory(prefix='.conninfpy-install-', dir=dest) as tmp:
            stage = Path(tmp)
            for name in infos:
                if not _selected(name, selected):
                    continue
                if '/' in name and (dest / name.split('/', 1)[0]).exists():
                    continue
                p = stage / name
                p.parent.mkdir(parents=True, exist_ok=True)
                with z.open(infos[name]) as src, p.open('xb') as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                with p.open('rb') as src:
                    actual = _sha(src)
                expected = checks.get(name)
                if expected is not None and actual != expected:
                    raise ValueError(f'Checksum changed during extraction: {name}')
            for name in roots:
                staged = stage / name
                if staged.exists() and not (dest / name).exists():
                    os.link(staged, dest / name)  # exclusive creation
            for name in sorted(selected):
                staged = stage / name
                if staged.exists():
                    if (dest / name).exists() or (dest / name).is_symlink():
                        raise ValueError(f'Destination appeared during install: {name}')
                    os.rename(staged, dest / name)
        _verify_installed(dest, selected)


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme.lower() != 'https':
            raise ValueError('Redirect must use HTTPS')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog='conninfpy download-examples', description='Verify or install a user-supplied examples ZIP.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--from-file', type=Path, help='local ZIP archive')
    source.add_argument('--url', help='explicit HTTPS ZIP URL')
    parser.add_argument('--sha256', help='expected SHA-256 (required for HTTPS)')
    parser.add_argument('--accept-download', action='store_true', help='consent to download the given URL')
    parser.add_argument('--dataset', action='append', choices=COMPONENTS, help='component; repeat to select multiple (default: all available in the archive or installation)')
    parser.add_argument('--dest', type=Path, default=data_root(), help='installation directory')
    parser.add_argument('--verify-only', action='store_true', help='verify archive, or installed files if no source is given')
    args = parser.parse_args(argv)
    selected = set(args.dataset) if args.dataset else None
    try:
        if args.url:
            if urlparse(args.url).scheme.lower() != 'https' or not re.fullmatch(r'[0-9a-fA-F]{64}', args.sha256 or ''):
                raise ValueError('HTTPS URL and expected --sha256 are required')
            if not args.accept_download:
                raise ValueError('Pass --accept-download to consent to this download')
            with tempfile.TemporaryDirectory(prefix='conninfpy-download-') as tmp:
                file = Path(tmp) / 'examples.zip'
                with build_opener(_HTTPSRedirect()).open(args.url, timeout=60) as response, file.open('xb') as out:
                    total = 0
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > _MAX_ARCHIVE:
                            raise ValueError('Download exceeds archive size limit')
                        out.write(block)
                with file.open('rb') as f:
                    if _sha(f) != args.sha256.lower():
                        raise ValueError('Archive SHA-256 mismatch')
                install_archive(file, args.dest, selected, args.verify_only)
        elif args.from_file:
            if args.sha256:
                with args.from_file.open('rb') as f:
                    if _sha(f) != args.sha256.lower():
                        raise ValueError('Archive SHA-256 mismatch')
            install_archive(args.from_file, args.dest, selected, args.verify_only)
        elif args.verify_only:
            if args.sha256:
                raise ValueError('--sha256 requires --from-file or --url')
            installed = _installed_components(args.dest)
            if installed is None:
                # No manifest: let _verify_installed report the missing file.
                _verify_installed(args.dest, set(args.dataset or DATASETS))
            elif args.dataset:
                missing = sorted(set(args.dataset) - installed)
                if missing:
                    raise ValueError('Component not installed: ' + ', '.join(missing))
                _verify_installed(args.dest, set(args.dataset))
            else:
                _verify_installed(args.dest, installed)
        else:
            raise ValueError('Supply --from-file or --url (no download URL is configured)')
    except (OSError, ValueError, UnicodeError, zipfile.BadZipFile) as exc:
        print(f'Examples error: {exc}')
        return 1
    print('Examples verified' if args.verify_only else f'Examples verified and installed in {args.dest}')
    return 0
