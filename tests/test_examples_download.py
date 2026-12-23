import hashlib
import os
import stat
import zipfile

import pytest

from conninfpy._examples_download import COMPONENTS, DATASETS, OPTIONAL_COMPONENTS, data_root, install_archive, main


def bundle(path, extra=None, bad_hash=False):
    files = {'README.md': b'example', **{f'{d}/data.txt': d.encode() for d in DATASETS}}
    if extra:
        files.update(extra)
    lines = ''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k, v in files.items())
    if bad_hash:
        lines = lines.replace(hashlib.sha256(b'example').hexdigest(), '0' * 64)
    with zipfile.ZipFile(path, 'w') as z:
        for k, v in files.items():
            z.writestr(k, v)
        z.writestr('SHA256SUMS', lines)
    return path


def test_select_install_reuse_and_verify(tmp_path, monkeypatch):
    monkeypatch.setenv('CONNINFPY_DATA', str(tmp_path / 'root'))
    assert data_root() == tmp_path / 'root' / 'datasets'
    archive = bundle(tmp_path / 'data.zip')
    dest = data_root()
    assert main(['--from-file', str(archive), '--dest', str(dest), '--dataset', DATASETS[0]]) == 0
    assert (dest / DATASETS[0] / 'data.txt').read_text() == DATASETS[0]
    assert not (dest / DATASETS[1]).exists()
    assert main(['--verify-only', '--dest', str(dest), '--dataset', DATASETS[0]]) == 0
    assert main(['--from-file', str(archive), '--dest', str(dest), '--dataset', DATASETS[0]]) == 0
    assert main(['--from-file', str(archive), '--dest', str(dest), '--dataset', DATASETS[1]]) == 0
    (dest / DATASETS[0] / 'data.txt').write_text('modified')
    assert main(['--from-file', str(archive), '--dest', str(dest), '--dataset', DATASETS[0]]) == 1
    assert (dest / DATASETS[0] / 'data.txt').read_text() == 'modified'
    assert main(['--verify-only', '--dest', str(dest), '--dataset', DATASETS[0]]) == 1


def test_verify_installed_after_selective_install(tmp_path, capsys):
    archive = bundle(tmp_path / 'data.zip', {f'{OPTIONAL_COMPONENTS[0]}/data.txt': b'vis'})
    dest = tmp_path / 'dest'
    assert main(['--from-file', str(archive), '--dest', str(dest), '--dataset', OPTIONAL_COMPONENTS[0]]) == 0
    assert main(['--verify-only', '--dest', str(dest)]) == 0
    assert main(['--verify-only', '--dest', str(dest), '--dataset', DATASETS[1]]) == 1
    assert 'Component not installed: ' + DATASETS[1] in capsys.readouterr().out
    assert main(['--from-file', str(archive), '--dest', str(dest)]) == 0
    assert main(['--verify-only', '--dest', str(dest)]) == 0


@pytest.mark.parametrize('bad_name', ['../escape', '/absolute', 'ihb_open_close/../../escape', 'C:/escape', 'ihb_open_close/evil\\file'])
def test_path_traversal_is_rejected_before_extraction(tmp_path, bad_name):
    archive = bundle(tmp_path / 'bad.zip', {bad_name: b'bad'})
    dest = tmp_path / 'target'
    with pytest.raises(ValueError):
        install_archive(archive, dest, set(DATASETS))
    assert not dest.exists()


def test_bad_digest_never_extracts(tmp_path):
    archive = bundle(tmp_path / 'bad.zip', bad_hash=True)
    with pytest.raises(ValueError, match='Checksum mismatch'):
        install_archive(archive, tmp_path / 'target', set(DATASETS))
    assert not (tmp_path / 'target').exists()


def test_symlinks_and_duplicate_members_rejected(tmp_path):
    archive = tmp_path / 'link.zip'
    info = zipfile.ZipInfo('abide_1/link')
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr(info, '../outside')
    with pytest.raises(ValueError, match='Unsafe'):
        install_archive(archive, tmp_path / 'target', set(DATASETS))
    archive = bundle(tmp_path / 'valid.zip')
    (tmp_path / 'target').mkdir()
    os.symlink(tmp_path, tmp_path / 'target' / DATASETS[0])
    with pytest.raises(ValueError, match='Symlink'):
        install_archive(archive, tmp_path / 'target', {DATASETS[0]})


def test_optional_component_is_installed_when_present(tmp_path):
    archive = bundle(tmp_path / 'data.zip', {f'{OPTIONAL_COMPONENTS[0]}/data.txt': b'vis'})
    dest = tmp_path / 'dest'
    assert main(['--from-file', str(archive), '--dest', str(dest)]) == 0
    for name in COMPONENTS:
        assert (dest / name / 'data.txt').is_file()
    assert main(['--verify-only', '--dest', str(dest)]) == 0
    assert main(['--verify-only', '--dest', str(dest), '--dataset', OPTIONAL_COMPONENTS[0]]) == 0


def test_legacy_archive_without_optional_component_still_works(tmp_path):
    archive = bundle(tmp_path / 'legacy.zip')
    dest = tmp_path / 'dest'
    assert main(['--from-file', str(archive), '--dest', str(dest), '--verify-only']) == 0
    assert main(['--from-file', str(archive), '--dest', str(dest)]) == 0
    assert not (dest / OPTIONAL_COMPONENTS[0]).exists()
    assert main(['--verify-only', '--dest', str(dest)]) == 0


def test_explicit_missing_optional_component_reports_clearly(tmp_path, capsys):
    archive = bundle(tmp_path / 'legacy.zip')
    dest = tmp_path / 'dest'
    assert main(['--from-file', str(archive), '--dest', str(dest), '--dataset', OPTIONAL_COMPONENTS[0]]) == 1
    assert 'Component not present in archive: visualization' in capsys.readouterr().out
    assert not dest.exists()
    assert main(['--from-file', str(archive), '--dest', str(dest)]) == 0
    assert main(['--verify-only', '--dest', str(dest), '--dataset', OPTIONAL_COMPONENTS[0]]) == 1
    assert 'Component not installed: visualization' in capsys.readouterr().out


def test_unknown_component_names_stay_rejected(tmp_path):
    archive = bundle(tmp_path / 'data.zip', {'other_component/data.txt': b'x'})
    with pytest.raises(ValueError, match='Unexpected component'):
        install_archive(archive, tmp_path / 'target', None)
    legacy = bundle(tmp_path / 'legacy.zip')
    with pytest.raises(ValueError, match='Unknown or empty dataset selection'):
        install_archive(legacy, tmp_path / 'target', {'other_component'})
    assert not (tmp_path / 'target').exists()


def test_url_requires_https_hash_and_consent_without_network(tmp_path):
    assert main(['--url', 'http://example.org/a.zip', '--sha256', 'a' * 64, '--accept-download']) == 1
    assert main(['--url', 'https://example.org/a.zip', '--accept-download']) == 1
    assert main(['--url', 'https://example.org/a.zip', '--sha256', 'a' * 64]) == 1
    archive = bundle(tmp_path / 'good.zip')
    assert main(['--from-file', str(archive), '--sha256', '0' * 64, '--verify-only']) == 1
    assert main(['--verify-only', '--sha256', '0' * 64, '--dest', str(tmp_path)]) == 1


def test_https_download_has_streaming_size_limit(tmp_path, monkeypatch):
    import io
    from conninfpy import _examples_download as module
    class Opener:
        def open(self, *args, **kwargs):
            return io.BytesIO(b'0123456789')
    monkeypatch.setattr(module, '_MAX_ARCHIVE', 5)
    monkeypatch.setattr(module, 'build_opener', lambda *args: Opener())
    assert main(['--url', 'https://example.org/a.zip', '--sha256', '0' * 64,
                 '--accept-download', '--dest', str(tmp_path / 'dest')]) == 1
    assert not (tmp_path / 'dest').exists()


def test_legacy_paths_remain_until_external_copy_exists(tmp_path, monkeypatch):
    from examples._shared.paths import external_dataset_path
    monkeypatch.setenv('CONNINFPY_DATA', str(tmp_path / 'root'))
    legacy = tmp_path / 'legacy'
    assert external_dataset_path('demo/open_close', legacy) == legacy
    copied = tmp_path / 'root/datasets/demo/open_close'
    copied.mkdir(parents=True)
    assert external_dataset_path('demo/open_close', legacy) == copied
    from examples._shared.paths import results_path
    assert results_path('abide', legacy) == tmp_path / 'root/results/abide'
    assert results_path('open_close', legacy) == tmp_path / 'root/results/open_close'
    assert results_path('simulations', legacy) == tmp_path / 'root/results/simulations'
