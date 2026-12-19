"""Exercise the generator against pristine, public desktop sources."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile

HERE = Path(__file__).resolve().parents[1]
DESKTOP = Path(os.environ.get('JAN_SOURCE', HERE.parents[1] / 'src/jan')).resolve()


def fingerprint(tree):
    digest = hashlib.sha256()
    for path in sorted(p for p in tree.rglob('*') if p.is_file()):
        digest.update(path.relative_to(tree).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.digest()


class DesktopOverlay(unittest.TestCase):
    def check_release(self, tree):
        repo = HERE.parents[1]
        native = tree / 'src-tauri'
        app = json.loads((native / 'tauri.conf.json').read_bytes())
        version = app['version']
        self.assertEqual(version, '0.10.0')
        for package in ('package.json','web-app/package.json'):
            self.assertEqual(json.loads((tree / package).read_bytes())['version'], version)
        cargo = tomllib.loads((native / 'Cargo.toml').read_text(encoding='utf-8'))
        self.assertEqual(cargo['package']['version'], version)
        packages = tomllib.loads((native / 'Cargo.lock').read_text(encoding='utf-8'))['package']
        self.assertEqual([(item['name'],item['version']) for item in packages if item['name'] in ('Jan','strixllama')],
                         [(cargo['package']['name'], version)])
        self.assertEqual(app['mainBinaryName'], 'rulith-inference')
        releases = 'https://github.com/rulith-dev/rulith-inference/releases'
        self.assertEqual(app['plugins']['updater']['endpoints'], [releases + '/latest/download/latest.json'])
        installer = f"{app['productName']}_{version}_x64-setup.exe"
        self.assertEqual(installer, 'Rulith Inference_0.10.0_x64-setup.exe')
        notes = repo / f'docs/releases/v{version}.md'
        intro = notes.read_text(encoding='utf-8').strip().split('\n\n', 1)[0]
        self.assertTrue(intro.startswith(f"{app['productName']} {version} "))
        self.assertLess(len(intro), 320)
        with tempfile.TemporaryDirectory(dir=tree.parent) as scratch:
            asset = Path(scratch) / installer.replace(' ', '-')
            asset.touch()
            asset.with_suffix('.exe.sig').write_text('fixture', encoding='ascii')
            subprocess.run([sys.executable, '-B', str(repo / 'tools/make_update_manifest.py'), str(asset),
                            '--notes', str(notes)], check=True, capture_output=True)
            manifest = json.loads((asset.parent / 'latest.json').read_bytes())
            self.assertEqual((manifest['version'], manifest['notes']), (version, intro))
            for platform in ('windows-x86_64-nsis', 'windows-x86_64'):
                self.assertEqual(manifest['platforms'][platform]['url'],
                                 f'https://gh-proxy.com/{releases}/download/v{version}/{asset.name}')

    def test_clean_apply_and_reapply(self):
        with tempfile.TemporaryDirectory(dir=HERE.parents[1]) as tmp:
            root = Path(tmp)
            archive = root / 'public.zip'
            subprocess.run(['git', '-c', 'safe.directory=' + DESKTOP.as_posix(), '-C', str(DESKTOP),
                            'archive', '--format=zip', '-o', str(archive), 'HEAD'], check=True)
            tree = root / 'desktop'
            with zipfile.ZipFile(archive) as source:
                source.extractall(tree)
            # Also works with the desktop's isolated embedded Python.
            apply = [sys.executable, '-B', '-c',
                     "import runpy,sys; p=sys.argv.pop(1); sys.path.insert(0,p); "
                     "runpy.run_path(p+'/apply.py',run_name='__main__')",
                     str(HERE), str(tree)]
            if not (HERE / 'brain_host.rs').exists():
                apply.append('--web-only')
            subprocess.run(apply, check=True, env={**os.environ, 'PYTHONUTF8': '1'})
            first = fingerprint(tree)
            subprocess.run(apply, check=True)
            self.assertEqual(first, fingerprint(tree))
            for filename in ('package.json','web-app/package.json','src-tauri/tauri.conf.json','src-tauri/Cargo.toml','src-tauri/Cargo.lock'):
                path = tree / filename
                data = path.read_bytes()
                self.assertIn(b'"0.10.0"', data)
                path.write_bytes(data.replace(b'"0.10.0"', b'"0.9.0"', 1))
            subprocess.run(apply, check=True)
            self.assertEqual(first, fingerprint(tree))
            self.check_release(tree)

            native = tree / 'src-tauri'
            web = tree / 'web-app/src'
            transport = (web / 'lib/custom-chat-transport.ts').read_text(encoding='utf-8')
            self.assertIn("['nemochonk', 'muse-glimmer'].includes(useStrixLlamaStatus.getState().status?.architecture", transport)
            self.assertIn("? { reasoning_effort: 'low' } : { enable_thinking: false }", transport)
            for locale in ('en','zh-CN'):
                config = json.loads((web / 'locales' / locale / 'strixllama.json').read_bytes())['config']
                self.assertTrue(config['generation']['thinkingLevel']['max'])
                self.assertIn('reasoning_effort', config['nemo']['thinking'])
                self.assertIn('Mistral 5 Ecosystem Open-Weight License', config['nemo']['card'])
                for term in ('mistralai/NemoChonk-Nano-95B-A7B-Preview', '58.6 GB', '64 GB', 'MXFP4', 'Q8_0', 'BF16', 'LICENSE.md'):
                    self.assertIn(term, config['nemo']['card'])
                for term in ('2,048', '512', '32 GB'):
                    self.assertIn(term, config['glimmer']['card'])
                self.assertIn('Apache 2.0', config['glimmer']['card'])
            self.assertIn("createFileRoute('/brain')", (web / 'routes/brain.tsx').read_text())
            self.assertIn('<Link to="/brain">', (web / 'components/strixllama/Sidebar.tsx').read_text(encoding='utf-8'))
            security = json.loads((native / 'tauri.conf.json').read_bytes())['app']['security']
            self.assertEqual(security['csp']['frame-src'], 'https://brain-ui.rulith.invalid')
            self.assertIn('brain-host', security['capabilities'])
            cap = json.loads((native / 'capabilities/brain-host.json').read_bytes())
            self.assertEqual(cap['windows'], ['main'])
            self.assertTrue(cap['local'])
            self.assertNotIn('remote', cap)
            permission = json.loads((native / 'permissions/brain-host.json').read_bytes())['permission'][0]
            commands = permission['commands']['allow']
            self.assertEqual(set(commands), {'brain_host_' + name for name in (
                'mode', 'setup', 'mount', 'unmount', 'call', 'prepare_update')})
            legacy = json.loads((native / 'permissions/desktop-commands.json').read_bytes())['permission'][0]
            self.assertIn('settings_get', legacy['commands']['allow'])
            self.assertTrue(set(commands).isdisjoint(legacy['commands']['allow']))
            lib = (native / 'src/lib.rs').read_text(encoding='utf-8')
            for cmd in commands:
                self.assertEqual(lib.count(cmd + ','), 1, cmd)
            self.assertIn('request_saved_exit(app, 0)', lib)
            updater = (web / 'services/updater/tauri.ts').read_text(encoding='utf-8')
            self.assertLess(updater.index('await update.download(onProgress)'), updater.index("invoke('brain_host_prepare_update')"))
            self.assertLess(updater.index("invoke('brain_host_prepare_update')"), updater.index('await update.install()'))
            self.assertEqual(updater.count('await installUpdate(update'), 2)
            self.assertIn('if (!IS_WINDOWS) await stopModelServer()',
                          (web / 'hooks/useAppUpdater.ts').read_text(encoding='utf-8'))
            restart = (native / 'src/core/system/commands.rs').read_text(encoding='utf-8')
            self.assertEqual(restart.count('crate::prepare_desktop_exit('), 2)
            hooks = (native / 'windows/strixllama-hooks.nsh').read_text(encoding='utf-8')
            self.assertIn('!macro NSIS_HOOK_PREUNINSTALL', hooks)
            self.assertIn('--prepare-uninstall', hooks)
            self.assertNotIn('Stop-Process', hooks)
            self.assertNotIn('RMDir /r', hooks)

            main, = json.loads((native / 'tauri.windows.conf.json').read_bytes())['app']['windows']
            self.assertFalse(main['create'])
            self.assertLess(lib.index('let tray = setup::setup_tray(app)'), lib.index('WebviewWindowBuilder::from_config(app, config)'))
            self.assertIn('.visible(visible).focused(visible).build()', lib)
            self.assertIn('--disable-background-timer-throttling', main['additionalBrowserArgs'])
            self.assertIn('desktop_tray::show(_app)', lib)
            self.assertLess(lib.index('desktop_tray::hide_on_close(app)'), lib.index('request_saved_exit(app, 0)'))
            self.assertNotIn('hide_on_close', lib[lib.index('if let RunEvent::ExitRequested'):])
            self.assertIn('setup_exit::prepare().is_ok()', lib)
            setup = (native / 'src/core/setup.rs').read_text(encoding='utf-8')
            self.assertEqual(setup.count('TrayIconBuilder::with_id("tray")'), 1)
            self.assertIn('app.default_window_icon()', setup)
            self.assertIn('app.emit_to("main", "rulith-tray-unload"', setup)
            for name in ('desktop_tray.rs', 'setup_exit.rs'):
                self.assertEqual((native / 'src' / name).read_bytes(), (HERE / name).read_bytes())
            general = (web / 'routes/settings/general.tsx').read_text(encoding='utf-8')
            for key in ('closeToTray', 'startInTray'):
                self.assertIn('checked={' + key + '}', general)
                for locale in ('en', 'zh-CN'):
                    self.assertTrue(json.loads((web / 'locales' / locale / 'strixllama.json').read_bytes())['tray'][key])
            # The archive doesn't contain dependencies. Where Jan's packages are
            # installed, run the store round trip without copying them or building.
            if shutil.which('node') and any((p / 'node_modules/zustand').is_dir() for p in (DESKTOP, DESKTOP / 'web-app')):
                subprocess.run(['node', '--test', str(HERE / 'tests/tray.test.mjs')], check=True,
                               env={**os.environ, 'JAN_SOURCE': str(DESKTOP), 'TRAY_TEST_JAN': str(tree)})


if __name__ == '__main__':
    unittest.main()
