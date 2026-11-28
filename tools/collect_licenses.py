"""Collect licence texts for the active native workspace dependencies without changing vendor source."""
import json
from pathlib import Path
import shutil
import re
import subprocess


def collect(root):
    details=subprocess.check_output(['rustc','-vV'],text=True)
    triple=next(line.split(': ',1)[1] for line in details.splitlines() if line.startswith('host: '))
    graph=json.loads(subprocess.check_output(['cargo','metadata','--locked','--format-version','1','--filter-platform',triple],cwd=root,text=True))
    nodes={n['id']:n for n in graph['resolve']['nodes']}
    seen=set();todo=list(graph['workspace_members'])
    while todo:
        key=todo.pop()
        if key in seen:continue
        seen.add(key);todo.extend(d['pkg'] for d in nodes[key]['deps'])
    rows=[];bundled=[]
    for package in graph['packages']:
        if package['id'] not in seen or package['source'] is None:continue
        licence=package.get('license') or 'See licence file'
        apache_only=False
        if re.search(r'\b(?:A?GPL|LGPL)(?:-|\b)',licence):
            if ' OR ' in licence and 'Apache-2.0' in licence:apache_only=True
            else:raise ValueError(f'Unexpected copyleft dependency: {package["name"]} {licence}')
        folder=Path(package['manifest_path']).parent
        files=[p for p in folder.iterdir() if p.is_file() and p.name.upper().startswith(('LICENSE','COPYING','NOTICE','UNLICENSE','OFL'))]
        if apache_only:files=[p for p in files if 'APACHE' in p.name.upper()]
        if package.get('license_file') and not apache_only:files.append(folder/package['license_file'])
        # Font packages carry additional font-specific notices in their data tree.
        if 'font' in package['name']:
            files.extend(p for p in folder.rglob('*') if p.is_file() and (p.name.upper().startswith(('LICENSE','COPYING','OFL','UFL')) or p.suffix=='.txt'))
        destination=root/'third-party/rust'/f'{package["name"]}-{package["version"]}'
        destination.mkdir(parents=True,exist_ok=True)
        if not files:
            if 'Apache-2.0' not in licence:raise ValueError(f'No licence text found for {package["name"]}')
            # Some crates omit licence texts from their published archive. Select the
            # declared Apache alternative and ship the full standard text and attribution.
            shutil.copyfile(root/'LICENSE-APACHE',destination/'LICENSE-APACHE')
            (destination/'UPSTREAM.txt').write_text(f"{package['name']} {package['version']}\nDeclared licence: {licence}\nDistributed under Apache-2.0.\nSource: {package.get('repository') or package['source']}\n")
        for path in set(files):
            if not path.is_file():raise ValueError(f'Missing licence: {path}')
            name=path.relative_to(folder).as_posix().replace('/','__')
            shutil.copyfile(path,destination/name)
        bundled.append(f"\n{'='*72}\n{package['name']} {package['version']}\nDeclared licence: {licence}\n")
        for notice in sorted(destination.iterdir()):
            if notice.is_file():
                raw=notice.read_bytes()
                try:text=raw.decode('utf-8')
                except UnicodeDecodeError:text=raw.decode('latin-1')
                bundled.append(f"\n--- {notice.name} ---\n{text}\n")
        rows.append(f'| {package["name"]} | {package["version"]} | {"Apache-2.0 (selected alternative)" if apache_only else licence} |')
    (root/'third-party/rust/INDEX.md').write_text('# Dependency licences\n\nActive native workspace (plugin, GPU worker and setup); the Wasm plugin links a subset.\n\n| Crate | Version | Licence |\n| --- | --- | --- |\n'+'\n'.join(sorted(rows))+'\n')

    (root/'third-party/RUST-LICENSES.txt').write_text('Rust dependency notices\n'+''.join(bundled),encoding='utf-8')

if __name__=='__main__':collect(Path(__file__).resolve().parents[1])
