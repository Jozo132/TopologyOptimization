"""Package the single-file managed installer on the current OS; never publish a release."""
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess


def package_setup(root,setup,version,temporary):
    system=platform.system().lower();arch=platform.machine().lower()
    arch={'amd64':'x86_64','arm64':'aarch64'}.get(arch,arch)
    stem=f'Topology-Setup-{version}-{system}-{arch}'
    if system=='darwin':
        app=Path(temporary)/'Topology Setup.app';contents=app/'Contents';(contents/'MacOS').mkdir(parents=True)
        shutil.copy2(setup,contents/'MacOS/topology-setup')
        (contents/'Info.plist').write_bytes(plistlib.dumps({'CFBundleName':'Topology Setup','CFBundleDisplayName':'Topology Setup','CFBundleIdentifier':'org.topologyoptimization.setup','CFBundleExecutable':'topology-setup','CFBundlePackageType':'APPL','CFBundleShortVersionString':version,'CFBundleVersion':version,'NSHighResolutionCapable':True}))
        resources=contents/'Resources';resources.mkdir()
        shutil.copytree(root/'third-party',resources/'third-party');shutil.copyfile(root/'ATTRIBUTION.md',resources/'ATTRIBUTION.md')
        subprocess.run(['codesign','--force','--deep','--sign','-',str(app)],check=True)
        destination=Path(temporary)/f'{stem}.dmg'
        subprocess.run(['hdiutil','create','-volname','Topology Setup','-srcfolder',str(app),'-ov','-format','UDZO',str(destination)],check=True)
        return destination
    destination=Path(temporary)/f'{stem}{".exe" if system=="windows" else ".run"}'
    shutil.copy2(setup,destination)
    if system!='windows':destination.chmod(0o755)
    return destination
