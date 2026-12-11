"""Fetch inspectable upstream references at pinned commits. Never executes their code."""
import argparse,hashlib,json,subprocess
from pathlib import Path

def git(path,*args):
    return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',default='upstream')
    args=p.parse_args()
    manifest=json.loads(Path(__file__).with_name('upstream_sources.json').read_text())
    root=Path(args.destination).resolve();root.mkdir(parents=True,exist_ok=True)
    for name,r in manifest['repositories'].items():
        dest=root/name
        if not dest.exists():
            subprocess.run(['git','clone',r['url'],str(dest)],check=True)
        elif git(dest,'remote','get-url','origin').removesuffix('.git')!=r['url'].removesuffix('.git'):
            raise SystemExit(f'Unexpected remote in {dest}')
        if git(dest,'status','--porcelain'):
            raise SystemExit(f'Refusing to change modified worktree {dest}')
        subprocess.run(['git','-C',str(dest),'fetch','origin',r['commit']],check=True)
        subprocess.run(['git','-C',str(dest),'checkout','--detach',r['commit']],check=True)
        if git(dest,'rev-parse','HEAD')!=r['commit']:raise RuntimeError('Commit mismatch')
        for file,expected in r['inspected_files_sha256'].items():
            if hashlib.sha256((dest/file).read_bytes()).hexdigest()!=expected:
                raise RuntimeError(f'Source mismatch: {name}/{file}')
        print(name,r['commit'],'verified; follow its README and license for native experiments')

if __name__=='__main__':main()
