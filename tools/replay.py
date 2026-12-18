"""Recompute the archived analyses using a separately installed PFSS-Torch.

Only run with a trusted research tree. It supplies the original Python analyses.
No research package path is appended. Staging never writes to the archive.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

import torch
import pfss_torch as pf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('research', type=Path)
    ap.add_argument('gong', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('task', choices=['height', 'spatial', 'joint', 'comparison', 'radial',
                                     'isotropic', 'direct', 'refine', 'endpoints', 'local', 'controls'])
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("The manuscript recipes need assertions enabled")
    root, gong, out = [p.resolve() for p in (args.research, args.gong, args.out)]
    if out.is_relative_to(root/'manuscript') or out.is_relative_to(gong):
        raise ValueError("Choose a separate output directory outside the reference and GONG trees")
    if Path(pf.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Install the standalone wheel and run Python with -I")
    torch.set_num_threads(4)
    print(pf.__version__, pf.__file__, flush=True)
    arc = root/'manuscript/analysis'
    manifest = arc/'inputs/archive.json'
    entries = json.loads(manifest.read_text())
    if len(entries)!=60 or len({a['cr'] for a in entries})!=60:
        raise ValueError("Expected 60 rotations")
    for row in entries:
        if hashlib.sha256((gong/row['file']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(row['cr'])
    os.environ['GONG_DIR'] = str(gong)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as folder:
        base = Path(folder)
        tmp = base/'manuscript/analysis'
        for d in ('inputs','spatial','joint'):
            (tmp/d).mkdir(parents=True)
        for d in ['results','.cache','scripts/comparison']:
            (base/d).mkdir(parents=True)
        shutil.copy(root/'scripts/common.py',base/'scripts')
        (base/'scripts/__init__.py').touch()
        for d in [tmp/'inputs',base/'results']:
            shutil.copy(manifest,d)
        sys.path.insert(0,str(base))
        os.chdir(base)

        def run(src, dst):
            path = shutil.copy(src,dst)
            sys.argv = [str(path)]
            runpy.run_path(str(path),run_name='__main__')

        try:
            if args.task=='controls':
                run(root/'scripts/phase6/study.py',base/'scripts')
                for name in ('flux.csv','cr2301_heights.csv','archive_heights.csv'):
                    shutil.copy(base/'results/phase6'/name,out)
            elif args.task=='direct':
                dest=tmp/'spatial'
                sys.path.insert(0,str(dest))
                shutil.copy(arc/'spatial/experiment.py',dest)
                shutil.copy(out.parent/'spatial/sample.npz',dest)
                shutil.copy(out.parent/'local'/'diagnostics.npz',tmp)
                run(arc/'spatial/verify.py',dest)
                shutil.copy(dest/'checks.csv',out)
            elif args.task in ('endpoints','refine'):
                dest=tmp/'joint'
                sys.path.insert(0,str(dest))
                for name in ('experiment.py','geometry.py'):
                    shutil.copy(arc/'joint'/name,dest)
                shutil.copy(out.parent/'joint/curves.csv',dest)
                run(arc/'joint'/('refine.py' if args.task=='refine' else 'check_pfsspy.py'),dest)
                for name in ('radial_200.csv','pfsspy.csv','landscape_2081.npz'):
                    if (dest/name).exists():
                        shutil.copy(dest/name,out)
            elif args.task=='local':
                for name in ('maps.npz','points.npz','axial.npz'):
                    shutil.copy(arc/'inputs'/name,tmp/'inputs')
                run(arc/'check_axial.py',tmp)
                run(arc/'diagnostics.py',tmp)
                for name in ('axial_check.json','diagnostics.npz'):
                    shutil.copy(tmp/name,out)
            elif args.task=='height':
                shutil.copy(arc/'radial.npz',tmp)
                run(arc/'check_height.py',tmp)
                shutil.copy(tmp/'height_checks.npz',out)
            elif args.task in ('radial','isotropic'):
                sys.path.insert(0,str(tmp))
                if args.task=='isotropic':
                    shutil.copy(arc/'radial.py',tmp)
                run(arc/(args.task+'.py'),tmp)
                shutil.copy(tmp/(args.task+'.npz'),out)
            elif args.task in ('joint','spatial'):
                src = arc/args.task
                dest = tmp/args.task
                sys.path.insert(0,str(dest))
                run(src/'experiment.py',dest)
                run(src/('geometry.py' if args.task=='joint' else 'summarize.py'),dest)
                for p in dest.glob('*.csv'):
                    shutil.copy(p,out)
                if args.task=='spatial':
                    shutil.copy(dest/'sample.npz',out)
            else:
                run(root/'scripts/comparison/measure.py',base/'scripts/comparison')
                for p in (base/'results/comparison').iterdir():
                    shutil.copy(p,out)
        finally:
            os.chdir(out)


if __name__ == '__main__':
    main()
