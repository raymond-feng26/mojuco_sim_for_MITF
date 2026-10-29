"""Run the byte-preserved September MPC interface from published inputs."""
import argparse, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--mode',choices=['h1','h5'],required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--case',type=Path)
 p.add_argument('--viewer',action='store_true')
 p.add_argument('--duration',type=float,help='Override only for engineering smoke checks')
 a=p.parse_args();out=a.output.resolve()
 if out.exists():p.error('output must be a new directory')
 out.parent.mkdir(parents=True,exist_ok=True)
 case_path=(a.case or ROOT/f'mpc_release/examples/{a.mode}_case.json').resolve()
 case=json.loads(case_path.read_text())
 if a.mode=='h1':
  sys.path.insert(0,str(ROOT/'experiments/mpc_h1_retest'))
  from retest_campaign import command
  cmd=command(case,out,case_path)
 else:
  sys.path.insert(0,str(ROOT/'experiments/mpc_h5_sampling'))
  from campaign import parameters
  cmd=[sys.executable,'-B',str(ROOT/'experiments/mpc_h5_sampling/bootstrap.py'),*parameters(dict(output=out,spec=case_path))]
 if a.viewer:cmd.append('--viewer')
 if a.duration is not None:
  idx=cmd.index('--duration');cmd[idx+1]=str(a.duration)
 # Inherit the environment directly; do not pass an explicit Windows env copy.
 result=subprocess.run(cmd,cwd=ROOT)
 raise SystemExit(result.returncode)
if __name__=='__main__':main()
