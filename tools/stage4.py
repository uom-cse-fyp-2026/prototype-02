"""Install or restore the pinned native executor overlay."""
import argparse
import subprocess
import shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BACKEND=ROOT/".deps/adaptive-native"
REV="a525623778136e22370f051fe50260498fcc6300"
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["install","restore"])
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=BACKEND,text=True).strip()
    if head!=REV:p.error("Unexpected backend revision")
    target=BACKEND/"llm/multi.cpp"
    original=subprocess.check_output(["git","show",REV+":llm/multi.cpp"],cwd=BACKEND)
    overlay=ROOT/"native/multi.cpp"
    if target.read_bytes() not in (original,overlay.read_bytes()):
        p.error("Local executor modifications detected; refusing overwrite")
    if a.command=="install":shutil.copyfile(overlay,target)
    else:target.write_bytes(original)
    import sys
    subprocess.run([sys.executable,str(ROOT/"tools/stage2.py"),"build","--jobs",str(a.jobs)],cwd=ROOT,check=True)
if __name__=="__main__":main()
