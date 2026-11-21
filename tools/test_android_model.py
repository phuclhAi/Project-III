"""Run deterministic IR Lab checks sequentially on an authorized, unlocked phone."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PACKAGE='vn.edu.ir.lab'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--serial',required=True)
    parser.add_argument('--model',required=True,help='Installed model name, including pack_.../ prefix if imported')
    parser.add_argument('--tasks',default='1',help='Comma-separated prompt indices, or one arbitrary index for RGB models')
    parser.add_argument('--timeout',type=int,default=300)
    parser.add_argument('--no-xnnpack',action='store_true',help='Diagnostic builtin CPU interpreter, still four threads')
    args=parser.parse_args()
    if not re.fullmatch(r'(pack_[a-f0-9]+/)?[a-zA-Z0-9_.-]+\.tflite',args.model): parser.error('Invalid installed model path')
    tasks=[int(x) for x in args.tasks.split(',')]
    expected=json.loads((ROOT/'research/reports'/(Path(args.model).stem+'.json')).read_text(encoding='utf-8'))
    if expected['status']!='converted_and_parity_passed': raise RuntimeError('Model must pass PC conversion checks first')
    os.environ['ANDROID_USER_HOME']=str(ROOT/'.tools/android-user')
    base=[str(ROOT/'.tools/android-sdk/platform-tools/adb.exe'),'-s',args.serial]
    def adb(*command):
        result=subprocess.run(base+list(command),capture_output=True,timeout=40)
        if result.returncode: raise RuntimeError(result.stderr.decode(errors='replace'))
        return result.stdout
    def rows():
        data=adb('exec-out','run-as',PACKAGE,'cat','files/benchmark.csv')
        return list(csv.DictReader(io.StringIO(data.decode('utf-8')))) if data.startswith(b'timestamp_ms,') else []
    for task in tasks:
        power=adb('shell','dumpsys','power').decode(errors='replace')
        if 'mWakefulness=Awake' not in power: raise RuntimeError('Unlock phone before foreground device benchmarks')
        previous={row['timestamp_ms'] for row in rows()}
        adb('shell','am','force-stop',PACKAGE)
        print('Starting',Path(args.model).name,'task',task,flush=True)
        launch=['shell','am','start','-W','-n',PACKAGE+'/.MainActivity','--ez','smoke_test','true','--es','model',args.model,'--ei','task',str(task)]
        if args.no_xnnpack: launch+=['--ez','xnnpack','false']
        adb(*launch)
        windows=adb('shell','dumpsys','window').decode(errors='replace')
        focus=next((line for line in windows.splitlines() if 'mCurrentFocus=' in line),'')
        if PACKAGE not in focus: raise RuntimeError('IR Lab is not foreground; unlock phone before measuring')
        start=time.monotonic();last_update=start
        while time.monotonic()-start<args.timeout:
            fresh=[row for row in rows() if row['timestamp_ms'] not in previous]
            if fresh:
                row=fresh[-1]
                if row['model']!=args.model or row['sha256']!=expected['tflite_sha256']: raise RuntimeError('Unexpected model/hash in benchmark')
                parity=re.search(r'Golden MAE=([0-9.eE+-]+), max=([0-9.eE+-]+), (PASS|FAIL)',row['parity'])
                if not parity or parity[3]!='PASS' or float(parity[1])>.0005 or float(parity[2])>.002: raise RuntimeError('Android golden parity failed: '+row['parity'])
                if 'prompts' in expected and expected['prompts'][task] not in row['parity']: raise RuntimeError('Wrong prompt used')
                print('PASS task',task,'times_ms',[row[f'run{i}_ms'] for i in (1,2,3)],'PSS_KB',row['app_pss_kb'],row['parity'],flush=True)
                break
            if time.monotonic()-last_update>25:
                logs=adb('logcat','-d','-t','100','-s','IRLab:E','AndroidRuntime:E').decode(errors='replace')
                if 'INFERENCE_FAILED' in logs: raise RuntimeError('Inference failed; inspect IRLab logcat')
                print('Still running task',task,'elapsed_s',int(time.monotonic()-start),flush=True);last_update=time.monotonic()
            time.sleep(2)
        else: raise TimeoutError('No completed inference; inspect IRLab status/logcat')
    print('All requested Android checks passed.',flush=True)

if __name__=='__main__': main()
