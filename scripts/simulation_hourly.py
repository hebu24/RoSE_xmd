"""Deliver an hourly maintenance instruction to this existing Codex thread."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'artifacts/simulation_monitor'
THREAD = '01a18334-b401-7523-90b0-38bcacbc437d'
CODEX = '/home/hebu/.nvm/versions/node/v20.20.2/bin/codex'
PROMPT = '''[每小时仿真实验自动巡检，用户已授权]
继续本窗口的ManiSkill及LIBERO正文仿真实验复现。先读docs/codex/HANDOFF.md、docs/codex/SIMULATION_AUTOMATION.md和各队列README，再实测本机/takeshi的进程、GPU、磁盘、日志、评估指标与队列依赖。
完成必要动作，不仅报告：训练正常则保留；故障先定位并测试修复，从有效checkpoint续训或开独立新run；队列断档则接上；完成后与论文/20261028说明按正确Top-3及SR/CE口径比较，差距小的通过归档，明显低于目标的debug重跑。保留单点/Top-3、示范数、mask及协议差异，不以中途指标判失败。LIBERO必须等约定的ManiSkill队列完成再正式训练。
及时更新README、HANDOFF、原始证据和结论。清理已归档且无后续依赖的冗余权重/数据，保留必要复现资产及删除审计；不碰活动环境、在跑任务或其他项目。Tailscale规则已由用户修改，先直接SSH，不预先索要认证。无需重复询问已授权的部署、测试、续训、debug和清理。
继续补齐尚未完成的LIBERO部署/验证。所有约定仿真实验真正完成验收、曲线和归档后，写artifacts/simulation_monitor/COMPLETE.json（status=complete，附全部项目与证据），停用rose-simulation-hourly.timer并给最终总结。单个失败、等待或一次中断不是完成。中文简洁汇报本轮实测、动作及待办。'''


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dry-run',action='store_true');parser.add_argument('--test-delivery',action='store_true');a=parser.parse_args()
    STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/'delivery.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        complete=STATE/'COMPLETE.json'
        if complete.exists() and json.loads(complete.read_text()).get('status')=='complete':
            subprocess.run(['systemctl','--user','disable','--now','rose-simulation-hourly.timer'],check=True)
            print('All simulations marked complete; timer disabled.');return
        message=('[定时投递测试] 此消息仅验证每小时程序可投递到本窗口。不要另开训练或重复检查；继续当前LIBERO部署、清理和定时设置。' if a.test_delivery else PROMPT)
        cmd=[CODEX,'queue','--thread',THREAD,'--message',message,'--resume','-C',str(ROOT)]
        if a.dry_run:
            print(json.dumps({'thread':THREAD,'command':cmd,'schedule':'hourly Asia/Shanghai'},ensure_ascii=False,indent=2));return
        env=dict(os.environ);env['PATH']=str(Path(CODEX).parent)+os.pathsep+env.get('PATH','/usr/bin:/bin')
        proc=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True,timeout=90)
        record={'time':datetime.datetime.now().astimezone().isoformat(),'thread':THREAD,'test':a.test_delivery,'returncode':proc.returncode,'stdout':proc.stdout,'stderr':proc.stderr}
        with (STATE/'deliveries.jsonl').open('a') as out:out.write(json.dumps(record,ensure_ascii=False)+'\n')
        print(json.dumps(record,ensure_ascii=False),flush=True)
        raise SystemExit(proc.returncode)


if __name__=='__main__':main()
