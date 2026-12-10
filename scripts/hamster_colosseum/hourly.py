"""Wake the authorized experiment thread hourly; never silently mark it complete."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
THREAD='01a1b958-11e1-7960-8426-0fef2d48ff46'
CODEX='/home/hebu/.nvm/versions/node/v20.20.2/bin/codex'
PROMPT='''[HAMSTER–Colosseum 每小时巡检；用户已授权训练、暂停旧任务和调整]
继续本线程的3D HAMSTER上游→RoSE IP下游在Colosseum的多任务训练与成功率评测。首先读scripts/hamster_colosseum/README.md和STATUS.md，再实查takeshi/本机GPU、进程、磁盘、日志、checkpoint与逐episode结果。该任务当前优先，旧ManiSkill/LIBERO队列与旧定时器已暂停，不要恢复旧队列。
按需要修复安装/接口/数据/训练问题、从有效断点续训、接续random→mask-specific阶段、使用真正HAMSTER缓存规划进行独立种子闭环评测；保留统一下游骨干。测试不使用oracle示范。先回放验证控制，再训练；检查所有任务的数据量和收集失败。环境/机器问题与策略失败分别记录，未完成的episode不从分母删掉。检查point/mask、动作尺度、训练曲线和OOM，必要时减microbatch但保持effective batch。比较各task成功率、置信区间和无路径消融；验证集调参后冻结最终测试。不得将只训练完成或少量smoke当作实验完成。
补齐所有尚未完成的实现、部署、训练和评测，持续更新STATUS.md及原始证据。用户授权使用takeshi双4090与本机4070；大权重数据保留远端。使用隔离环境，勿碰非RoSE项目。完成全部任务训练/正式评测并汇总结果后才写outputs/hamster_colosseum/COMPLETE.json并停用rose-hamster-hourly.timer，向用户中文简洁汇报。'''


def main():
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');p.add_argument('--test',action='store_true');a=p.parse_args()
    state=ROOT/'outputs/hamster_colosseum/monitor';state.mkdir(parents=True,exist_ok=True)
    with (state/'lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        complete=state.parent/'COMPLETE.json'
        if complete.exists() and json.loads(complete.read_text()).get('status')=='complete':
            subprocess.run(['systemctl','--user','disable','--now','rose-hamster-hourly.timer'],check=True);return
        if not a.test and not a.dry_run:
            health=subprocess.run(['/usr/bin/python3',str(ROOT/'scripts/hamster_colosseum/status.py'),'--collect-remote'],
                                  capture_output=True,text=True,timeout=80)
            if health.returncode:
                with (state/'health_errors.log').open('a') as out:out.write(health.stderr+'\n')
        message='[HAMSTER定时投递测试] 仅验证消息可送达当前线程；继续当前工作，不重复启动任何训练。' if a.test else PROMPT
        cmd=[CODEX,'queue','--thread',THREAD,'--message',message,'--resume','-C',str(ROOT)]
        if a.dry_run:print(json.dumps(cmd,ensure_ascii=False));return
        env=dict(os.environ);env['PATH']=str(Path(CODEX).parent)+':'+env.get('PATH','/usr/bin:/bin')
        env['CODEX_HOME']='/home/hebu/.codex-terminal'
        env['CODEX_SQLITE_HOME']='/home/hebu/.codex'
        result=subprocess.run(cmd,text=True,capture_output=True,env=env,timeout=90)
        record=dict(time=datetime.datetime.now().astimezone().isoformat(),returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        with (state/'deliveries.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        print(json.dumps(record,ensure_ascii=False))
        if 'could not resume' in result.stderr and 'already has an active writer' not in result.stderr:raise SystemExit(2)
        raise SystemExit(result.returncode)


if __name__=='__main__':main()
