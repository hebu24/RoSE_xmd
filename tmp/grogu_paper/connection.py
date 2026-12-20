"""Open this project's SSH master. Never print the handoff or its password."""
import os
from pathlib import Path
import re
import subprocess
import pexpect

handoff = Path("/home/hebu/code/articulate-rl/hebu_docs/codex/grogu_handoff.md")
sock = "/tmp/rose-dec10-%C"
if subprocess.run(["ssh","-S",sock,"-O","check","grogu"], capture_output=True).returncode:
    password = re.search(r"^\| 密码[^|]*\| `([^`]+)`", handoff.read_text(), re.M)[1]
    child = pexpect.spawn("ssh", ["-fMN","-o","ConnectTimeout=15","-o","ControlMaster=yes",
        "-o","ControlPersist=1h","-o","ControlPath="+sock,"-o","PreferredAuthentications=password","grogu"],
        encoding="utf-8", timeout=30)
    try:
        child.expect("(?i)password:")
        child.sendline(password)
        child.expect(pexpect.EOF)
    except (pexpect.TIMEOUT, pexpect.EOF):
        raise SystemExit("Grogu SSH authentication did not complete") from None
    finally:
        child.close()
    if child.exitstatus != 0:
        raise SystemExit("Grogu SSH connection failed")
