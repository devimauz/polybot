"""Stream AWS logs (price_logs + laglog + *.log) as tar.gz straight over SSH to local disk.
No remote staging file — avoids the full 8G disk entirely."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _aws_ssh import connect

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs_pulled", "2026-12-04", "aws_logs.tgz")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

CMD = ("cd /home/ec2-user/poly && tar cf - price_logs laglog *.log 2>/tmp/tarerr | gzip -1")

c = connect()
tr = c.get_transport()
if tr is None or not tr.is_active():
    raise RuntimeError("SSH transport dead after connect")
ch = tr.open_session()
ch.settimeout(120)
ch.exec_command(CMD)
total = 0
last = time.time()
with open(OUT, "wb") as f:
    while True:
        data = ch.recv(262144)
        if not data:
            break
        f.write(data)
        total += len(data)
        if total % (104857600) < len(data):  # ~every 100MB
            print("%.0f MB  %.1f MB/s" % (total / 1e6, total / 1e6 / (time.time() - last)), flush=True)
rc = ch.recv_exit_status()
ch.close(); c.close()
print("DONE bytes=%d exit=%d -> %s" % (total, rc, OUT), flush=True)