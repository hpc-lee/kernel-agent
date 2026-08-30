import os
import signal


async def safe_kill_process(proc, logger=None):
    if proc.returncode is None:
        forbidden_groups = [
            os.getpgid(0),  # Current shell's group
            os.getpgid(1),  # init/systemd group
            0,
            1,  # init/systemd group
        ]
        current_pgid = os.getpgid(proc.pid)
        if logger:
            logger.info(
                f"Current PGID: {current_pgid} ; Process PID: {proc.pid} ; Forbidden groups: {forbidden_groups}"
            )

        # Critical safety check
        if current_pgid not in forbidden_groups:
            if logger:
                logger.info(f"Safe to kill - KILLING PGID: {current_pgid}")
            os.killpg(current_pgid, signal.SIGKILL)
        else:
            if logger:
                logger.warning(f"Refusing to kill protected group {current_pgid}")
            proc.kill()

    await proc.wait()
