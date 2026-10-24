#!/usr/bin/env python3
"""Start a command in its own session so it survives the parent shell.

The agent/IDE shell reaps its whole process group when a command returns, which
kills plain `nohup ... &` background jobs. Double-forking with setsid detaches
the child from that group entirely.

Usage::

    python scripts/daemonize.py --log pipeline_outputs/sweep.log -- \
        caffeinate -dims python -u scripts/run_window_sweep.py --device mps
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="File to append stdout/stderr to.")
    parser.add_argument("--cwd", default=None, help="Working directory for the command.")
    parser.add_argument("--pidfile", default=None, help="Where to write the daemon PID.")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("no command given")

    log_path = Path(args.log).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cwd = args.cwd or os.getcwd()

    read_fd, write_fd = os.pipe()

    if os.fork() > 0:
        os.close(write_fd)
        with os.fdopen(read_fd) as reader:
            pid = reader.read().strip()
        os.wait()
        print(pid)
        return

    os.close(read_fd)
    os.setsid()

    if os.fork() > 0:
        os._exit(0)

    os.chdir(cwd)
    fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)

    with os.fdopen(write_fd, "w") as writer:
        writer.write(str(os.getpid()))
    if args.pidfile:
        Path(args.pidfile).write_text(str(os.getpid()))

    try:
        os.execvp(command[0], command)
    except OSError as exc:  # pragma: no cover - exec failure path
        sys.stderr.write(f"daemonize: failed to exec {command[0]}: {exc}\n")
        os._exit(1)


if __name__ == "__main__":
    main()
