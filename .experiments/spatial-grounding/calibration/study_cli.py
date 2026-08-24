"""Select one historical calibration experiment without consuming its arguments."""

import sys


def dispatch(commands):
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(f"Usage: {sys.argv[0]} STUDY [arguments...]")
        print("\n".join(commands))
        if len(sys.argv) < 2:
            raise SystemExit(2)
        return
    name = sys.argv.pop(1)
    if name not in commands:
        raise SystemExit(f"Unknown study {name!r}. Choose from: {', '.join(commands)}")
    commands[name]()
