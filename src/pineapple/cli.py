from __future__ import annotations

import sys


USAGE = "usage: pineapple <serve|browser|mac> [args...]"


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(USAGE)
        return
    cmd, rest = args[0], args[1:]
    saved = sys.argv
    try:
        sys.argv = [f"pineapple {cmd}", *rest]
        if cmd == "serve":
            from pineapple.server import main as serve_main

            serve_main()
        elif cmd == "browser":
            from pineapple.clients.browser import main as browser_main

            browser_main()
        elif cmd == "mac":
            from pineapple.clients.mac import main as mac_main

            mac_main()
        else:
            print(f"Unknown subcommand: {cmd}\n{USAGE}", file=sys.stderr)
            raise SystemExit(2)
    finally:
        sys.argv = saved


if __name__ == "__main__":
    main()
