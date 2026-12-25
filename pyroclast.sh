#!/bin/sh
# Start or stop the Pyroclast server on Linux, with the live display: ./pyroclast.sh start|stop|status|restart [MODEL]. See tools/start.py.
# ./pyroclast.sh tui [--port N] opens the terminal UI (tools/tui.py) in this terminal.
if [ "$1" = tui ]; then shift; exec python3 "$(dirname "$0")/tools/tui.py" "$@"; fi
exec python3 "$(dirname "$0")/tools/start.py" "$@"
