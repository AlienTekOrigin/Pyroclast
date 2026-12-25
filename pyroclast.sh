#!/bin/sh
# Start or stop the Pyroclast server on Linux, with the live display: ./pyroclast.sh start|stop|status|restart [NAME] [--model MODEL] [options]. See tools/start.py.
exec python3 "$(dirname "$0")/tools/start.py" "$@"
