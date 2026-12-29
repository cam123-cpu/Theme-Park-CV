#!/bin/bash
# Mac: double-click this file in Finder, and the bench demo starts (the same as scripts/run_bench.sh).
# It uses the camera and the seats from last time. To stop the demo, press Ctrl+C in the window that opens.
cd "$(dirname "$0")" && exec scripts/run_bench.sh "$@"
