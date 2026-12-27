#!/usr/bin/env bash
# Rehearse the whole matrix with a fake server (no GPU, about 2 minutes). Run this first.
cd "$(dirname "$0")"; rm -rf /tmp/dualgpu_dry
python3 runner.py --dry && python3 runner.py --dry --prefix ik_ --only single,layer,graph && python3 runner.py --dry --prefix avalon_ --only single,layer && python3 report.py --dry && echo "DRY RUN OK -> /tmp/dualgpu_dry/results/summary.md"
