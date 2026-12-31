#!/usr/bin/env bash
# Print the average Gazebo real-time factor over N seconds (default 10).
# 1.0 = real time. Run inside the container while the simulation is up.
N=${1:-10}
simtime() { timeout 5 gz topic -e -t /clock -n 1 | awk '/sec:/ && !/nsec/ {s=$2} /nsec:/ {n=$2} END {printf "%.3f", s + n / 1e9}'; }
t0=$(date +%s.%N); s0=$(simtime)
sleep "$N"
t1=$(date +%s.%N); s1=$(simtime)
python3 -c "print(f'average real-time factor over {$t1 - $t0:.1f} s: {($s1 - $s0) / ($t1 - $t0):.2f}')"
