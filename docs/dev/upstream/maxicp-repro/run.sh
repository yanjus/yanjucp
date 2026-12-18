#!/bin/sh
# Runs the MaxiCP reproductions against the MaxiCP 1.0.0 jar from Maven Central.
# Usage: sh run.sh [path/to/maxicp-1.0.0.jar]   (needs a JDK 21+ on PATH)
set -e
cd "$(dirname "$0")"
JAR=${1:-maxicp-1.0.0.jar}
[ -f "$JAR" ] || curl -fsSLO https://repo1.maven.org/maven2/org/maxicp/maxicp/1.0.0/maxicp-1.0.0.jar
OUT=$(mktemp -d)
javac -d "$OUT" -cp "$JAR" *.java
for c in AmongBugs AmongFuzz TableFuzz TableAndHorizon InverseBugs; do
  echo "== $c"; java -cp "$JAR:$OUT" $c
done
