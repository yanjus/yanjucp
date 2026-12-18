#!/bin/sh
# Runs the OscaR reproductions against oscar-cp_3 4.0.0 from Maven Central.
# Usage: sh run.sh   (needs a JDK 21+ on PATH; downloads the jars here once)
set -e
cd "$(dirname "$0")"
M=https://repo1.maven.org/maven2
for p in io/github/pschaus/oscar-cp_3/4.0.0/oscar-cp_3-4.0.0.jar \
         org/scala-lang/scala3-library_3/3.3.8/scala3-library_3-3.3.8.jar \
         org/scala-lang/scala-library/2.13.18/scala-library-2.13.18.jar; do
  [ -f "$(basename $p)" ] || curl -fsSLO "$M/$p"
done
CP=oscar-cp_3-4.0.0.jar:scala3-library_3-3.3.8.jar:scala-library-2.13.18.jar
OUT=$(mktemp -d)
javac -d "$OUT" -cp "$CP" OscarBugs.java
java -cp "$CP:$OUT" OscarBugs
