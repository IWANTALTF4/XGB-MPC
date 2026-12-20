#!/bin/sh
set -eu
project_root=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$project_root/../.." && pwd)
java_home=${JAVA_HOME:-"$repo_root/tools/jdk-17.0.21.1+2/Contents/Home"}
classes="$repo_root/artifacts/build/sgboost_java/classes"
mkdir -p "$classes"
"$java_home/bin/javac" -encoding UTF-8 -d "$classes" $(find "$project_root/src/main/java" -name '*.java')
echo "$classes"
