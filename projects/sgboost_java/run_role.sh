#!/bin/sh
set -eu
project_root=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$project_root/../.." && pwd)
java_home=${JAVA_HOME:-"$repo_root/tools/jdk-17.0.21.1+2/Contents/Home"}
classes="$repo_root/artifacts/build/sgboost_java/classes"
role=${1:?role must be organizer, owner, cloud, or user}
shift
case "$role" in
  organizer) main_class=dataowner.DataOrganizer ;;
  owner) main_class=dataowner.DataOwner ;;
  cloud) main_class=cloud.CloudServiceProvider ;;
  user) main_class=user.user ;;
  *) echo "Unknown role: $role" >&2; exit 2 ;;
esac
exec "$java_home/bin/java" "$@" -cp "$classes" "$main_class"
