#!/usr/bin/env bash
# Start the GraphHopper public-transit server used by the environment (localhost:8989).
#
# GraphHopper lives with the data, in $DATA_HOME/tripchain_1030/external/GraphHopper:
# the web jar, a bundled JDK 17, config-pt-rebuilt.yml and gtfs.zip. The config's
# graph.location is the prebuilt graph cache; the OSM extract and gtfs.zip are only
# read when that cache has to be rebuilt. Server output goes to logs/server.out.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${DATA_HOME:-$HOME/data}/tripchain_1030/external/GraphHopper"
mkdir -p logs
# /route-pt with pt.blocked_route_types, which GraphHopper 11 supports inside but does not accept in a
# request (scripts/graphhopper/PtRouteResource.java, the 11.0 file with that one parameter added).
JVM=.jdk17/lib/jvm/bin
mkdir -p patch
"$JVM/javac" -parameters -cp graphhopper-web-11.0.jar -d patch "$REPO/scripts/graphhopper/PtRouteResource.java"
exec nohup "$JVM/java" -Xms8g -Xmx32g -cp patch:graphhopper-web-11.0.jar \
  com.graphhopper.application.GraphHopperApplication server config-pt-rebuilt.yml > logs/server.out 2>&1
