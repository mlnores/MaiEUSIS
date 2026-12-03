#!/usr/bin/env bash
# Run from a normal Mac terminal with WireGuard active.
set -euo pipefail
cd "$(dirname "$0")/../.."
DUAL_DEPLOY="$PWD/deployment/dual-participant-support"
DUAL_HOST="mlnores@10.42.0.11"
shasum -a 256 -c <(sed "s|  dual-participant-support-bundle.tar.gz|  $DUAL_DEPLOY/dual-participant-support-bundle.tar.gz|" "$DUAL_DEPLOY/dual-participant-support-bundle.tar.gz.sha256")
scp "$DUAL_DEPLOY/dual-participant-support-bundle.tar.gz" "$DUAL_DEPLOY/dual-participant-support-bundle.tar.gz.sha256" "$DUAL_HOST:~/"
ssh "$DUAL_HOST" 'bash -s' < "$DUAL_DEPLOY/launch_guest.sh"
