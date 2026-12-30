#!/bin/bash
# Installs one version of bloodmotion into /opt/bloodmotion. The sum is ours, so a release changed later is refused.
set -euo pipefail
version=$1
declare -A sums=([0.5.0]=1089797b9d43df5fc242bb8ad3edf863209f16d5238208325377248e1626b206)
[ "$(cat /opt/bloodmotion/version 2>/dev/null)" = "$version" ] && exit 0
new=$(mktemp -d)
curl -fsSL -o "$new/film.tar.gz" "https://github.com/bikinmotion/bloodmotion/releases/download/v$version/bloodmotion-$version-linux-x86_64.tar.gz"
echo "${sums[$version]}  $new/film.tar.gz" | sha256sum -c -
mkdir "$new/out"
tar -xzf "$new/film.tar.gz" --no-same-owner -C "$new/out"
echo "$version" > "$new/out/version"
chmod -R a+rX "$new/out"
rm -rf /opt/bloodmotion
mv "$new/out" /opt/bloodmotion
rm -rf "$new"
