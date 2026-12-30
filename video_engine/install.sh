#!/bin/bash
# Installs or updates the video renderer on our server. Safe to repeat; restarts it only when something changed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
home=/opt/video-render
site=/etc/nginx/sites-enabled/v1api.materialshub.gr
snippet=/etc/nginx/snippets/video-render.conf

if [ ! -r /etc/video-render.env ]; then
  echo "::warning::/etc/video-render.env is missing; the video renderer was not installed and Modal draws every video"
  exit 0
fi

sum=$(cd "$here" && cat *.py *.sh *.txt *.service | sha256sum | cut -d' ' -f1)
if [ "$(cat $home/installed 2>/dev/null)" != "$sum" ]; then
  dpkg -s python3-venv >/dev/null 2>&1 || DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l apt-get install -y -qq --no-install-recommends python3-venv
  bash "$here/install-bloodmotion.sh" "$(sed -n 's/^BLOODMOTION_VERSION = "\(.*\)"/\1/p' "$here/engine.py")"
  mkdir -p $home/bin $home/app
  [ -x $home/venv/bin/python ] || python3 -m venv $home/venv
  $home/venv/bin/pip install -q --disable-pip-version-check -r "$here/requirements.txt"
  ln -sf "$($home/venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" $home/bin/ffmpeg
  rm -rf $home/app/video_engine
  cp -r "$here" $home/app/video_engine
  chmod -R a+rX $home
  install -m 644 "$here/video-render.service" /etc/systemd/system/video-render.service
  systemctl daemon-reload
  systemctl enable -q video-render
  systemctl restart video-render
  echo "$sum" > $home/installed
fi

if ! grep -q video-render.conf "$site"; then
  mkdir -p /etc/nginx/snippets
  cat > $snippet <<'NGINX'
location /video-render/ {
    proxy_pass http://unix:/run/video-render/api.sock:/;
    proxy_read_timeout 120s;
    client_max_body_size 3m;
}
NGINX
  cp -L "$site" /root/v1api.nginx.before-video-render
  sed -i --follow-symlinks '0,/client_max_body_size 100M;/s##&\n    include /etc/nginx/snippets/video-render.conf;#' "$site"
  if nginx -t 2>/dev/null; then systemctl reload nginx; else cat /root/v1api.nginx.before-video-render > "$site"; echo "::error::nginx refused the video renderer's address"; exit 1; fi
fi

for _ in $(seq 20); do
  curl -fsS --unix-socket /run/video-render/api.sock http://renderer/health 2>/dev/null && echo && exit 0
  sleep 1
done
echo "::warning::the video renderer does not answer; Modal draws every video until it does"
