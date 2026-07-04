#!/usr/bin/env bash
# Заливка и запуск на удалённом сервере с Docker.
#   ./deploy.sh user@host [ssh_port] [ssh_key] [app_port] [dest_dir]
# Пример: ./deploy.sh root@1.2.3.4 22 ~/.ssh/id_rsa 80 /home/nn26
set -euo pipefail

HOST=${1:?"usage: ./deploy.sh user@host [ssh_port] [ssh_key] [app_port] [dest_dir]"}
SSH_PORT=${2:-22}
KEY=${3:-}
APP_PORT=${4:-8000}
DEST=${5:-'~/shlif-app'}

SSH_OPTS="-p $SSH_PORT -o StrictHostKeyChecking=accept-new"
[ -n "$KEY" ] && SSH_OPTS="$SSH_OPTS -i $KEY"

HERE="$(cd "$(dirname "$0")" && pwd)"

echo "== rsync кода и весов на $HOST:$DEST =="
rsync -avz --progress -e "ssh $SSH_OPTS" \
  --exclude artifacts --exclude reports --exclude data --exclude __pycache__ \
  --exclude '*.log' --exclude checkpoints/talc_best.pt \
  "$HERE/" "$HOST:$DEST/"

echo "== сборка и запуск контейнера =="
ssh $SSH_OPTS "$HOST" "cd $DEST && APP_PORT=$APP_PORT docker compose up -d --build"

echo "== проверка =="
ssh $SSH_OPTS "$HOST" "sleep 5 && curl -s localhost:$APP_PORT/api/health && echo OK"
echo "Готово: http://<ip-сервера>:$APP_PORT"
