#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/home/ubuntu/dl_project"

sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip nginx

if [ ! -f /swapfile ]; then
  sudo fallocate -l 2G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

cd "$APP_DIR"

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt

python manage.py collectstatic --noinput

sudo mkdir -p /var/www/artstyle/staticfiles
sudo rsync -a "$APP_DIR/staticfiles/" /var/www/artstyle/staticfiles/
sudo chown -R www-data:www-data /var/www/artstyle

sudo cp deploy/nginx-artstyle.conf /etc/nginx/sites-available/artstyle
sudo ln -sf /etc/nginx/sites-available/artstyle /etc/nginx/sites-enabled/artstyle
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl enable nginx
sudo systemctl restart nginx

sudo cp deploy/artstyle.service /etc/systemd/system/artstyle.service
sudo systemctl daemon-reload
sudo systemctl enable artstyle
sudo systemctl restart artstyle

echo "Deploy complete."
