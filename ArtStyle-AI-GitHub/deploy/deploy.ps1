# AWS EC2 보안 그룹에서 HTTP(80) 포트 열기
#
# 현재 인스턴스: i-0f3d91134342f5be3
# 보안 그룹: launch-wizard-2
# 퍼블릭 IP: 3.34.5.133
#
# AWS CLI (키 설정 후):
#   set AWS_DEFAULT_REGION=ap-northeast-2
#   aws ec2 authorize-security-group-ingress ^
#     --group-name launch-wizard-2 ^
#     --protocol tcp --port 80 --cidr 0.0.0.0/0
#
# 콘솔:
#   EC2 → 인스턴스 → 보안 → 보안 그룹 launch-wizard-2 → 인바운드 규칙 편집
#   유형: HTTP | 포트: 80 | 소스: 0.0.0.0/0

param(
    [string]$ServerIp = "3.34.5.133",
    [string]$PemPath = "$PSScriptRoot\..\dl_project.pem",
    [string]$SecurityGroup = "launch-wizard-2",
    [string]$Region = "ap-northeast-2"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path $PSScriptRoot -Parent
Set-Location $ProjectRoot

Write-Host "=== ArtStyle AI Deploy ===" -ForegroundColor Cyan
Write-Host "Server: $ServerIp"

if (-not (Test-Path $PemPath)) {
    throw "PEM not found: $PemPath"
}

& "$ProjectRoot\venv\Scripts\python.exe" "$ProjectRoot\deploy\make_env.py"

if (-not (Test-Path "$ProjectRoot\deploy_bundle.tar.gz")) {
    tar -czf deploy_bundle.tar.gz `
        --exclude=venv `
        --exclude=.git `
        --exclude=data `
        --exclude=media `
        --exclude=archive.zip `
        --exclude=deploy_bundle.tar.gz `
        --exclude="models/convnext_xl_384_wikiart_style" `
        --exclude="models/convnext_base_wikiart_style" `
        --exclude=*.pem `
        --exclude=__pycache__ `
        .
}

scp -i $PemPath -o StrictHostKeyChecking=no `
    deploy_bundle.tar.gz deploy/.env.production `
    "ubuntu@${ServerIp}:~/"

ssh -i $PemPath -o StrictHostKeyChecking=no "ubuntu@$ServerIp" @"
mkdir -p ~/dl_project
tar -xzf ~/deploy_bundle.tar.gz -C ~/dl_project
cp ~/.env.production ~/dl_project/.env
sed -i 's/\r$//' ~/dl_project/deploy/setup_server.sh
chmod +x ~/dl_project/deploy/setup_server.sh
bash ~/dl_project/deploy/setup_server.sh
"@

$aws = Join-Path $ProjectRoot "venv\Scripts\aws.cmd"
if (Test-Path $aws) {
    $env:AWS_DEFAULT_REGION = $Region
    & $aws ec2 authorize-security-group-ingress `
        --group-name $SecurityGroup `
        --protocol tcp --port 80 --cidr 0.0.0.0/0 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Security group: port 80 opened." -ForegroundColor Green
    } else {
        Write-Host "Security group: open port 80 manually (see deploy/open_port_aws.md)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Done: http://$ServerIp" -ForegroundColor Green
