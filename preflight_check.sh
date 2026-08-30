#!/usr/bin/env bash
# Run this once before you `git init`/push and before you deploy.
# Usage: bash preflight_check.sh
set -uo pipefail
cd "$(dirname "$0")"
FAIL=0

echo "== 1. Is backend/.env actually git-ignored? =="
if git check-ignore -q backend/.env 2>/dev/null; then
  echo "OK: backend/.env is ignored."
elif [ ! -d .git ]; then
  echo "No .git yet - that's fine, but run 'git status' right after your"
  echo "first 'git add .' and confirm backend/.env does NOT show up staged."
else
  echo "FAIL: backend/.env is NOT ignored - it will be committed. Check .gitignore."
  FAIL=1
fi

echo
echo "== 2. Dependencies install cleanly =="
pip install -q -r backend/requirements.txt --break-system-packages 2>/tmp/pipcheck.log \
  && echo "OK: requirements installed." \
  || { echo "FAIL: pip install errored - see /tmp/pipcheck.log"; FAIL=1; }

echo
echo "== 3. App actually starts and serves the real page =="
cd backend
if [ -f .env ]; then set -a; . ./.env; set +a; fi
(nohup python3 app.py > /tmp/preflight_app.log 2>&1 &)
sleep 4
ROOT_CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:9000/)
if [ "$ROOT_CODE" = "200" ]; then
  echo "OK: GET / -> 200"
else
  echo "FAIL: GET / -> $ROOT_CODE (should be 200). Check /tmp/preflight_app.log"
  FAIL=1
fi

echo
echo "== 4. Every non-chat endpoint responds =="
for ep in api/network api/network-map api/hotspots api/predict-risk \
          api/repeat-offenders api/socioeconomic api/mo-patterns \
          api/seasonal-trends api/organized-crime-alerts; do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:9000/$ep")
  if [ "$CODE" = "200" ]; then
    echo "OK: /$ep -> 200"
  else
    echo "FAIL: /$ep -> $CODE"
    FAIL=1
  fi
done

pkill -f "python3 app.py" 2>/dev/null

echo
if [ "$FAIL" = "0" ]; then
  echo "ALL CHECKS PASSED. Safe to git push and deploy."
else
  echo "SOME CHECKS FAILED - fix before pushing/deploying. See messages above."
fi
