#!/usr/bin/env bash
# 冒烟测试：起服务 → health → rules → inspect → 证据图 → 报告 HTML → 错误体 → 404。
# 任一步失败即退出非 0。注意：全程使用**相对路径**——Git Bash 下的 Python 是原生
# Windows 程序，不认 /tmp/... 这类 MSYS 路径（只有独立参数会被自动转换）。
set -u
cd "$(dirname "$0")/.." || exit 1

PORT="${SMOKE_PORT:-8011}"
BASE="http://127.0.0.1:${PORT}"
TMP=".smoke_tmp"
OUT="docs/output"
rm -rf "$TMP"; mkdir -p "$TMP" "$OUT"
LOG="$TMP/server.log"
PASS=0; FAIL=0

ok()  { printf "[OK]   %s\n" "$1"; PASS=$((PASS+1)); }
bad() { printf "[FAIL] %s\n" "$1"; FAIL=$((FAIL+1)); }

cleanup() {
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  rm -rf "$TMP"
}
trap cleanup EXIT

printf "=== 冒烟测试（端口 %s）===\n" "$PORT"
python -m uvicorn agent.server:app --host 127.0.0.1 --port "$PORT" --log-level warning >"$LOG" 2>&1 &
SERVER_PID=$!

for _ in $(seq 1 40); do
  curl -sf "$BASE/api/health" >/dev/null 2>&1 && break
  sleep 0.5
done

# 1) health
if curl -sf "$BASE/api/health" -o "$TMP/health.json"; then
  ok "GET /api/health"
  python - "$TMP/health.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("       provider=%s rules_version=%s engine=%s" % (d.get("provider"), d.get("rules_version"), d.get("engine_version")))
PY
else
  bad "GET /api/health 无响应"; tail -20 "$LOG"; exit 1
fi

# 2) rules
if curl -sf "$BASE/api/rules" -o "$TMP/rules.json" && python - "$TMP/rules.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
assert d.get("total", 0) >= 20, d.get("total")
print("       rules=%d v%s" % (d["total"], d["rules_version"]))
PY
then
  ok "GET /api/rules（规则数 ≥20）"
else
  bad "GET /api/rules"
fi

# 3) inspect（真实照片，base64）
python - "$TMP/payload.json" <<'PY'
import base64, json, pathlib, sys
def enc(p): return base64.b64encode(pathlib.Path(p).read_bytes()).decode()
payload = {"store_id": "SMOKE-001", "store_name": "冒烟店", "photos": [
    {"filename": "store1.jpg", "camera": "挂装正面", "data_base64": enc(".research/store1.jpg")},
    {"filename": "store3.jpg", "camera": "叠装中岛", "data_base64": enc(".research/store3.jpg")},
]}
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(payload, ensure_ascii=False))
PY

HTTP_CODE="$(curl -s -o "$TMP/resp.json" -w '%{http_code}' -X POST "$BASE/api/inspect" \
  -H 'Content-Type: application/json' --data-binary @"$TMP/payload.json")"

if [ "$HTTP_CODE" = "200" ]; then
  ok "POST /api/inspect（HTTP 200）"
  if python - "$TMP/resp.json" "$OUT/smoke_report.json" <<'PY'
import json, shutil, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
required = ["inspection_id","result","result_reason","evidence_sufficiency","summary","photos",
            "findings","suspects","cannot_judge","provider","rules_version","engine_version","disclaimer"]
missing = [k for k in required if k not in d]
assert not missing, f"缺少字段: {missing}"
assert d["result"] in {"合规","不合规","无法判断"}, d["result"]
assert 0.0 <= d["evidence_sufficiency"] <= 1.0
for f in d["findings"] + d["suspects"]:
    assert f["bbox"] and f["evidence_url"], f"证据缺失: {f['rule_id']}"
    if f["severity"] == "高":
        assert f["requires_human"], f"高危项未标人工确认: {f['rule_id']}"
for c in d["cannot_judge"]:
    if c["action"] == "retake":
        assert c["reason_type"] == "T1", c
print("       结论=%s 证据充分度=%.0f%% 高/中/低=%d/%d/%d 疑似=%d 无法判断=%d provider=%s" % (
    d["result"], d["evidence_sufficiency"]*100, d["summary"]["high"], d["summary"]["medium"],
    d["summary"]["low"], d["summary"]["suspects"], d["summary"]["cannot_judge"], d["provider"]))
print("       契约不变量检查：通过")
shutil.copyfile(sys.argv[1], sys.argv[2])
PY
  then ok "契约字段与不变量校验（副本存 docs/output/smoke_report.json）"; else bad "契约字段与不变量校验"; fi
  IID="$(python - "$TMP/resp.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["inspection_id"])
PY
)"
else
  bad "POST /api/inspect（HTTP $HTTP_CODE）"; head -c 400 "$TMP/resp.json"; echo; exit 1
fi

# 4) 证据图
EVID="$(python - "$TMP/resp.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
entries = d["findings"] + d["suspects"]
print(entries[0]["evidence_url"] if entries else "")
PY
)"
if [ -n "$EVID" ]; then
  CODE="$(curl -s -o /dev/null -w '%{http_code}' "$BASE$EVID")"
  [ "$CODE" = "200" ] && ok "证据图可访问 $EVID" || bad "证据图 $EVID → HTTP $CODE"
else
  printf "[SKIP] 无 finding/suspect，跳过证据图检查\n"
fi

# 5) 报告 HTML
CODE="$(curl -s -o "$TMP/report.html" -w '%{http_code}' "$BASE/api/inspections/$IID/report.html")"
if [ "$CODE" = "200" ] && grep -q "无法判断\|不合规\|合规" "$TMP/report.html"; then
  ok "GET /api/inspections/{id}/report.html"
else
  bad "报告 HTML（HTTP $CODE，iid=$IID）"
fi

# 6) 错误体格式
CODE="$(curl -s -o "$TMP/err.json" -w '%{http_code}' -X POST "$BASE/api/inspect" \
  -H 'Content-Type: application/json' -d '{"store_id":"X","photos":[]}')"
if [ "$CODE" = "400" ] && python - "$TMP/err.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
assert d["detail"]["code"] == "NO_PHOTOS", d
assert d["detail"]["field"] == "photos", d
print("       ", d["detail"])
PY
then
  ok "错误体格式（NO_PHOTOS → 400 + detail.code/field）"
else
  bad "错误体格式（HTTP $CODE）"
fi

# 7) 404
CODE="$(curl -s -o /dev/null -w '%{http_code}' "$BASE/api/inspections/not-exists")"
[ "$CODE" = "404" ] && ok "未知记录 → 404" || bad "未知记录 → HTTP $CODE"

# 8) 防目录穿越
CODE="$(curl -s -o /dev/null -w '%{http_code}' "$BASE/media/../../agent/config.py")"
case "$CODE" in 200|000) bad "目录穿越未被拦截（HTTP $CODE）" ;; *) ok "目录穿越被拦截（HTTP $CODE）" ;; esac

printf "\n=== 结果：%d 通过 / %d 失败 ===\n" "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ] || { printf "\n--- 服务日志尾部 ---\n"; tail -20 "$LOG"; }
exit $((FAIL > 0))
