"""Explicit Control-only assessment. Run --help; no API calls on import/grade/validate."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
import time

PROJECT = Path(os.environ.get("M3_PROJECT_ROOT", "/home/liangh/Project-VideoMemory/zyy/m3-agent-repro"))
DEFAULT_SUITE = PROJECT / "data/assessments/shawshank_custom_v1"
DEFAULT_MEMORY = PROJECT / "output/runs/shawshank-full-qwen06b-20261204/memory.pkl"
LIMITS = {"factual_accuracy": 2, "completeness": 1, "logic_causality": 1, "evidence_support": 1}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_questions(path):
    suite = read(path)
    items = suite["items"]
    assert len({q["id"] for q in items}) == len(items), "Duplicate question IDs"
    for q in items:
        assert set(q) <= {"id", "type", "question", "options"}, "Reference fields in public input"
        assert q["type"] in ("mcq", "short") and q["question"].strip()
        if q["type"] == "mcq":
            assert set(q["options"]) == set("ABCD")
    return suite


def prompt_for(q):
    text = q["question"]
    if q["type"] == "mcq":
        text += "\n" + "\n".join(f"{letter}. {q['options'][letter]}" for letter in "ABCD")
        text += "\n根据电影记忆选择最佳选项。最终 Action: [Answer] 的 Content 只能是 A、B、C 或 D 一个字母。"
    else:
        text += "\n请根据检索到的电影记忆用中文回答，覆盖问题要求的要点。请在回答末尾列出支持回答的 CLIP 编号，只引用实际检索返回的 CLIP，不编造时间戳。证据不足时明确说明。"
    text += "\n检索时可以使用 Andy、Red、Norton 等英文人物名和英文关键词。"
    return text


def parse_choice(answer, options):
    if not isinstance(answer, str):
        return None
    value = answer.strip().strip("`*").strip()
    m = re.fullmatch(r"([A-D])[.)。]?", value, re.I)
    if m:
        return m.group(1).upper()
    for letter, text in options.items():
        if value.casefold() == f"{letter}. {text}".casefold():
            return letter
    return None  # Ambiguous prose is not silently converted to a correct choice.


def evidence_from(result):
    found = {}
    for step in result.get("trace", []):
        for key, memories in step.get("retrieved_memories", {}).items():
            found.setdefault(key, []).append(memories)
    cited = sorted(set(re.findall(r"CLIP_\d+", result.get("answer") or "")))
    return {"retrieved_memories": found, "cited_clips": cited,
            "unretrieved_citations": [c for c in cited if c not in found]}


def metrics_summary(path):
    events = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()] if Path(path).exists() else []
    calls = [e for e in events if e.get("stage") == "control"]
    good = [e for e in calls if e.get("ok")]
    return {"successful_requests": len(good), "failed_requests": len(calls)-len(good),
            "usage": {k: sum((e.get("usage") or {}).get(k) or 0 for e in good)
                      for k in ("prompt_tokens", "completion_tokens", "total_tokens")}}


def manual_total(entry):
    values = entry.get("scores", {})
    if any(values.get(k) is None for k in LIMITS):
        return None
    for key, maximum in LIMITS.items():
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= maximum:
            raise ValueError(f"Invalid manual score: {entry['id']} {key}={value}")
    return sum(values[k] for k in LIMITS)


def review_html(rows, suite_id):
    cards = []
    labels = {"factual_accuracy": "事实准确性", "completeness": "信息完整性", "logic_causality": "逻辑与因果", "evidence_support": "证据对应"}
    for row in rows:
        esc = lambda value: html.escape(str(value))
        inputs = " ".join(f'<label>{labels[k]}（0–{v}）<input type="number" min="0" max="{v}" step="0.5" data-score="{k}"></label>' for k, v in LIMITS.items())
        cards.append(f'''<article data-id="{esc(row['id'])}"><h2>{esc(row['id'])}：{esc(row['question'])}</h2>
<h3>模型回答</h3><pre>{esc(row['answer'] or '未获得有效回答')}</pre>
<details><summary>参考要点与评分说明（人工核验）</summary><pre>{esc(json.dumps(row['reference'],ensure_ascii=False,indent=2))}</pre></details>
<details><summary>实际检索证据；不等于已经人工确认事实正确</summary><pre>{esc(json.dumps(row['evidence'],ensure_ascii=False,indent=2))}</pre></details>
<p>{inputs}</p><label>备注／核验时间段 <textarea data-notes rows="3"></textarea></label></article>''')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>肖申克简答题人工评分</title>
<style>body{font:16px/1.6 system-ui;max-width:1100px;margin:32px auto;padding:0 20px;color:#172033;background:#f5f7fa}article{background:white;border:1px solid #ccd4df;padding:22px;margin:24px 0;border-radius:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}label{display:inline-block;margin:8px 18px 8px 0}input{width:64px;margin-left:8px}textarea{display:block;width:90%}button{padding:12px 20px;font-size:16px}summary{cursor:pointer}</style>
<h1>简答题人工评分</h1><p>每题 5 分：事实 2、完整 1、逻辑 1、证据 1。空白表示未评分。检索片段与引用仅供核验，不能自动获得证据分；请回看视频确认。页面不访问网络，评分可导出为 JSON。</p>
<button onclick="save()">导出 manual_scores.json</button>''' + "".join(cards)
    page += '''<script>
function save(){let items=[];for(const a of document.querySelectorAll('article')){let scores={};for(const x of a.querySelectorAll('[data-score]')){if(!x.checkValidity()){x.reportValidity();return;}scores[x.dataset.score]=x.value===''?null:Number(x.value);}items.push({id:a.dataset.id,scores,notes:a.querySelector('[data-notes]').value});}
let data={suite_id:SUITE,items};let url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json;charset=utf-8'}));let a=document.createElement('a');a.href=url;a.download='manual_scores.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
</script></html>'''.replace("SUITE", json.dumps(suite_id))
    return page


def grade(output, suite_dir, manual_path=None):
    output, suite_dir = Path(output), Path(suite_dir)
    manifest = read(output / "manifest.json")
    suite = load_questions(suite_dir / "questions.json")
    assert manifest["questions_sha256"] == fingerprint(suite), "Questions changed since inference"
    gold = read(suite_dir / "references.private.json")
    assert gold["suite_id"] == suite["suite_id"]
    refs = {r["id"]: r for r in gold["items"]}
    mcq, short, pending = [], [], []
    for q in suite["items"]:
        if q["id"] not in manifest["selected_ids"]:
            continue
        target = output / "predictions" / (q["id"] + ".json")
        if not target.exists():
            pending.append(q["id"])
            continue
        entry = read(target)
        assert entry["input_signature"] == manifest["input_signature"]
        result = entry.get("result", {})
        if q["type"] == "mcq":
            pred = parse_choice(result.get("answer"), q["options"]) if result.get("status") == "answered" else None
            mcq.append({"id": q["id"], "predicted": pred, "expected": refs[q["id"]]["answer"],
                        "correct": pred == refs[q["id"]]["answer"], "valid_option": pred is not None,
                        "status": result.get("status", "error"), "error_type": entry.get("error_type")})
        else:
            short.append({"id": q["id"], "question": q["question"], "answer": result.get("answer"),
                          "status": result.get("status", "error"), "reference": refs[q["id"]],
                          "evidence": evidence_from(result), "trace_file": str(target)})
    # Human annotations are never overwritten on a rerun.
    template = output / "manual_scores.json"
    annotations = read(template) if template.exists() else {
        "suite_id": suite["suite_id"], "rubric": gold["manual_rubric"], "items": []}
    assert annotations["suite_id"] == suite["suite_id"]
    present = {r["id"] for r in annotations["items"]}
    annotations["items"] += [{"id": r["id"], "scores": dict.fromkeys(LIMITS), "notes": ""}
                             for r in short if r["id"] not in present]
    write(template, annotations)
    write(output / "short_answers_for_review.json", {"suite_id": suite["suite_id"], "items": short})
    (output / "manual_review.html").write_text(review_html(short, suite["suite_id"]), encoding="utf-8")
    manual = read(manual_path or template)
    assert manual["suite_id"] == suite["suite_id"]
    assert len({x['id'] for x in manual['items']}) == len(manual['items']), "Duplicate manual entries"
    allowed = {x['id'] for x in short}
    assert all(x['id'] in allowed for x in manual['items']), "Unknown manual question ID"
    marks = {r["id"]: manual_total(r) for r in manual["items"]}
    scored = {k: v for k, v in marks.items() if v is not None}
    total_mcq = sum(q["type"] == "mcq" for q in suite["items"] if q["id"] in manifest["selected_ids"])
    report = {"suite_id": suite["suite_id"], "run_id": manifest["run_id"], "pending_questions": pending,
              "mcq": {"total": total_mcq, "evaluated": len(mcq), "correct": sum(x["correct"] for x in mcq),
                      "invalid_or_failed": sum(not x["valid_option"] for x in mcq),
                      "accuracy": sum(x["correct"] for x in mcq)/total_mcq if total_mcq else None, "results": mcq},
              "short_answer": {"total": len(allowed), "human_scored": len(scored),
                               "awarded_points": sum(scored.values()) if scored else None,
                               "available_points_for_scored": 5*len(scored), "maximum_points": 5*len(allowed),
                               "completed_total": sum(scored.values()) if len(scored) == len(allowed) and allowed else None,
                               "scores_by_id": marks},
              "control_api": metrics_summary(output / "control.metrics.jsonl"),
              "grading": "MCQ: exact option comparison; short answers: human only",
              "reference_provenance": gold["provenance"]}
    write(output / "report.json", report)
    return report


def run(args):
    suite_dir = Path(args.suite_dir).resolve()
    suite = load_questions(suite_dir / "questions.json")  # No private references are read during inference.
    items = [q for q in suite["items"] if args.section == "all" or q["type"] == args.section]
    if args.question_id:
        requested = set(args.question_id)
        assert requested <= {q["id"] for q in items}, "Unknown or out-of-section question ID"
        items = [q for q in items if q["id"] in requested]
    assert items
    memory = Path(args.memory).resolve(strict=True)
    output = Path(args.output_root).resolve() / args.run_id
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", args.run_id), "Invalid run ID"
    if args.dry_run:
        return {"dry_run": True, "api_calls": 0, "memory": str(memory), "output": str(output),
                "selected_ids": [q["id"] for q in items], "example_prompt": prompt_for(items[0])}
    import fcntl
    sys.path.insert(0, str(PROJECT))
    from m3_repro.cli import configure_process
    from m3_repro.config import validate_stage, setting
    configure_process()
    cfg = validate_stage("ask")
    assert cfg['embedding'].get('device') == 'cpu', 'This assessment is configured for CPU retrieval'
    assert 1 <= int(cfg['control']['max_rounds']) <= 5
    existed = output.exists()
    if existed and not args.resume:
        raise FileExistsError("Output already exists; use --resume or a new --run-id")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signature = {"questions_sha256": fingerprint(suite), "memory_sha256": hashlib.sha256(memory.read_bytes()).hexdigest(),
                 "control_config": cfg['control'], "effective_model": setting(cfg['control'], 'model'),
                 "embedding_config": cfg['embedding'], "selected_ids": [q['id'] for q in items],
                 "prompt_version": 1, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest = {"run_id": args.run_id, "suite_id": suite['suite_id'], "memory_path": str(memory),
                "questions_sha256": fingerprint(suite), "selected_ids": signature['selected_ids'],
                "input_signature": fingerprint(signature), "provenance": signature,
                "ground_truth_supplied_to_model": False, "reference_supplied_to_model": False}
    if existed:
        previous = read(output / "manifest.json")
        assert previous['input_signature'] == manifest['input_signature'], 'Resume source/configuration mismatch'
    else:
        write(output / "manifest.json", manifest)
    (output / "predictions").mkdir(exist_ok=True)
    os.environ['M3_METRICS_PATH'] = str(output / "control.metrics.jsonl")
    from m3_repro.control import answer_question
    for index, q in enumerate(items, 1):
        target = output / "predictions" / (q['id'] + '.json')
        if target.exists():
            saved = read(target)
            assert saved['input_signature'] == manifest['input_signature']
            print(json.dumps({'id': q['id'], 'status': 'cached'}), flush=True)
            continue  # Failed answers also remain cached: no unrequested billable retry.
        prompt = prompt_for(q)
        begin = time.monotonic()
        entry = {'id': q['id'], 'type': q['type'], 'prompt': prompt, 'input_signature': manifest['input_signature']}
        try:
            entry['result'] = answer_question(memory, prompt)
        except Exception as exc:
            entry.update(error_type=type(exc).__name__, error=str(exc))
        entry['seconds'] = time.monotonic()-begin
        write(target, entry)
        write(output / "progress.json", {'completed_questions': index, 'total_questions': len(items), 'last_id': q['id']})
        print(json.dumps({'id': q['id'], 'status': entry.get('result', {}).get('status', 'error')}), flush=True)
        if entry.get('error_type') in ('AuthenticationError', 'PermissionDeniedError', 'NotFoundError'):
            break  # Stop spending on a systemic credential/model error.
    # References become available only after all planned inference above has stopped.
    return grade(output, suite_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    v = sub.add_parser('validate', help='Validate question/reference files offline, no API calls')
    v.add_argument('--suite-dir', default=str(DEFAULT_SUITE))
    p = sub.add_parser('run', help='Call Control only; reuse the existing movie memory')
    p.add_argument('--suite-dir', default=str(DEFAULT_SUITE))
    p.add_argument('--memory', default=str(DEFAULT_MEMORY))
    p.add_argument('--output-root', default=str(PROJECT/'output/assessments'))
    p.add_argument('--run-id', required=True)
    p.add_argument('--section', choices=['all', 'mcq', 'short'], default='all')
    p.add_argument('--question-id', action='append')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='Show plan without importing/calling Control')
    g = sub.add_parser('grade', help='Recompute MCQ/manual scores offline, no API calls')
    g.add_argument('--suite-dir', default=str(DEFAULT_SUITE))
    g.add_argument('--output', required=True)
    g.add_argument('--manual-scores')
    args = parser.parse_args()
    if args.command == 'validate':
        suite = load_questions(Path(args.suite_dir)/'questions.json')
        refs = read(Path(args.suite_dir)/'references.private.json')
        assert refs['suite_id'] == suite['suite_id']
        assert {q['id'] for q in suite['items']} == {r['id'] for r in refs['items']}
        assert all(r.get('answer') in 'ABCD' for r in refs['items'] if r['id'].startswith('MCQ'))
        result = {'valid': True, 'questions': len(suite['items']), 'api_calls': 0}
    elif args.command == 'run':
        result = run(args)
    else:
        result = grade(args.output, args.suite_dir, args.manual_scores)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
