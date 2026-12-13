import argparse
import csv
import datetime as dt
import io
import json
import mimetypes
import os
import random
import statistics
import sys
import threading
import webbrowser
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PureWindowsPath
from urllib.parse import parse_qs, urlparse

VERSION = 1
STAGES = ("independent_1", "independent_2", "pairwise")
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CEQ_RUBRIC = (
    "1 = incorrect or misleading; 2 = substantially flawed; "
    "3 = partially adequate; 4 = good and grounded; 5 = excellent and sound. "
    "Judge factual correctness, visual grounding, commonsense accuracy, and "
    "whether the explanation supports the answer."
)
PAIR_RUBRIC = (
    "-3 = Response A much better; -2 = A clearly better; -1 = A slightly better; "
    "0 = effectively equal; +1 = B slightly better; +2 = B clearly better; "
    "+3 = B much better. Treat substantively identical explanations as a tie."
)
DEFAULTS = {
    "mme": "results/mme.jsonl",
    "aokvqa": "results/aokvqa.jsonl",
    "mme_judge": "results/mme_judge.jsonl",
    "aokvqa_judge": "results/aokvqa_judge.jsonl",
    "session": "results/manual_eval_30.json",
}


def load_jsonl(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run this script from your project root or pass the correct path.")
    latest = {}
    with path.open(encoding="utf-8-sig") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON in {path}, line {line_num}: {e}") from e
            if not isinstance(rec, dict):
                continue
            key = str(rec.get("question_id", f"index:{rec.get('index', line_num)}"))
            latest[key] = rec  # supports --resume overwrites
    return latest


def ckey(ds, question_id):
    return ds + "|" + str(question_id)


def atomic_json_save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(temp, path)


def load_session(path):
    with Path(path).open(encoding="utf-8") as f:
        session = json.load(f)
    if session.get("version") != VERSION:
        raise ValueError("Unsupported session version")
    return session


def parse_include(values, records):
    forced = defaultdict(list)
    for value in values:
        if ":" not in value:
            raise ValueError(f"--include must be DATASET:INDEX, got {value!r}")
        ds, idx = value.split(":", 1)
        ds = ds.lower().strip()
        if ds not in ("mme", "aokvqa"):
            raise ValueError(f"--include dataset must be mme or aokvqa: {value}")
        try:
            index = int(idx)
        except ValueError:
            raise ValueError(f"--include index must be numeric: {value}") from None
        matches = [r for r in records[ds].values() if r.get("index") == index]
        if len(matches) != 1:
            raise ValueError(f"Could not uniquely find {value} in the results")
        forced[ds].append(matches[0])
    return forced


def make_session(args, records):
    rng = random.Random(args.seed)
    selected = []
    forced = parse_include(args.include, records)
    for ds, count in (("mme", args.mme_count), ("aokvqa", args.aokvqa_count)):
        if count < 0:
            raise ValueError("Sample counts must be non-negative")
        candidates = [r for r in records[ds].values() if
                      isinstance(r.get("baseline"), dict) and isinstance(r.get("augmented"), dict)
                      and isinstance(r["baseline"].get("explanation"), str)
                      and isinstance(r["augmented"].get("explanation"), str)
                      and r.get("correct_letter")]
        unique_forced = {str(r["question_id"]): r for r in forced[ds]}
        if len(unique_forced) > count:
            raise ValueError(f"Too many forced {ds} questions for --{ds}-count={count}")
        remaining = [r for r in candidates if str(r["question_id"]) not in unique_forced]
        n = count - len(unique_forced)
        if n > len(remaining):
            raise ValueError(f"Not enough valid {ds} questions ({len(candidates)} available)")
        chosen = list(unique_forced.values()) + rng.sample(remaining, n)
        for r in chosen:
            order = ["baseline", "augmented"]
            rng.shuffle(order)
            selected.append({
                "dataset": ds, "question_id": str(r["question_id"]),
                "index": r.get("index"), "order": order,
            })
    rng.shuffle(selected)
    return {
        "version": VERSION,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": args.seed,
        "sampling": {"mme": args.mme_count, "aokvqa": args.aokvqa_count,
                     "forced": list(args.include),
                     "note": "Counts are balanced by default, NOT proportional to benchmark size; manually selected cases are not random."},
        "sources": {"mme": str(Path(args.mme).resolve()),
                    "aokvqa": str(Path(args.aokvqa).resolve())},
        "cases": selected, "ratings": {},
    }


def score_or_none(value, minimum, maximum):
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and minimum <= value <= maximum:
        return value
    return None


def case_stages(case, rating):
    first, second = case["order"]
    return [rating.get(first + "_ceq"), rating.get(second + "_ceq"), rating.get("pairwise")]


def find_next(session):
    for ci, case in enumerate(session["cases"]):
        r = session["ratings"].get(ckey(case["dataset"], case["question_id"]), {})
        for step, value in enumerate(case_stages(case, r)):
            if value is None:
                return ci, step
    return len(session["cases"]), 0


def resolve_image(record, source_file, image_root=None):
    raw = str(record.get("image_path") or "")
    if not raw:
        return None
    root = Path(source_file).resolve().parent.parent  # project root if results/*.jsonl
    parts = PureWindowsPath(raw).parts
    data_idx = next((i for i, p in enumerate(parts) if p.lower() == "data"), None)
    candidates = [Path(raw), root / raw]
    if data_idx is not None:
        suffix = Path(*parts[data_idx:])
        rel = Path(*parts[data_idx+1:])
        candidates.extend([root / suffix, root / rel])
        # If --image-root points to project root, data/, or a particular image directory.
        if image_root:
            img_root = Path(image_root)
            candidates.extend([img_root / suffix, img_root / rel, img_root / PureWindowsPath(raw).name])
    if image_root:
        candidates.append(Path(image_root) / PureWindowsPath(raw).name)
    # Support alternate A-OKVQA storage data/val2017 instead of data/coco/val2017.
    candidates.extend([root / "data" / "val2017" / PureWindowsPath(raw).name,
                       root / "data" / "coco" / "val2017" / PureWindowsPath(raw).name])
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def to_task(case, records, session, source_paths, image_root):
    ds, qid = case["dataset"], case["question_id"]
    record = records[ds][qid]
    r = session["ratings"].get(ckey(ds, qid), {})
    steps = case_stages(case, r)
    image = resolve_image(record, source_paths[ds], image_root)
    choices = record.get("choices") or []
    correct = str(record.get("correct_letter") or "").upper()
    out = {
        "dataset": ds.upper() if ds == "mme" else "A-OKVQA",
        "index": case.get("index"), "question": record.get("question", ""),
        "choices": [{"letter": LABELS[i], "text": str(s), "correct": LABELS[i] == correct}
                    for i, s in enumerate(choices)],
        "correct_letter": correct,
        "correct_answer": record.get("correct_answer", ""),
        "image_available": image is not None,
        "image_url": "/image?case=" + str(session["cases"].index(case)) if image else None,
        "completed_stages": [s is not None for s in steps],
        "saved_scores": [steps[0], steps[1],
                         (-steps[2] if case["order"][0] == "augmented" else steps[2])
                         if steps[2] is not None else None],
        "notes": r.get("notes", ""),
        "responses": [],
    }
    for side, model in enumerate(case["order"]):
        response = record.get(model) or {}
        out["responses"].append({
            "label": "A" if side == 0 else "B",
            "choice": str(response.get("choice", "")),
            "explanation": str(response.get("explanation", "")),
        })
    return out


def average(items):
    return round(sum(items) / len(items), 3) if items else None


def direction(v):
    return (v > 0) - (v < 0)


def weighted_kappa(human, judge, ratings):
    """Quadratic weighted kappa for an ordinal rating scale."""
    if not human:
        return None
    n = len(human)
    row = {v: 0 for v in ratings}
    col = {v: 0 for v in ratings}
    obs = 0.0
    max_dist2 = (len(ratings) - 1) ** 2
    for a, b in zip(human, judge):
        row[a] += 1
        col[b] += 1
        obs += ((a-b)**2)/max_dist2
    obs /= n
    exp = sum((a-b)**2 / max_dist2 * row[a]/n * col[b]/n
              for a in ratings for b in ratings)
    if exp == 0:
        return 1.0 if obs == 0 else None
    return round(1-obs/exp, 3)


def judge_score(r, branch):
    obj = r.get(branch) or {}
    return obj.get("score") if isinstance(obj, dict) else None


def produce_comparison(session, records, judge_records, session_path, write_outputs=True):
    rows = []
    for case in session["cases"]:
        ds, qid = case["dataset"], case["question_id"]
        k = ckey(ds, qid)
        human = session["ratings"].get(k, {})
        if not all(v is not None for v in
                   (human.get("baseline_ceq"), human.get("augmented_ceq"), human.get("pairwise"))):
            continue
        original = records[ds][qid]
        judge = judge_records[ds].get(qid)
        if not judge:
            continue
        jpair = (judge.get("pairwise") or {}).get("score")
        jbase = judge_score(judge, "baseline_judge")
        jaug = judge_score(judge, "augmented_judge")
        if not all(isinstance(s,int) and not isinstance(s,bool) for s in (jpair,jbase,jaug)):
            continue
        baseline = original.get("baseline", {})
        augmented = original.get("augmented", {})
        identical = ((baseline.get("choice") or "").strip() == (augmented.get("choice") or "").strip()
                     and (baseline.get("explanation") or "").strip() == (augmented.get("explanation") or "").strip())
        rows.append({
            "dataset":ds, "index":case.get("index"), "question_id":qid,
            "question":original.get("question"),
            "correct_answer":original.get("correct_answer"),
            "baseline_choice":baseline.get("choice"), "augmented_choice":augmented.get("choice"),
            "baseline_explanation":baseline.get("explanation"),
            "augmented_explanation":augmented.get("explanation"),
            "same_answer_and_explanation":int(identical),
            "human_baseline_ceq":human["baseline_ceq"],
            "gemma_baseline_ceq":jbase,
            "human_augmented_ceq":human["augmented_ceq"],
            "gemma_augmented_ceq":jaug,
            "human_pairwise":human["pairwise"],
            "gemma_pairwise":jpair,
            "pairwise_same_direction":int(direction(human["pairwise"])==direction(jpair)),
            "pairwise_exact_match":int(human["pairwise"] == jpair),
            "notes":human.get("notes", ""),
        })

    completed = sum(1 for c in session["cases"]
                    if all(s is not None for s in case_stages(c,session["ratings"].get(ckey(c["dataset"],c["question_id"]),{}))))

    def aggregate(items):
        if not items:
            return {"n":0}
        b_h, b_j = [r["human_baseline_ceq"] for r in items],[r["gemma_baseline_ceq"] for r in items]
        a_h, a_j = [r["human_augmented_ceq"] for r in items],[r["gemma_augmented_ceq"] for r in items]
        p_h, p_j = [r["human_pairwise"] for r in items],[r["gemma_pairwise"] for r in items]
        ident = [r for r in items if r["same_answer_and_explanation"]]
        return {
            "n":len(items),
            "human_mean_baseline_ceq":average(b_h),
            "gemma_mean_baseline_ceq":average(b_j),
            "human_mean_augmented_ceq":average(a_h),
            "gemma_mean_augmented_ceq":average(a_j),
            "ceq_exact_agreement":round(sum(x==y for x,y in zip(b_h+a_h,b_j+a_j))/(2*len(items))*100,1),
            "ceq_mean_absolute_error":round(sum(abs(x-y) for x,y in zip(b_h+a_h,b_j+a_j))/(2*len(items)),3),
            "ceq_weighted_kappa":weighted_kappa(b_h+a_h,b_j+a_j,list(range(1,6))),
            "pairwise_exact_agreement":round(sum(x==y for x,y in zip(p_h,p_j))/len(items)*100,1),
            "pairwise_direction_agreement":round(sum(direction(x)==direction(y) for x,y in zip(p_h,p_j))/len(items)*100,1),
            "pairwise_mean_absolute_error":round(sum(abs(x-y) for x,y in zip(p_h,p_j))/len(items),3),
            "pairwise_weighted_kappa":weighted_kappa(p_h,p_j,list(range(-3,4))),
            "identical_response_pairs":len(ident),
            "gemma_nonzero_on_identical":sum(r["gemma_pairwise"]!=0 for r in ident),
            "human_nonzero_on_identical":sum(r["human_pairwise"]!=0 for r in ident),
        }

    summary = {
        "sample_size":len(session["cases"]),
        "fully_human_rated":completed,
        "human_and_gemma_matched":len(rows),
        "sampling":session.get("sampling"),
        "overall":aggregate(rows),
        "by_dataset":{ds:aggregate([r for r in rows if r["dataset"]==ds]) for ds in ("mme","aokvqa")},
        "caution":"Small, partially balanced sample; avoid generalizing to whole dataset. Manual ratings are blind to source and Gemma but from the project researcher.",
    }
    session_path = Path(session_path)
    stem = session_path.with_suffix("")
    csv_path = Path(str(stem)+"_comparison.csv")
    summary_path = Path(str(stem)+"_summary.json")
    if write_outputs:
        if rows:
            with csv_path.open("w",encoding="utf-8-sig",newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader(); writer.writerows(rows)
        atomic_json_save(summary_path,summary)
    return summary, rows, csv_path, summary_path


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Manual Commonsense Explanation Evaluation</title>
<style>
:root {font-family:system-ui,-apple-system,Segoe UI,sans-serif; color:#15213a; background:#f4f6fb;}
body{margin:0;} main{max-width:1260px;margin:0 auto;padding:24px;} h1{font-size:25px;margin:0 0 5px;}h2{font-size:20px;margin:0;}h3{font-size:17px;margin:10px 0;}p{line-height:1.55;}
.top{display:flex;justify-content:space-between;align-items:center;gap:15px;flex-wrap:wrap;margin-bottom:16px}.muted{color:#64748b;font-size:14px}.card{background:white;border:1px solid #dfe5ef;border-radius:13px;padding:20px;box-shadow:0 3px 12px #20304009}.progress{height:9px;background:#dfe5ef;border-radius:20px;overflow:hidden;margin:12px 0 20px}.progress>div{height:100%;background:#3367dd;transition:width .2s}.grid{display:grid;grid-template-columns: minmax(290px, .9fr) minmax(340px,1.1fr);gap:18px}.media img{display:block;width:100%;max-height:430px;object-fit:contain;background:#f8fafc;border-radius:9px}.question{font-size:19px;font-weight:650;margin-bottom:13px}.choices{display:flex;flex-wrap:wrap;gap:8px}.choice{background:#f1f5f9;padding:7px 10px;border-radius:7px}.gold{background:#daf5e5;color:#165332;font-weight:700}.response{background:#f7f9ff;border:1px solid #dae2f3;border-radius:10px;padding:16px;min-height:145px}.response p{white-space:pre-wrap;overflow-wrap:anywhere}.side{display:grid;grid-template-columns:1fr 1fr;gap:12px}.scorebuttons{display:flex;gap:7px;flex-wrap:wrap;margin:15px 0}.scorebuttons button{background:#fff;border:1.5px solid #b8c5db;border-radius:8px;padding:12px 16px;font-size:17px;cursor:pointer;min-width:49px}.scorebuttons button:hover{border-color:#3367dd;background:#f0f5ff}.scorebuttons button.active{background:#275dd8;color:#fff;border-color:#275dd8}.actions{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:18px}.button{border:none;background:#255dd8;color:#fff;padding:12px 20px;border-radius:8px;font-size:15px;font-weight:600;cursor:pointer}.button:disabled{background:#b3c1dc;cursor:not-allowed}.button.secondary{color:#254475;background:#e8edf8}.note{font-size:13px;color:#64748b}.danger{color:#9e2525}.smallbutton{border:1px solid #c9d4e5;background:#fff;border-radius:8px;padding:6px 12px;cursor:pointer}.badge{display:inline-block;background:#e7edf9;color:#244574;border-radius:8px;padding:5px 9px;font-size:13px;font-weight:600}.result{margin-top:20px}.result table{border-collapse:collapse;width:100%;background:#fff;font-size:14px}.result td,.result th{border:1px solid #d8deeb;padding:10px;text-align:left}.result th{background:#f1f5fb}textarea{width:100%;box-sizing:border-box;min-height:64px;border:1px solid #b8c4d6;border-radius:8px;padding:10px;font:inherit;resize:vertical}.notice{padding:10px 14px;background:#fff4d8;border:1px solid #efcd72;border-radius:8px;margin-bottom:12px}a{color:#245ed7}.hidden{display:none!important}.scale{display:flex;justify-content:space-between;color:#64748b;font-size:12px;max-width:500px}
@media(max-width:850px){.grid{grid-template-columns:1fr}.side{grid-template-columns:1fr}main{padding:12px}}
</style></head>
<body><main>
<div class="top"><div><h1>Human explanation evaluation</h1><div class="muted">Judge answers and explanations without seeing their source or Gemma's scores.</div></div><div><span class="badge" id="counter">Loading…</span></div></div>
<div class="progress"><div id="bar"></div></div>
<div id="warning" class="notice hidden"></div>
<div class="grid" id="workspace">
  <div class="card media">
     <div class="muted" id="dataset"></div>
     <div class="question" id="question"></div>
     <div class="choices" id="choices"></div>
     <p class="muted">The correct answer is provided, as it was to Gemma. No model source labels or retrieved facts are shown during rating.</p>
     <img id="image" alt="Question image">
     <p id="missingImage" class="danger hidden">Image not found. Check your local data folder or restart with --image-root. Do not rate without inspecting the image.</p>
  </div>
  <div class="card">
     <div class="muted" id="phase"></div>
     <h2 id="stageTitle"></h2>
     <p class="muted" id="rubric"></p>
     <div id="single" class="response"><h3 id="singleTitle"></h3><div id="singleChoice"></div><p id="singleExplanation"></p></div>
     <div id="pair" class="side hidden">
        <div class="response"><h3>Response A (left)</h3><div id="leftChoice"></div><p id="leftExplanation"></p></div>
        <div class="response"><h3>Response B (right)</h3><div id="rightChoice"></div><p id="rightExplanation"></p></div>
     </div>
     <h3 id="ratingLabel">Your score</h3>
     <div class="scorebuttons" id="buttons"></div>
     <div class="scale" id="scale"></div>
     <p class="muted">Optional notes (useful when you disagree with Gemma later):</p>
     <textarea id="notes" placeholder="Brief reason or uncertainty…"></textarea>
     <div class="actions">
        <button class="button secondary" id="back">← Back</button>
        <button class="button" id="next" disabled>Save and continue →</button>
        <span class="note" id="status">Ratings save after each step; you can close and resume.</span>
     </div>
  </div>
</div>
<div id="finish" class="card hidden"><h2>All ratings complete!</h2><p>Your answers have been saved. Gemma's ratings have remained hidden until now.</p>
<button class="button" id="compare">Compare with Gemma</button> <p class="muted">This produces a CSV with question-level ratings and a JSON summary in your results folder.</p></div>
<div id="report" class="result hidden"></div>
</main><script>
let state=null, position={case:0,stage:0},selected=null, notes='';
const $=s=>document.querySelector(s);
function elt(tag,text,css){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(css)e.className=css;return e;}
async function api(url, opts){const r=await fetch(url,opts);const body=await r.json();if(!r.ok)throw Error(body.error||r.statusText);return body;}
function escapeHtml(t){return String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#039;')}
function showError(s){$('#warning').textContent=s;$('#warning').classList.remove('hidden')}
async function load(){try{state=await api('/api/state');position={...state.position};render()}catch(e){showError(e.message)}}
function choose(v){selected=v;document.querySelectorAll('.scorebuttons button').forEach(b=>b.classList.toggle('active',Number(b.dataset.value)===v));$('#next').disabled=false}
function render(){const done=position.case>=state.total;$('#workspace').classList.toggle('hidden',done);$('#finish').classList.toggle('hidden',!done);$('#report').classList.add('hidden');$('#warning').classList.add('hidden');$('#counter').textContent=done?`Complete: ${state.total}/${state.total} questions`:`Question ${position.case+1}/${state.total} • Step ${position.stage+1}/3`;let pct=done?100:(position.case*3+position.stage)/(state.total*3)*100;$('#bar').style.width=pct+'%';if(done)return;
const data=state.cases[position.case];let st=position.stage;let r= data.responses;let isPair=st===2;
$('#dataset').textContent=`${data.dataset} • Dataset index ${data.index}`;$('#question').textContent=data.question;
$('#choices').replaceChildren(...data.choices.map(ch=>elt('span',`${ch.letter}. ${ch.text}`, 'choice'+(ch.correct?' gold':''))));
if(data.image_available){$('#image').classList.remove('hidden');$('#missingImage').classList.add('hidden');$('#image').src=data.image_url;}else{$('#image').classList.add('hidden');$('#missingImage').classList.remove('hidden');}
$('#phase').textContent=isPair?'Stage 3/3: Blind pairwise comparison':`Stage ${st+1}/3: Independent explanation quality`;
$('#stageTitle').textContent=isPair?'Which response has the better explanation?':`Rate Response ${st===0?'A':'B'} independently`;
$('#rubric').textContent=isPair?state.pair_rubric:state.ceq_rubric;
$('#single').classList.toggle('hidden',isPair);$('#pair').classList.toggle('hidden',!isPair);
if(isPair){$('#leftChoice').textContent='Answer: '+r[0].choice;$('#leftExplanation').textContent=r[0].explanation;$('#rightChoice').textContent='Answer: '+r[1].choice;$('#rightExplanation').textContent=r[1].explanation;}
else{$('#singleTitle').textContent=`Response ${st===0?'A':'B'}`;$('#singleChoice').textContent='Answer: '+r[st].choice;$('#singleExplanation').textContent=r[st].explanation;}
const allowed=isPair?[-3,-2,-1,0,1,2,3]:[1,2,3,4,5];$('#buttons').replaceChildren(...allowed.map(v=>{let b=elt('button',String(v));b.dataset.value=v;b.onclick=()=>choose(v);return b;}));
$('#scale').replaceChildren(elt('span',isPair?'A better':'Poor'),elt('span',isPair?'Tie (0)':''),elt('span',isPair?'B better':'Excellent'));
$('#ratingLabel').textContent=isPair?'Pairwise preference (A versus B)':'CEQ score (1–5)';
selected=data.saved_scores[st];notes=data.notes||'';$('#notes').value=notes;
$('#next').disabled=selected===null; if(selected!==null)choose(selected);
$('#back').disabled=position.case===0&&st===0;
$('#next').textContent=position.case===state.total-1&&st===2?'Save and finish ✓':'Save and continue →';
}
async function save(){if(selected===null){showError('Choose a score first.');return}$('#next').disabled=true;try{const data=state.cases[position.case];await api('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({case:position.case,stage:position.stage,score:selected,notes:$('#notes').value})});const nextCase=position.stage===2?position.case+1:position.case;const nextStage=position.stage===2?0:position.stage+1;position={case:nextCase,stage:nextStage};state=await api('/api/state?case='+position.case+'&stage='+position.stage);render()}catch(e){showError(e.message);$('#next').disabled=false}}
async function back(){if(position.stage===0){position={case:position.case-1,stage:2}}else{position={case:position.case,stage:position.stage-1}}state=await api('/api/state?case='+position.case+'&stage='+position.stage);render()}
$('#next').onclick=save;$('#back').onclick=back;
$('#compare').onclick=async()=>{try{let c=await api('/api/compare',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});let s=c.summary;let rows=[['All',s.overall],['MME',s.by_dataset.mme],['A-OKVQA',s.by_dataset.aokvqa]];let head=['Group','N','CEQ exact agreement','CEQ MAE','CEQ weighted κ','Pairwise exact','Pairwise direction','Pairwise weighted κ','Gemma non-zero on identical'];let html='<div class="card"><h2>Comparison with Gemma</h2><p>Ratings are now unblinded. These figures describe your manually rated sample, not the entire benchmarks.</p><table><thead><tr>'+head.map(h=>'<th>'+escapeHtml(h)+'</th>').join('')+'</tr></thead><tbody>';
for(let [n,v] of rows){let cells=[n,v.n,v.ceq_exact_agreement==null?'—':v.ceq_exact_agreement+'%',v.ceq_mean_absolute_error??'—',v.ceq_weighted_kappa??'—',v.pairwise_exact_agreement==null?'—':v.pairwise_exact_agreement+'%',v.pairwise_direction_agreement==null?'—':v.pairwise_direction_agreement+'%',v.pairwise_weighted_kappa??'—',`${v.gemma_nonzero_on_identical??0}/${v.identical_response_pairs??0}`];html+='<tr>'+cells.map(x=>'<td>'+escapeHtml(x)+'</td>').join('')+'</tr>';}html+='</tbody></table><p><strong>CEQ</strong> agreement uses the 60 individual responses if all 30 cases are complete. <strong>Pairwise direction</strong> compares baseline better / tie / augmented better. κ is quadratic-weighted Cohen’s kappa.</p>';
html+='<h3>Question-by-question comparison</h3><div style="overflow-x:auto"><table><thead><tr>'+['Dataset','Index','Question','Human Baseline','Gemma Baseline','Human Augmented','Gemma Augmented','Human Pairwise','Gemma Pairwise'].map(h=>'<th>'+escapeHtml(h)+'</th>').join('')+'</tr></thead><tbody>';
for(let r of c.rows){let vals=[r.dataset,r.index,r.question,r.human_baseline_ceq,r.gemma_baseline_ceq,r.human_augmented_ceq,r.gemma_augmented_ceq,r.human_pairwise,r.gemma_pairwise];let disagreement=!(r.human_baseline_ceq===r.gemma_baseline_ceq&&r.human_augmented_ceq===r.gemma_augmented_ceq&&r.human_pairwise===r.gemma_pairwise);html+='<tr'+(disagreement?' style="background:#fffaf0"':'')+'>'+vals.map((v,i)=>'<td'+(i===2?' style="min-width:220px"':'')+'>'+escapeHtml(v)+'</td>').join('')+'</tr>';}
html+='</tbody></table></div><p><a href="/download/comparison.csv">Download per-question CSV</a> · <a href="/download/summary.json">Download JSON summary</a></p><p class="muted">'+escapeHtml(s.caution)+'</p></div>';$('#report').innerHTML=html;$('#report').classList.remove('hidden');}catch(e){showError(e.message)}};
load();
</script></body></html>'''


def run_server(args):
    sources = {"mme":str(Path(args.mme).resolve()), "aokvqa":str(Path(args.aokvqa).resolve())}
    judges = {"mme":str(Path(args.mme_judge).resolve()), "aokvqa":str(Path(args.aokvqa_judge).resolve())}
    records = {ds:load_jsonl(p) for ds,p in sources.items()}
    session_file=Path(args.session).resolve()
    if session_file.is_file():
        session=load_session(session_file)
        print(f"Resuming saved session: {session_file}")
        existing_sets={ds:set(records[ds]) for ds in sources}
        for case in session["cases"]:
            if case["question_id"] not in existing_sets[case["dataset"]]:
                raise ValueError(f"Saved question {case['question_id']} not found in current result files")
    else:
        session=make_session(args,records)
        atomic_json_save(session_file,session)
        print(f"Created sample of {len(session['cases'])} questions. Saved to {session_file}")
    image_root=Path(args.image_root).resolve() if args.image_root else None
    missing=sum(resolve_image(records[c["dataset"]][c["question_id"]],sources[c["dataset"]],image_root) is None for c in session["cases"])
    if missing:
        print(f"WARNING: Cannot find {missing} of {len(session['cases'])} images. Use --image-root to provide the local dataset path.")
    lock=threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt,*vals):
            if args.verbose: super().log_message(fmt,*vals)

        def reply_json(self,body,status=200):
            payload=json.dumps(body,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(payload)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)

        def do_GET(self):
            parsed=urlparse(self.path);query=parse_qs(parsed.query)
            if parsed.path=="/":
                b=HTML.encode('utf-8');self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b);return
            if parsed.path=="/api/state":
                with lock:
                    idx,step=find_next(session)
                    try:
                        if "case" in query:idx=int(query["case"][0]);step=int(query.get("stage",["0"])[0])
                    except ValueError:return self.reply_json({"error":"Invalid position"},400)
                    if not(0<=idx<=len(session["cases"])):return self.reply_json({"error":"Out of range"},400)
                    if not(0<=step<3):return self.reply_json({"error":"Invalid stage"},400)
                    tasks=[to_task(c,records,session,sources,image_root) for c in session["cases"]]
                    self.reply_json({"cases":tasks,"total":len(tasks),"position":{"case":idx,"stage":step},"ceq_rubric":CEQ_RUBRIC,"pair_rubric":PAIR_RUBRIC});return
            if parsed.path=="/image":
                try: idx=int(query.get("case",["-1"])[0])
                except ValueError:idx=-1
                if not(0<=idx<len(session["cases"])):return self.reply_json({"error":"Invalid case"},400)
                case=session["cases"][idx]
                file=resolve_image(records[case["dataset"]][case["question_id"]],sources[case["dataset"]],image_root)
                if not file:return self.reply_json({"error":"Image missing; check image_root"},404)
                try:
                    blob=file.read_bytes()
                except OSError as e:return self.reply_json({"error":str(e)},404)
                mime=mimetypes.guess_type(str(file))[0] or 'application/octet-stream'
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(blob)));self.send_header('Cache-Control','private,max-age=3600');self.end_headers();self.wfile.write(blob);return
            if parsed.path.startswith('/download/'):
                try:
                    judge_data={ds:load_jsonl(p) for ds,p in judges.items()}
                    summary,rows,csv_path,summ_path=produce_comparison(session,records,judge_data,session_file)
                    if summary['fully_human_rated']!=len(session['cases']):
                        return self.reply_json({"error":"Complete all ratings before revealing Gemma"},409)
                    target=csv_path if parsed.path.endswith('.csv') else summ_path
                    b=target.read_bytes();self.send_response(200);self.send_header('Content-Type','text/csv; charset=utf-8' if target.suffix=='.csv' else 'application/json');self.send_header('Content-Disposition',f'attachment; filename="{target.name}"');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b);return
                except Exception as e:return self.reply_json({"error":str(e)},400)
            return self.reply_json({"error":"Not found"},404)

        def do_POST(self):
            n=int(self.headers.get('Content-Length','0'))
            if n>100000:return self.reply_json({"error":"Request too large"},413)
            try:data=json.loads(self.rfile.read(n) or b'{}')
            except ValueError:return self.reply_json({"error":"Invalid JSON"},400)
            if self.path=="/api/save":
                try:
                    ci=int(data['case']);st=int(data['stage']);v=data['score']
                    if not(0<=ci<len(session['cases']) and st in (0,1,2)):
                        raise ValueError('Invalid question/stage')
                    if score_or_none(v,-3 if st==2 else 1,3 if st==2 else 5) is None:
                        raise ValueError('Invalid rating')
                    case=session['cases'][ci];label=(case['order'][st]+'_ceq') if st<2 else 'pairwise'
                    notes=str(data.get('notes',''))[:3000]
                    with lock:
                        r=session['ratings'].setdefault(ckey(case['dataset'],case['question_id']),{})
                        r[label]=(-v if st==2 and case['order'][0]=='augmented' else v);r['notes']=notes
                        atomic_json_save(session_file,session)
                    return self.reply_json({"saved":True})
                except (KeyError,ValueError,TypeError) as e:return self.reply_json({"error":str(e)},400)
            if self.path=="/api/compare":
                with lock:
                    next_case,_=find_next(session)
                    if next_case!=len(session['cases']):
                        return self.reply_json({"error":"Complete all questions before seeing Gemma"},409)
                    try:
                        judge_data={ds:load_jsonl(p) for ds,p in judges.items()}
                        summary,rows,csv_path,summary_path=produce_comparison(session,records,judge_data,session_file)
                    except Exception as e:return self.reply_json({"error":str(e)},400)
                return self.reply_json({"summary":summary,"rows":rows[:40],"csv":str(csv_path),"summary_path":str(summary_path)})
            return self.reply_json({"error":"Not found"},404)

    print(f"Your ratings will be kept blind to Gemma until all {len(session['cases'])} questions are scored.")
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    url=f"http://127.0.0.1:{args.port}/"
    print(f"Open {url} (Ctrl+C to stop; restart to resume)")
    if not args.no_browser:
        threading.Timer(0.7,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:print('\nServer stopped. Your progress is saved.')
    finally:server.server_close()


def cli_compare(args):
    session_file=Path(args.session).resolve()
    session=load_session(session_file)
    sources={"mme":args.mme,"aokvqa":args.aokvqa}
    records={ds:load_jsonl(p) for ds,p in sources.items()}
    judges={"mme":load_jsonl(args.mme_judge),"aokvqa":load_jsonl(args.aokvqa_judge)}
    summary, rows, csv_path, summary_path=produce_comparison(session,records,judges,session_file)
    print(f"Evaluated: {summary['fully_human_rated']}/{summary['sample_size']} questions; matched with Gemma: {summary['human_and_gemma_matched']}")
    for label,group in (("All",summary['overall']),("MME",summary['by_dataset']['mme']),("A-OKVQA",summary['by_dataset']['aokvqa'])):
        print(f"\n{label} (n={group['n']}):")
        if group['n']:
            for k,v in group.items():
                if k!='n':print(f"  {k}: {v}")
    print(f"\nPer-question comparison CSV: {csv_path}\nSummary JSON: {summary_path}")


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=parser.add_subparsers(dest='command',required=True)
    def common(p):
        p.add_argument('--mme',default=DEFAULTS['mme'],help='MME experiment JSONL')
        p.add_argument('--aokvqa',default=DEFAULTS['aokvqa'],help='A-OKVQA experiment JSONL')
        p.add_argument('--mme-judge',default=DEFAULTS['mme_judge'],help='MME Gemma results JSONL')
        p.add_argument('--aokvqa-judge',default=DEFAULTS['aokvqa_judge'],help='A-OKVQA Gemma results JSONL')
        p.add_argument('--session',default=DEFAULTS['session'],help='Saved progress JSON')
    start=sub.add_parser('start',help='Start/resume blind local browser scoring')
    common(start)
    start.add_argument('--mme-count',type=int,default=15)
    start.add_argument('--aokvqa-count',type=int,default=15)
    start.add_argument('--seed',type=int,default=42)
    start.add_argument('--include',action='append',default=[],metavar='DATASET:INDEX',help='Force in a case, e.g. aokvqa:373 (only when making a new session)')
    start.add_argument('--image-root',help='Alternate image root, e.g. data or data/coco/val2017')
    start.add_argument('--port',type=int,default=8765)
    start.add_argument('--no-browser',action='store_true')
    start.add_argument('--verbose',action='store_true')
    compare=sub.add_parser('compare',help='Generate report using saved human ratings and Gemma results')
    common(compare)
    args=parser.parse_args()
    try:
        if args.command=='start':run_server(args)
        else:cli_compare(args)
    except (OSError,ValueError) as e:
        print(f"Error: {e}",file=sys.stderr)
        raise SystemExit(1)


if __name__=='__main__':main()
